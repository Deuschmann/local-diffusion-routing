"""Validation-locked diameter bins and same-checkpoint message-depth diagnostics."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from peptide_data import Dataset, TASKS, sha256
from peptide_models import MODES
from train_peptides import atomic_save, evaluate, make_model, report_metric


DEPTHS = (2, 4, 8, 12)


def diameters(dataset):
    values, disconnected = [], 0
    for graph_id, nodes in enumerate(dataset.sizes):
        a, b = dataset.e_ptr[graph_id:graph_id+2]
        source, target = dataset.data["edge"][:, a:b].numpy()
        adjacency = csr_matrix((np.ones(len(source), dtype=np.uint8), (source, target)),
                               shape=(nodes, nodes))
        path = shortest_path(adjacency, directed=False, unweighted=True, method="D")
        connected = np.isfinite(path)
        disconnected += int(not connected.all())
        values.append(int(path.max() if connected.all() else path[connected].max()))
    return values, disconnected


def split_metrics(task, y, scores, bin_id):
    rows = []
    for k in range(4):
        keep = bin_id == k
        truth, pred = y[keep], scores[keep]
        if not len(truth):
            rows.append({"graphs": 0, "score": None, "labels": []})
            continue
        if task == "func":
            label_ok = (truth == 0).any(0) & (truth == 1).any(0)
        else:
            label_ok = torch.ones(truth.size(1), dtype=torch.bool)
        labels = torch.where(label_ok)[0].tolist()
        value = report_metric(task, truth[:, label_ok], pred[:, label_ok]) if labels else None
        rows.append({"graphs": len(truth), "score": value, "labels": labels})
    return rows


def lock(args, manifest):
    val = Dataset(args.cache, "val", manifest)
    ds, disconnected = diameters(val)
    cuts = [int(x) for x in np.quantile(ds, (0.25, 0.5, 0.75))]
    if len(set(cuts)) < 3:
        raise RuntimeError("Diameter quartile bins are not distinct")
    result = {"dataset": sha256(args.cache/"manifest.json"),
              "validation_diameter_cutoffs": cuts, "depths": list(DEPTHS),
              "validation_disconnected_graphs": disconnected,
              "code": sha256(Path(__file__))}
    atomic_save(args.run/"diagnostic_lock.json", result)
    print(result, flush=True)


def test(args, manifest):
    plan = json.loads((args.run/"diagnostic_lock.json").read_text())
    training = json.loads((args.run/"training.json").read_text())
    config = training["settings"]
    if config["dataset"] != plan["dataset"] or sha256(Path(__file__)) != plan["code"]:
        raise RuntimeError("Diameter protocol differs from the one fixed on the validation split")
    wanted = {(s, t, m) for s in config["seeds"] for t in TASKS for m in MODES}
    if {(r["seed"], r["task"], r["mode"]) for r in training["runs"]} != wanted:
        raise RuntimeError("Training matrix incomplete")
    data = Dataset(args.cache, "test", manifest)
    ds, disconnected = diameters(data)
    bins = torch.bucketize(torch.tensor(ds), torch.tensor(plan["validation_diameter_cutoffs"]))
    batches = {task: list(data.batches(range(len(data)), task, config["node_batch_limit"])) for task in TASKS}
    results = {"settings": plan, "test_disconnected_graphs": disconnected,
               "test_bin_counts": bins.bincount(minlength=4).tolist(), "runs": []}
    for row in training["runs"]:
        seed, task, mode = (row[k] for k in ("seed", "task", "mode"))
        path = args.run/row["checkpoint"]
        if sha256(path) != row["sha256"]:
            raise RuntimeError("A selected checkpoint changed")
        model = make_model(mode, data, task, config["steps"])
        model.load_state_dict(torch.load(path, weights_only=True))
        entry = {"seed": seed, "task": task, "mode": mode, "depth": {}}
        for depth in plan["depths"]:
            total, y, scores = evaluate(model, batches[task], task, steps=depth)
            entry["depth"][str(depth)] = {"official_test": total, "diameter_bins": split_metrics(task, y, scores, bins)}
        if mode == "dynamic":
            total, y, scores = evaluate(model, batches[task], task, freeze_scores=True)
            entry["freeze_scores"] = {"official_test": total, "diameter_bins": split_metrics(task, y, scores, bins)}
        results["runs"].append(entry)
        atomic_save(args.run/"diameter_and_depth.json", results)
    print(f"Completed {len(results['runs'])} runs across diameter bins {results['test_bin_counts']}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("lock", "test"))
    p.add_argument("--cache", type=Path, default=Path("data/packed_official"))
    p.add_argument("--run", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    manifest = json.loads((args.cache/"manifest.json").read_text())
    if args.phase == "lock":
        lock(args, manifest)
    else:
        test(args, manifest)


if __name__ == "__main__":
    main()
