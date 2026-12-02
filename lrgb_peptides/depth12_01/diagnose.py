"""Compare validation-locked graph bins across depth and normalization directions."""

from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import torch

import peptide_models
from peptide_data import Dataset, sha256
from peptide_diameter import diameters, split_metrics
from struct_mass_scale_01.diagnose import bootstrap
from train_peptides import atomic_save, evaluate, report_metric
from train_peptides_direction_depth import BASELINE, DIMS, build_model, read_json
from train_peptides_width import build_model as old_model


RUN = Path("depth12_01")


def predictions(test, batches, task, label, expected):
    source = BASELINE/f"{task}_fixed" if label == "sender8" else RUN/f"{task}_{label}"
    record = read_json(source/"lock.json")
    path = source/"state.pt"
    assert sha256(path) == record["state_sha256"]
    args = Namespace(task=task, steps=record["settings"]["steps"],
                     mode="fixed" if label == "sender8" else label)
    with patch.multiple(peptide_models, **DIMS):
        net = old_model(args,test) if label == "sender8" else build_model(args,test)
        net.load_state_dict(torch.load(path, weights_only=True)["best"]["model"])
        official, y, p = evaluate(net, batches, task)
    assert expected["selection"] == record["best"]
    assert abs(official-expected["official_test"]) < 1e-7
    return y,p


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    summary = read_json(RUN/"summary.json")
    assert summary["steps"] == 12 and summary["dropout"] == 0.1
    values = {(r["task"],r["normalization"]):r["result"] for r in summary["results"]}
    cache = Path("data/packed_official")
    manifest = read_json(cache/"manifest.json")
    data = Dataset(cache, "test", manifest)
    seen = set(manifest["splits"]["train"]["fingerprints"]) | set(manifest["splits"]["val"]["fingerprints"])
    clean = torch.tensor([f not in seen for f in manifest["splits"]["test"]["fingerprints"]])
    assert int(clean.sum()) == 2287
    size_cuts = read_json(BASELINE/"struct_size_diagnostics.json")["node_cutoffs"]
    diameter_cuts = read_json(Path("neural_01/diagnostic_lock.json"))["validation_diameter_cutoffs"]
    ds, disconnected = diameters(data)
    axes = {"size": torch.bucketize(torch.tensor(data.sizes)[clean], torch.tensor(size_cuts)),
            "diameter": torch.bucketize(torch.tensor(ds)[clean], torch.tensor(diameter_cuts))}
    output = {"n": int(clean.sum()), "disconnected_official_test_graphs": disconnected,
              "node_cutoffs": size_cuts, "diameter_cutoffs": diameter_cuts, "tasks": {}}
    for task in ("func","struct"):
        batches = list(data.batches(range(len(data)), task, 24000))
        refs = {"sender8": summary["baseline_8_step"][task], "sender": values[task,"sender"],
                "receiver": values[task,"receiver"]}
        rows, errors = {}, {}
        for label, expected in refs.items():
            y,p = predictions(data,batches,task,label,expected)
            y,p = y[clean],p[clean]
            assert abs(report_metric(task,y,p)-expected["test_without_exact_seen"]) < 1e-7
            rows[label] = {name: split_metrics(task,y,p,axis) for name,axis in axes.items()}
            if task == "struct":
                errors[label] = (y-p).abs().mean(dim=1)
        output["tasks"][task] = rows
        if task == "struct":
            output["graph_bootstrap_95"] = {
                "sender12_over_sender8": bootstrap(errors["sender8"]-errors["sender"]),
                "sender12_over_receiver12": bootstrap(errors["receiver"]-errors["sender"])}
    atomic_save(RUN/"test_bins.json", output)
    print("Verified exact scores and saved size and diameter strata", flush=True)


if __name__ == "__main__":
    main()
