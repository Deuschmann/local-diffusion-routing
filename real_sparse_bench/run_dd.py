"""Train and evaluate graph classifiers on the locked real DD split."""

import argparse
import hashlib
import json
import platform
from collections import Counter
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch
import torch_geometric
from torch.nn import functional as F

from data_dd import BINS, BIN_NAMES, batches, load_data, pack, prepare_data
from models import MODES, STEPS, WIDTH, GraphModel


SEEDS = (0, 1, 2)
OBSERVATIONS = ("full", "partial")


def save(path, result):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n")
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def auc(scores, y):
    positive, negative = scores[y == 1], scores[y == 0]
    if not len(positive) or not len(negative):
        return None
    difference = positive[:, None]-negative
    return float(((difference > 0)+0.5*(difference == 0)).double().mean())


def metrics(scores, y, threshold=0.0):
    correct = (scores > threshold) == y.bool()
    balance = (mean(float(correct[y == k].double().mean()) for k in (0, 1))
               if len(y.unique()) == 2 else None)
    return {"graphs": len(y), "accuracy": float(correct.double().mean()) if len(y) else None,
            "balanced_accuracy": balance, "auc": auc(scores, y)}


def calibrate_threshold(scores, y):
    ordered = torch.unique(scores, sorted=True)
    extremes = torch.stack((ordered[0]-1, ordered[-1]+1))
    candidates = torch.cat((extremes, (ordered[1:] + ordered[:-1])/2, scores.new_zeros(1)))
    pred = scores.unsqueeze(1) > candidates.unsqueeze(0)
    bacc = 0.5*(pred[y == 1].double().mean(0)+(~pred[y == 0]).double().mean(0))
    tied = torch.where(bacc == bacc.max())[0]
    return float(candidates[tied[candidates[tied].abs().argmin()]])


def prepare_batches(graphs, condition):
    return list(batches(graphs, range(len(graphs)), condition))


@torch.inference_mode()
def predict(model, data, trace=False, threshold=0.0, calibrate=False):
    h, y, n, work = [], [], [], Counter()
    worst_error = 0.0
    mass_audit = model.uses_mass and trace
    for batch in data:
        if trace:
            logits, counts = model(batch, compact=model.uses_mass, trace=True)
            work.update(counts)
            if mass_audit:
                reference = model(batch, compact=False)
                if not torch.allclose(logits, reference, atol=2e-5, rtol=2e-5):
                    raise RuntimeError("Sparse state/edge dispatch changed the output")
                worst_error = max(worst_error, (logits-reference).abs().max().item())
        else:
            logits = model(batch)
        scores = logits[:, 1]-logits[:, 0]
        if not torch.isfinite(scores).all():
            raise RuntimeError("Non-finite graph prediction")
        h.append(scores)
        y.append(batch["y"])
        n.extend(batch["sizes"])
    h, y = torch.cat(h), torch.cat(y)
    if calibrate:
        threshold = calibrate_threshold(h, y)
    result = metrics(h, y, threshold)
    result["threshold"] = threshold
    if trace:
        groups = np.searchsorted(BINS, n, side="right")
        result["by_size"] = {name: metrics(h[groups == i], y[groups == i], threshold)
                             for i, name in enumerate(BIN_NAMES)}
        result.update(work=dict(work), mac_per_graph=model.macs(work)/len(h),
                      max_logit_delta=worst_error if mass_audit else None)
    return result


def environment(args, split):
    root = Path(__file__).parent
    return {"seeds": list(args.seeds), "modes": list(args.modes), "epochs": args.epochs,
            "split_sha256": digest(split), "variant": "DD", "width": WIDTH, "steps": STEPS,
            "init_and_shuffle_are_seeded_per_model": True, "adamw_lr": 0.002,
            "observation_training": "alternating full and partial per graph per epoch",
            "class_weights": "inverse class frequency in training split",
            "select_on": "mean validation AUROC across conditions, ties choose the earlier epoch",
            "threshold": "separate validation balanced-accuracy optimum per condition",
            "threads": args.threads, "torch": str(torch.__version__),
            "torch_geometric": torch_geometric.__version__, "cpu": platform.platform(),
            "code_sha256": {name: digest(root/name) for name in ("run_dd.py", "models.py", "data_dd.py")}}


def train(args, data, settings):
    val = {c: prepare_batches(data["val"], c) for c in OBSERVATIONS}
    table = args.output/"02_training.json"
    records = []
    if table.exists() and args.resume:
        previous = json.loads(table.read_text())
        if previous["settings"] != settings:
            raise RuntimeError("Resume settings no longer match")
        records = previous["records"]
        for row in records:
            if digest(args.output/row["weights"]) != row["weight_sha256"]:
                raise RuntimeError("A completed checkpoint changed")
    elif table.exists():
        raise RuntimeError("Use --resume or an empty run directory")
    completed = {(r["seed"], r["mode"]) for r in records}
    width = data["train"][0].x.size(1)
    freq = torch.bincount(torch.tensor([g.y for g in data["train"]]), minlength=2).float()
    class_weights = freq.sum()/(2*freq)
    for seed in args.seeds:
        for mode in args.modes:
            if (seed, mode) in completed:
                continue
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed+812)
            model = GraphModel(mode, width)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0001)
            history, best, best_epoch = [], -1.0, 0
            thresholds = {}
            filename = f"{mode}_{seed}.pt"
            print(f"START seed={seed} mode={mode}", flush=True)
            for epoch in range(args.epochs):
                model.train()
                losses = []
                order = rng.permutation(len(data["train"]))
                for batch in batches(data["train"], order, "mixed", epoch):
                    loss = F.cross_entropy(model(batch), batch["y"], weight=class_weights)
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Non-finite loss for {mode}/{seed}")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                    optimizer.step()
                    losses.append(float(loss.detach()))
                model.eval()
                validation = {c: predict(model, val[c], calibrate=True) for c in OBSERVATIONS}
                current = mean(d["auc"] for d in validation.values())
                history.append({"epoch": epoch+1, "loss": mean(losses), "validation": validation,
                                "selection_score": current})
                if current > best:
                    best, best_epoch = current, epoch+1
                    thresholds = {c: validation[c]["threshold"] for c in OBSERVATIONS}
                    torch.save(model.state_dict(), args.output/filename)
                if (epoch+1) % 3 == 0 or epoch+1 == args.epochs:
                    print(f"seed={seed} {mode} epoch={epoch+1} val={current:.4f}", flush=True)
            records.append({"mode": mode, "seed": seed, "parameters": sum(p.numel() for p in model.parameters()),
                            "validation_score": best, "checkpoint_epoch": best_epoch,
                            "thresholds": thresholds,
                            "weights": filename, "weight_sha256": digest(args.output/filename),
                            "history": history})
            save(table, {"settings": settings, "records": records})


@torch.inference_mode()
def time_by_size(model, graphs, condition):
    trials = {}
    for i, name in enumerate(BIN_NAMES):
        group = [g for g in graphs if np.searchsorted(BINS, g.nodes, side="right") == i]
        if not group:
            continue
        rng = np.random.default_rng(45120+i)
        sample = [group[j] for j in rng.permutation(len(group))[:12]]
        packed = [pack(sample[j:j+4], condition) for j in range(0, len(sample), 4)]
        variants = (False, True) if model.uses_mass else (False,)
        measurements = {key: [] for key in variants}
        for batch in packed:
            for compact in variants:
                for _ in range(3):
                    model(batch, compact=compact)
            latency = {key: [] for key in variants}
            for trial in range(9):
                for compact in variants[::1 if trial % 2 else -1]:
                    t0 = perf_counter()
                    model(batch, compact=compact)
                    latency[compact].append((perf_counter()-t0)*1e3/len(batch["ids"]))
            for compact in variants:
                measurements[compact].append(median(latency[compact]))
        trials[name] = {"sample_graphs": len(sample), "mean_sample_nodes": mean(g.nodes for g in sample),
                        "all_edges_ms_per_graph": mean(measurements[False]),
                        "compact_ms_per_graph": mean(measurements[True]) if model.uses_mass else None}
    return trials


def test(args, data, settings):
    train_results = json.loads((args.output/"02_training.json").read_text())
    if train_results["settings"] != settings:
        raise RuntimeError("Training and testing settings differ")
    expected = {(seed, mode) for seed in args.seeds for mode in args.modes}
    if {(r["seed"], r["mode"]) for r in train_results["records"]} != expected:
        raise RuntimeError("Not all requested experiments have calibrated checkpoints")
    for r in train_results["records"]:
        if digest(args.output/r["weights"]) != r["weight_sha256"]:
            raise RuntimeError("Checkpoint differs from the selected validation state")
    graph_batches = {c: prepare_batches(data["test"], c) for c in OBSERVATIONS}
    profiles = []
    for r in train_results["records"]:
        model = GraphModel(r["mode"], data["test"][0].x.size(1)).eval()
        model.load_state_dict(torch.load(args.output/r["weights"], weights_only=True))
        results = {}
        for condition in OBSERVATIONS:
            result = predict(model, graph_batches[condition], trace=True,
                             threshold=r["thresholds"][condition])
            result["latency_by_size"] = time_by_size(model, data["test"], condition)
            results[condition] = result
        profiles.append({key: r[key] for key in ("mode","seed","parameters","checkpoint_epoch")} | {"test": results})
        save(args.output/"03_test.json", {"settings": settings, "profiles": profiles})
        print(f"TEST {r['seed']} {r['mode']} "
              + " ".join(f"{key}={value['accuracy']:.3f}" for key,value in results.items()), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("prepare","train","test"))
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=True)
    split = args.output/"01_split.json"
    if args.phase == "prepare":
        if split.exists():
            raise RuntimeError("This run already has a locked split")
        manifest = prepare_data(args.archive, args.output)
        print(json.dumps(manifest["stats"], indent=2, ensure_ascii=False), flush=True)
        return
    settings = environment(args, split)
    data = load_data(args.archive, args.output)
    if args.phase == "train":
        train(args, data, settings)
    else:
        test(args, data, settings)


if __name__ == "__main__":
    main()
