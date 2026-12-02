"""Extend the matched Peptides protocol with recoverable validation-only runs."""

import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

from peptide_data import Dataset, TASKS, sha256
from peptide_models import MODES
from train_peptides import atomic_save, evaluate, make_model, measure_step, state_settings


TRAIN_CHECKPOINTS = (8, 20, 40, 60, 80)


def save_state(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def run_task(args, task, train, val, settings):
    stem = f"{task}_{args.mode}_{args.seed}"
    latest, progress = (args.run / f"{stem}{suffix}" for suffix in (".pt", ".json"))
    torch.manual_seed(args.seed)
    model = make_model(args.mode, train, task, args.steps)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0001)
    rng = torch.Generator().manual_seed(args.seed+87231)
    history = []
    best = None
    best_weights = None
    if latest.exists():
        state = torch.load(latest, weights_only=True)
        if state["settings"] != settings:
            raise RuntimeError("Cannot resume with different experiment settings")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        rng.set_state(state["rng"])
        history = state["history"]
        best = state["best"]
        best_weights = state["best_weights"]
    evaluation = list(val.batches(range(len(val)), task, args.max_nodes))
    for epoch in range(len(history)+1, args.epochs+1):
        start = perf_counter()
        model.train()
        order = torch.randperm(len(train), generator=rng).tolist()
        losses = [measure_step(task, model, batch, opt)[0]
                  for batch in train.batches(order, task, args.max_nodes)]
        result, _, _ = evaluate(model, evaluation, task)
        metric_key = result if task == "func" else -result
        row = {"epoch": epoch, "validation": result, "train_loss": mean(losses),
               "batches": len(losses), "metric_key": metric_key}
        if epoch in TRAIN_CHECKPOINTS or epoch == args.epochs:
            train_eval = train.batches(range(len(train)), task, args.max_nodes)
            row["training_metric"], _, _ = evaluate(model, train_eval, task)
        row["seconds"] = perf_counter()-start
        history.append(row)
        if best is None or metric_key > best["metric_key"]:
            best = row
            best_weights = {key: value.clone() for key, value in model.state_dict().items()}
        save_state(latest, {"settings": settings, "model": model.state_dict(), "optimizer": opt.state_dict(),
                            "rng": rng.get_state(), "history": history, "best": best, "best_weights": best_weights})
        atomic_save(progress, {"settings": settings, "task": task, "mode": args.mode, "seed": args.seed,
                               "parameters": sum(x.numel() for x in model.parameters()),
                               "best": best, "history": history})
        print(f"{stem} e{epoch:02d}/{args.epochs} val={result:.5f} "
              f"loss={row['train_loss']:.5f} best={best['validation']:.5f}@{best['epoch']} "
              f"time={row['seconds']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("Positive epoch and thread counts are required")
    args.steps, args.max_nodes, args.lr, args.seeds = 8, 24000, 0.002, [args.seed]
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    cache = Path("data/packed_official")
    manifest = json.loads((cache/"manifest.json").read_text())
    train, val = (Dataset(cache, name, manifest) for name in ("train", "val"))
    settings = state_settings(args, cache)
    settings["code"][Path(__file__).name] = sha256(Path(__file__))
    settings["evaluated_splits"] = ["train", "val"]
    settings["training_metric_epochs"] = list(TRAIN_CHECKPOINTS)
    args.run.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        run_task(args, task, train, val, settings)


if __name__ == "__main__":
    main()
