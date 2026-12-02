"""Train the matched Peptides fixed diffusion and GINE on a fresh CPU or CUDA run."""

import argparse
import fcntl
import json
from pathlib import Path
from unittest.mock import patch

import torch

import peptide_models
import train_peptides
from convergence_01 import train_convergence as runner
from peptide_data import Dataset, prepare, sha256
from train_peptides import atomic_save, batch_to, execution_device, objective
from train_peptides_width import MODES, TASK_ORDER, build_model, readout_config

HERE = Path(__file__).resolve().parent


def smoke(model, batch, task):
    predictions = model(batch)
    if predictions.shape != batch[-1].shape or not torch.isfinite(predictions).all():
        raise RuntimeError("Invalid forward output")
    objective(task, predictions, batch[-1]).backward()
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
        raise RuntimeError("Invalid backward output")


def execute(args, output):
    dims = dict(WIDTH=args.width, QUERY_WIDTH=args.width // 3, REACTION_WIDTH=2 * args.width)
    with (patch.multiple(peptide_models, **dims), patch.multiple(train_peptides, **dims),
          patch.object(runner, "build_model", build_model)):
        tasks = []
        counts = []
        for mode in MODES:
            config = argparse.Namespace(**vars(args), mode=mode, run=output / mode, variant="original")
            manifest, val_ids, settings = runner.setup(config)
            settings["readout"] = readout_config(args.task)
            settings["code"].update({
                path.name: sha256(path) for path in (
                    Path(__file__), HERE / "train_peptides_width.py",
                    HERE / "train_peptides_struct_mass_scale.py",
                    HERE / "convergence_01" / "ablation_models.py",
                )
            })
            val = Dataset(args.cache, "val", manifest)
            torch.manual_seed(args.seed)
            model = build_model(config, val).to(args.device)
            batch = batch_to(val.batch(val_ids[:12], args.task), args.device)
            smoke(model, batch, args.task)
            counts.append(sum(p.numel() for p in model.parameters()))
            tasks.append((config, manifest, val_ids, settings))
        if len(set(counts)) != 1:
            raise RuntimeError(f"Unmatched parameter counts: {counts}")
        print(f"{args.task}: {counts[0]} parameters per model on {args.device}", flush=True)
        if args.phase == "smoke":
            return

        locks = []
        for config, manifest, val_ids, settings in tasks:
            runner.train(config, manifest, val_ids, settings)
            runner.lock(config, settings)
            locks.append(json.loads((config.run / "lock.json").read_text()))
        budgets = [[(r["epoch"], r["batches"], r["lr"]) for r in lock["history"]] for lock in locks]
        if budgets[0] != budgets[1]:
            raise RuntimeError("Unmatched optimization budgets")
        results = {}
        for config, manifest, _, settings in tasks:
            runner.test(config, manifest, settings)
            results[config.mode] = json.loads((config.run / "test.json").read_text())
        atomic_save(output / "summary.json", {
            "task": args.task, "width": args.width, "steps": args.steps, "epoch_budget": args.epochs,
            "seed": args.seed, "device": str(args.device), "parameters_per_model": counts[0],
            "models": results,
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "run"))
    parser.add_argument("--task", required=True, choices=TASK_ORDER)
    parser.add_argument("--output", type=Path, default=HERE.parent / "runs_local" / "peptides")
    parser.add_argument("--cache", type=Path, default=HERE / "data" / "packed_official")
    parser.add_argument("--device", type=execution_device, default="cpu", help="cpu, cuda, or cuda:N")
    parser.add_argument("--width", type=int, choices=(24, 48, 64), default=48)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-nodes", type=int, default=24000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.002)
    args = parser.parse_args()
    if min(args.steps, args.epochs, args.threads, args.max_nodes) < 1 or args.lr <= 0:
        parser.error("sizes and learning rate must be positive")
    if not (args.cache / "manifest.json").exists():
        prepare(HERE / "data", args.cache)
    torch.set_num_interop_threads(1)
    output = args.output / args.task / f"seed_{args.seed}"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args, output)


if __name__ == "__main__":
    main()
