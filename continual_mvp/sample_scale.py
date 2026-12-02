"""Nested training-set scaling test on the fixed 64-dimensional front end."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import architecture_sweep as sweep
import continual_mvp as mvp
import prototype_controls as controls


COUNTS = (300, 1200, 4800)


def nested_training_data(directory, counts):
    images = mvp.read_idx(directory / "train-images-idx3-ubyte.gz", (60000, 28, 28))
    labels = mvp.read_idx(directory / "train-labels-idx1-ubyte.gz", (60000,))
    original_rng = np.random.default_rng(42)
    extension_rng = np.random.default_rng(20261202)
    per_class = []
    original_count = 300
    for label in range(2 * mvp.TASKS):
        available = np.flatnonzero(labels == label)
        if len(available) < max(max(counts), original_count):
            raise ValueError(f"Class {label} has only {len(available)} training images")
        original = original_rng.choice(available, original_count, replace=False)
        remaining = np.setdiff1d(available, original)
        extended = extension_rng.choice(remaining, max(0, max(counts) - original_count),
                                        replace=False)
        indices = np.concatenate((original, extended))[:max(counts)]
        per_class.append(mvp.vectorize_images(images[indices], center=True))
    for count in counts:
        tasks = []
        for task in range(mvp.TASKS):
            left = 2 * task
            features = torch.cat((per_class[left][:count], per_class[left + 1][:count]))
            targets = torch.repeat_interleave(torch.arange(left, left + 2), count)
            tasks.append((features, targets))
        yield count, tasks


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("MNIST", "Fashion-MNIST"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=here / "continual_results.json")
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    args = SimpleNamespace(**json.loads(options.reference.read_text())["settings"])
    torch.set_num_threads(2)
    _, test = mvp.load_tasks(options.data_dir, 300, args.test_per_class, center=True)
    report = {"dataset": options.dataset, "counts": list(COUNTS), "epochs": args.epochs,
              "seeds": args.seeds, "test_per_class": args.test_per_class,
              "task_protocol": "no replay; no test task ID; fixed epochs; nested training sets",
              "results": {}}
    options.output.parent.mkdir(parents=True, exist_ok=True)
    for count, train in nested_training_data(options.data_dir, COUNTS):
        runs = [
            {"seed": None, "mode": "input_ncm", "stages": controls.run_input_ncm(train, test)},
            {"seed": None, "mode": "input_lda", "stages": sweep.run_input_lda(train, test)},
        ]
        print(f"{options.dataset}: {count} training samples per class", flush=True)
        for seed in args.seeds:
            stages, _, _ = sweep.run_grid("grid_mlp", seed, train, test, args)
            runs.append({"seed": seed, "mode": "grid_mlp", "stages": stages})
        summary = sweep.summarize(runs)
        report["results"][str(count)] = {"runs": runs, "summary": summary}
        mvp.save_report(options.output, report)
        print({mode: round(metrics["final_average"]["mean"] * 100, 2)
               for mode, metrics in summary.items()}, flush=True)


if __name__ == "__main__":
    main()
