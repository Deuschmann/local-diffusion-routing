"""Reproduce the frozen-old-block variant and probe classification and routing."""

import argparse
import copy
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import torch
from torch.nn import functional as F

import continual_mvp as experiment


@torch.inference_mode()
def predict(model, x):
    model.eval()
    logits, routes, readouts = [], [], []
    for batch in x.split(experiment.BATCH):
        output, trace = model(batch, 2 * experiment.TASKS, trace=True)
        logits.append(output)
        routes.append(trace["visits"] > 0)
        readouts.append(trace["readout"])
    return torch.cat(logits), torch.cat(routes), torch.cat(readouts)


def score(logits, labels, task):
    offset = 2 * task
    task_guess = logits[:, offset:offset + 2].argmax(1) + offset
    return {
        "blind": (logits.argmax(1) == labels).double().mean().item(),
        "task_masked": (task_guess == labels).double().mean().item(),
    }


def compare(snapshot, final, data, task):
    # Frozen weights and keys allow the historical topology to be tested as
    # a counterfactual with exactly the same final ten-class classifier.
    for slot, block in snapshot.blocks.items():
        final_state = final.blocks[slot].state_dict()
        for name, value in block.state_dict().items():
            if not torch.equal(value, final_state[name]):
                raise RuntimeError(f"Previously occupied slot {slot} changed at {name}")
    for index in range(2 * (task + 1)):
        if not torch.equal(snapshot.head.rows[index], final.head.rows[index]):
            raise RuntimeError(f"Previously seen class row {index} changed")

    x, labels = data
    expanded_logits, expanded_route, expanded_features = predict(final, x)
    historical = copy.deepcopy(snapshot)
    historical.head.load_state_dict(final.head.state_dict())
    historical_logits, historical_route, historical_features = predict(historical, x)
    intersection = (expanded_route & historical_route).sum(1)
    union = (expanded_route | historical_route).sum(1)
    similarity = F.cosine_similarity(historical_features.double(), expanded_features.double())
    return {
        "task": task + 1,
        "expanded": score(expanded_logits, labels, task),
        "historical_grid": score(historical_logits, labels, task),
        "route_iou": (intersection.double() / union).mean().item(),
        "exact_route_set": (intersection == union).double().mean().item(),
        "readout_cosine": similarity.mean().item(),
        "readout_cosine_p10": similarity.quantile(0.1).item(),
        "readout_below_0_95": (similarity < 0.95).double().mean().item(),
    }


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=here / "continual_results.json")
    parser.add_argument("--output", type=Path, default=here / "continual_probe_results.json")
    options = parser.parse_args()
    reference = json.loads(options.reference.read_text())
    args = SimpleNamespace(**reference["settings"])
    torch.set_num_threads(2)
    train, test = experiment.load_tasks(options.data_dir, args.train_per_class, args.test_per_class)
    saved = {(run["seed"], run["method"]): run["stages"] for run in reference["runs"]}
    runs = []
    for seed in args.seeds:
        torch.manual_seed(seed)
        base = experiment.Grid(train[0][0], seed, args.diffusion_threshold)
        experiment.train(base, train[0], 0, args.epochs, seed * 10)
        start = experiment.evaluate(base, test, 0)
        inherited, schedule = experiment.run_grid(base, "inherit", seed, train, test, args, start)
        snapshots = {0: base}

        def remember(task, model):
            snapshots[task] = copy.deepcopy(model)

        stages, _ = experiment.run_grid(base, "freeze_old", seed, train, test, args, start,
                                         schedule, observe_stage=remember)
        for name, reproduced in (("inherit", inherited), ("freeze_old", stages)):
            for stage, expected in zip(reproduced, saved[seed, name]):
                if stage["accuracy_by_task"] != expected["accuracy_by_task"]:
                    raise RuntimeError(f"Seed {seed} {name} accuracy differs from the reference")
                if stage["occupied_slots"] != expected["occupied_slots"]:
                    raise RuntimeError(f"Seed {seed} {name} slots differ from the reference")

        final = snapshots[experiment.TASKS - 1]
        tasks = [compare(snapshots[task], final, test[task], task)
                 for task in range(experiment.TASKS - 1)]
        if [row["expanded"]["blind"] for row in tasks] != stages[-1]["accuracy_by_task"][:-1]:
            raise RuntimeError("Expanded-grid probe did not reproduce blind evaluation")
        runs.append({"seed": seed, "tasks": tasks})
        print(f"Seed {seed} probes {json.dumps(tasks)}", flush=True)

    by_task = []
    for task in range(experiment.TASKS - 1):
        rows = [run["tasks"][task] for run in runs]
        by_task.append({
            "task": task + 1,
            **{grid: {metric: mean(row[grid][metric] for row in rows)
                      for metric in ("blind", "task_masked")}
               for grid in ("expanded", "historical_grid")},
            **{metric: mean(row[metric] for row in rows)
               for metric in ("route_iou", "exact_route_set", "readout_cosine",
                              "readout_cosine_p10", "readout_below_0_95")},
        })
    report = {"method": "freeze_old", "reference_reproduced": True,
              "frozen_parameters_verified": True, "runs": runs, "mean_by_task": by_task}
    options.output.parent.mkdir(parents=True, exist_ok=True)
    experiment.save_report(options.output, report)
    print(json.dumps(by_task, indent=2))


if __name__ == "__main__":
    main()
