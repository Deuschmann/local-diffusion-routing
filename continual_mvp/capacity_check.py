"""Compare guarded growth with fixed grids under a locked routing policy."""

import argparse
import copy
import json
from pathlib import Path
from statistics import mean, stdev
from types import SimpleNamespace

import torch
from torch.nn import functional as F

import continual_mvp as mvp
import routing_guard_pilot as guard


POLICY_NAME = "center_stop_admission"
MODES = ("freeze_old", "fixed_local", "fixed16_top3", "fixed16_head_only")
FIXED_GRID = tuple(row * mvp.SIDE + col for row in range(1, 5) for col in range(1, 5))


def initialize_fixed16(features, seed, threshold):
    torch.manual_seed(seed)
    model = guard.GuardedGrid(features, seed, threshold)
    extra = [slot for slot in FIXED_GRID if slot not in model.slots]
    centers = mvp.KMeans(n_clusters=16, n_init=3, random_state=seed).fit(features.numpy())
    pool = F.normalize(torch.from_numpy(centers.cluster_centers_), dim=1)
    seeds = torch.stack([model.blocks[str(slot)].key for slot in mvp.SEEDS])
    # Reserve the four closest centers for seed-equivalent directions. The
    # remaining 12 directions depend only on the first task's training input.
    similarity = seeds @ pool.T
    removed = set()
    for row in similarity:
        removed.add(next(index for index in row.argsort(descending=True).tolist()
                         if index not in removed))
    for slot, index in zip(extra, (i for i in range(len(pool)) if i not in removed)):
        model.blocks[str(slot)] = mvp.Block(pool[index], 0.05)
    model.refresh()
    return model


@torch.no_grad()
def most_used(model, features, seen, count):
    usage = torch.zeros(mvp.SLOTS, dtype=torch.long)
    for batch in features.split(mvp.BATCH):
        _, trace = model(batch, seen, trace=True)
        usage += trace["visits"].sum(0)
    return [slot for slot in usage.argsort(descending=True, stable=True).tolist()
            if usage[slot] > 0][:count]


def run_static(base, train, test, seed, args, mode, warm_curve, warm_trainable):
    model = copy.deepcopy(base)
    phases = []
    for task, data in enumerate(train):
        if task == 0:
            updates = list(model.slots)
            trainable, curve = warm_trainable, warm_curve
        else:
            updates = most_used(model, data[0], 2 * (task + 1), args.growth_per_task)
            if mode == "fixed16_head_only":
                updates = []
            trainable, curve = mvp.train(
                model, data, task, args.epochs, seed * 10 + task,
                block_lrs=dict.fromkeys(updates, mvp.LR), freeze_old_head=True,
            )
            guard.calibrate_stops(model, data[0], 2 * (task + 1))
        record = mvp.evaluate(model, test, task)
        record.update(new_slots=[], parameters=mvp.parameter_count(model), trainable=trainable,
                      curve=curve, updated_slots=updates)
        phases.append(record)
        mvp.log_phase(seed, mode, task, record)
    return phases


def summarize(runs):
    result = {}
    for mode in MODES:
        rows = [mvp.summary_row(run["stages"]) for run in runs if run["mode"] == mode]
        result[mode] = {}
        for key in rows[0]:
            values = [row[key] for row in rows if key in row]
            result[mode][key] = {"mean": mean(values),
                                 "sd": stdev(values) if len(values) > 1 else None}
    return result


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--dataset", choices=("MNIST", "Fashion-MNIST"), required=True)
    parser.add_argument("--reference", type=Path, default=here / "continual_results.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prototype-controls", action="store_true",
                        help="Run input NCM, grid prototype readout and flat growth controls")
    options = parser.parse_args()
    settings = json.loads(options.reference.read_text())["settings"]
    args = SimpleNamespace(**settings)
    torch.set_num_threads(2)
    train, test = mvp.load_tasks(options.data_dir, args.train_per_class, args.test_per_class,
                                 center=True)
    policy = guard.POLICIES[POLICY_NAME]
    if options.prototype_controls:
        from prototype_controls import run_controls

        report = run_controls(train, test, args, policy)
        report.update(dataset=options.dataset, policy=POLICY_NAME, reference_settings=settings)
        options.output.parent.mkdir(parents=True, exist_ok=True)
        mvp.save_report(options.output, report)
        print(json.dumps(report["summary"], indent=2), flush=True)
        return
    runs = []
    for seed in args.seeds:
        growing_base = guard.prepare(train, seed, args)
        for mode in ("freeze_old", "fixed_local"):
            phases = guard.run_five(growing_base, train, test, seed, args, policy, mode)
            runs.append({"seed": seed, "mode": mode, "stages": phases})

        x, _ = train[0]
        fixed = initialize_fixed16(x, seed, args.diffusion_threshold)
        warm_trainable, warm_curve = mvp.train(fixed, train[0], 0, args.epochs, seed * 10)
        guard.calibrate_admission(fixed, x, 2, [slot for slot in fixed.slots if slot not in mvp.SEEDS])
        guard.calibrate_stops(fixed, x, 2)
        for mode in ("fixed16_top3", "fixed16_head_only"):
            phases = run_static(fixed, train, test, seed, args, mode, warm_curve, warm_trainable)
            runs.append({"seed": seed, "mode": mode, "stages": phases})
    report = {"dataset": options.dataset, "policy": POLICY_NAME,
              "reference_settings": settings, "runs": runs, "summary": summarize(runs)}
    options.output.parent.mkdir(parents=True, exist_ok=True)
    mvp.save_report(options.output, report)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
