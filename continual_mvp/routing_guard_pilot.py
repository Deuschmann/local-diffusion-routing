"""No-replay Task 2 screening for local routing guards on the growing grid."""

import argparse
import copy
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import torch
from torch.nn import functional as F

import continual_mvp as mvp


ADMISSION_QUANTILE = 0.20
REPULSION_MARGIN = 0.65
REPULSION_STEPS = 16
REPULSION_LR = 0.25
OLD_HIT_TARGET = 0.15


@dataclass(frozen=True)
class Policy:
    center: bool = False
    stop: bool = False
    admission: bool = False
    repulsion: bool = False


POLICIES = {
    "random_reference": Policy(),
    "stop": Policy(stop=True),
    "center": Policy(center=True),
    "admission": Policy(admission=True),
    "stop_admission": Policy(stop=True, admission=True),
    "center_stop_admission": Policy(center=True, stop=True, admission=True),
    "all_with_repulsion": Policy(center=True, stop=True, admission=True, repulsion=True),
}


class GuardedGrid(mvp.Grid):
    def __init__(self, x, seed, threshold):
        super().__init__(x, seed, threshold)
        self.register_buffer("stop_keys", torch.zeros(mvp.SLOTS, mvp.DIM))
        self.register_buffer("stop_present", torch.zeros(mvp.SLOTS, dtype=torch.bool))
        self.register_buffer("admission", torch.full((mvp.SLOTS,), -torch.inf))

    def filter_route_scores(self, cell, candidates, query, scores):
        floor = self.admission[candidates.clamp_min(0)]
        stop_score = (query * self.stop_keys[cell]).sum(-1)
        stops = self.stop_present[cell, None] & (scores <= stop_score[:, None])
        return scores.masked_fill(stops | (scores < floor), -torch.inf)


@torch.no_grad()
def decisions(model, features, seen):
    return [row for batch in features.split(mvp.BATCH)
            for row in model(batch, seen, capture=True)[1]["decisions"]]


def query_groups(trace, source_slot):
    return torch.cat([query[cell == source_slot] for cell, query, *_ in trace])


@torch.no_grad()
def calibrate_stops(model, features, seen):
    terminal = {}
    for cells, query, stop, _, _ in decisions(model, features, seen):
        for slot in cells[stop].unique().tolist():
            if not model.stop_present[slot]:
                terminal.setdefault(slot, []).append(query[stop & (cells == slot)])
    for slot, batches in terminal.items():
        model.stop_keys[slot] = F.normalize(torch.cat(batches).mean(0), dim=0)
        model.stop_present[slot] = True


def set_admission(model, slot, queries):
    if len(queries):
        key = model.blocks[str(slot)].key
        model.admission[slot] = (queries @ key).quantile(ADMISSION_QUANTILE)


@torch.no_grad()
def calibrate_admission(model, features, seen, new_slots):
    trace = decisions(model, features, seen)
    for slot in new_slots:
        incoming = [query[source[targets == slot]] for _, query, _, targets, source in trace]
        if incoming:
            set_admission(model, slot, torch.cat(incoming))


@dataclass
class Proposal:
    event: mvp.GrowthEvent
    queries: torch.Tensor
    seed: int


def probe_features(data, maximum):
    images, labels = data
    return torch.cat([images[labels == label][:maximum] for label in labels.unique()])


@torch.no_grad()
def propose(model, data, task, seed, args, *, inherit=False):
    draft = copy.deepcopy(model)
    proposals = []
    features = probe_features(data, args.probe_per_class)
    seen = 2 * (task + 1)
    for index in range(args.growth_per_task):
        event, _ = mvp.find_growth(draft, data, seen, args)
        if event is None:
            break
        queries = query_groups(decisions(draft, features, seen), event.parent)
        birth_seed = seed * 1000 + task * 10 + index
        proposals.append(Proposal(event, queries, birth_seed))
        draft.add(event, birth_seed, inherit=inherit)
    return proposals


def repel_key(key, old_keys):
    result = key.clone()
    for _ in range(REPULSION_STEPS):
        excess = ((old_keys @ result) - REPULSION_MARGIN).clamp_min(0)
        # Gradient of 1 - dot(k, key) + mean squared margin violations.
        gradient = -key + 2 * (excess[:, None] * old_keys).mean(0)
        result = F.normalize(result - REPULSION_LR * gradient, dim=0)
    return result


@torch.no_grad()
def open_slots(model, proposals, policy, *, inherit=False):
    old_slots = model.slots.copy()
    events = []
    for proposal in proposals:
        event = proposal.event
        if policy.repulsion:
            old_keys = [model.blocks[str(slot)].key for slot in old_slots
                        if mvp.ADJACENCY[event.slot, slot]]
            if old_keys:
                event = mvp.GrowthEvent(event.parent, event.slot,
                                        repel_key(event.key, torch.stack(old_keys)))
        model.add(event, proposal.seed, inherit=inherit)
        if policy.admission:
            set_admission(model, event.slot, proposal.queries)
        events.append(event)
    return events


def prepare(train, seed, args):
    torch.manual_seed(seed)
    model = GuardedGrid(train[0][0], seed, args.diffusion_threshold)
    mvp.train(model, train[0], 0, args.epochs, seed * 10)
    return model


def quick_check(model, train, test, proposals, policy, *, inherit=False):
    model = copy.deepcopy(model)
    if policy.stop:
        calibrate_stops(model, train[0][0], 2)
    warm = mvp.evaluate(model, test, 0)
    events = open_slots(model, proposals, policy, inherit=inherit)
    slots = [event.slot for event in events]
    with torch.no_grad():
        for slot in slots:
            model.blocks[str(slot)].gamma.zero_()
    old_check = mvp.evaluate(model, test, 0, slots)
    seen_check = mvp.evaluate(model, test, 1, slots)
    return {
        "slots": slots, "stop_slots": model.stop_present.sum().item(),
        "old_hit": old_check["new_slot_hit_by_task"][0],
        "new_hit": seen_check["new_slot_hit_by_task"][1],
        "old_binary_before": warm["average_accuracy"],
        "old_binary_after": old_check["average_accuracy"],
        "admission_floors": {str(slot): float(model.admission[slot]) for slot in slots
                             if torch.isfinite(model.admission[slot])},
    }


def run_five(model, train, test, seed, args, policy, mode, *, update_readout=None):
    model = copy.deepcopy(model)
    if policy.stop:
        calibrate_stops(model, train[0][0], 2)
    if update_readout is not None:
        update_readout(model, train[0], 0)
    phases = [mvp.evaluate(model, test, 0)]
    phases[0].update(new_slots=[], parameters=mvp.parameter_count(model))
    for task in range(1, mvp.TASKS):
        data = train[task]
        proposals = [] if mode == "fixed_local" else propose(model, data, task, seed, args)
        events = open_slots(model, proposals, policy)
        slots = [event.slot for event in events]
        rates = mvp.local_rates(model, events, mode, data)
        trainable, curve = mvp.train(model, data, task, args.epochs, seed * 10 + task,
                                    block_lrs=rates, freeze_old_head=True)
        if policy.admission and slots:
            calibrate_admission(model, data[0], 2 * (task + 1), slots)
        if policy.stop:
            calibrate_stops(model, data[0], 2 * (task + 1))
        if update_readout is not None:
            update_readout(model, data, task)
        phase = mvp.evaluate(model, test, task, slots)
        phase.update(new_slots=slots, parameters=mvp.parameter_count(model),
                     trainable=trainable, curve=curve)
        phases.append(phase)
        mvp.log_phase(seed, mode, task, phase)
    return phases


def summarize_quick(rows):
    summary = {}
    for name in dict.fromkeys(row["policy"] for row in rows):
        group = [row for row in rows if row["policy"] == name]
        summary[name] = {metric: mean(row[metric] for row in group)
                         for metric in ("old_hit", "new_hit", "old_binary_before", "old_binary_after")}
        summary[name]["opened_slots_each_seed"] = [len(row["slots"]) for row in group]
    return summary


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=here / "continual_results.json")
    parser.add_argument("--output", type=Path, default=here / "routing_guard_results.json")
    options = parser.parse_args()
    args = SimpleNamespace(**json.loads(options.reference.read_text())["settings"])
    torch.set_num_threads(2)
    datasets = {center: mvp.load_tasks(options.data_dir, args.train_per_class,
                                       args.test_per_class, center=center)
                for center in (False, True)}
    bases, quick = {}, []
    for seed in args.seeds:
        for center, (train, test) in datasets.items():
            model = prepare(train, seed, args)
            bases[seed, center] = model
            # Hold candidate slot locations and incoming training queries fixed
            # across all policies that use the same input preprocessing.
            shared = propose(model, train[1], 1, seed, args)
            policies = [(name, policy) for name, policy in POLICIES.items()
                        if policy.center == center]
            if not center:
                baseline = propose(model, train[1], 1, seed, args, inherit=True)
                quick.append({"seed": seed, "policy": "inherited_reference",
                              **quick_check(model, train, test, baseline, Policy(), inherit=True)})
            for name, policy in policies:
                row = quick_check(model, train, test, shared, policy)
                quick.append({"seed": seed, "policy": name, **row})
                print(seed, name, 'old hit', row['old_hit'], 'new hit', row['new_hit'],
                      'slots', row['slots'], flush=True)

    summary = summarize_quick(quick)
    # Fixed priority: least intervention first, with STOP preferred to other
    # single-component changes. Empty growth cannot pass the screen.
    selected = next((name for name in POLICIES if name != "random_reference"
                     and all(summary[name]["opened_slots_each_seed"])
                     and summary[name]["old_hit"] < OLD_HIT_TARGET), None)
    report = {
        "settings": {"target_old_hit": OLD_HIT_TARGET, "admission_quantile": ADMISSION_QUANTILE,
                     "repulsion_margin": REPULSION_MARGIN, "repulsion_steps": REPULSION_STEPS,
                     "repulsion_lr": REPULSION_LR, "seeds": args.seeds,
                     "stage2_new_gamma": 0.0, "dataset": args.dataset},
        "quick": quick, "quick_summary": summary, "selected_policy": selected,
    }
    options.output.parent.mkdir(parents=True, exist_ok=True)
    mvp.save_report(options.output, report)
    if selected is not None:
        policy = POLICIES[selected]
        train, test = datasets[policy.center]
        runs = [{"seed": seed, "mode": mode,
                 "stages": run_five(bases[seed, policy.center], train, test, seed, args, policy, mode)}
                for seed in args.seeds for mode in ("freeze_old", "random_init", "fixed_local")]
        report["full_runs"] = runs
        report["full_summary"] = {}
        for mode in ("freeze_old", "random_init", "fixed_local"):
            metrics = [mvp.summary_row(row["stages"]) for row in runs if row["mode"] == mode]
            report["full_summary"][mode] = {key: mean(row[key] for row in metrics if key in row)
                                            for key in metrics[0]}
        mvp.save_report(options.output, report)
    print('Screened policy:', selected, flush=True)


if __name__ == "__main__":
    main()
