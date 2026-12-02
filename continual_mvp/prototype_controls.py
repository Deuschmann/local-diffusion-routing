"""Input prototypes, prototype readout on the grid, and one-call expert growth."""

import copy
from statistics import mean, stdev

import torch
from torch.nn import functional as F

import continual_mvp as mvp
import routing_guard_pilot as guard


MODES = ("input_ncm", "grid_ce", "grid_ncm", "flat_ce", "flat_ncm")


def prototypes(features, labels):
    unit_features = F.normalize(features, dim=1)
    return {int(label): F.normalize(unit_features[labels == label].mean(0), dim=0)
            for label in labels.unique()}


def run_input_ncm(train, test):
    memory = {}
    stages = []
    for task, (x, labels) in enumerate(train):
        memory.update(prototypes(x, labels))
        keys = torch.stack([memory[label] for label in range(2 * (task + 1))])
        accuracy = [((features @ keys.T).argmax(1) == targets).double().mean().item()
                    for features, targets in test[:task + 1]]
        stages.append({"parameters": 0, "prototype_values": keys.numel(), "mean_calls": 0,
                       "average_accuracy": mean(accuracy), "accuracy_by_task": accuracy})
    return stages


@torch.no_grad()
def set_prototype_readout(model, data, task):
    x, labels = data
    features = torch.cat([model(batch, 2 * (task + 1), trace=True)[1]["readout"]
                          for batch in x.split(mvp.BATCH)])
    for label, key in prototypes(features, labels).items():
        model.head.rows[label].copy_(key)


class FlatPool(guard.GuardedGrid):
    """Scores all present keys in input space, then runs exactly one block."""

    def __init__(self, x, seed, threshold):
        super().__init__(x, seed, threshold)
        self.cohort_sizes = [len(self.slots)]

    def choose(self, x):
        keys = torch.stack([block.key for block in self.blocks.values()])
        scores = x @ keys.T
        offset = self.cohort_sizes[0]
        winner = scores[:, :offset].argmax(1)
        slots = torch.tensor(self.slots, dtype=torch.long)
        row = torch.arange(len(x))
        for group in self.cohort_sizes[1:]:
            new_slots = slots[offset:offset + group]
            group_scores = scores[:, offset:offset + group]
            eligible = group_scores >= self.admission[new_slots]
            best, fallback = group_scores.masked_fill(~eligible, -torch.inf).max(1)
            current = slots[winner]
            stop_scores = (x * self.stop_keys[current]).sum(1)
            stop_scores = stop_scores.masked_fill(~self.stop_present[current], -torch.inf)
            incumbent = torch.maximum(scores[row, winner], stop_scores)
            take = (best > self.threshold) & (best > incumbent)
            winner = torch.where(take, offset + fallback, winner)
            offset += group
        return winner

    def forward(self, x, seen_classes, *, trace=False):
        winner = self.choose(x)
        features = mvp.apply_blocks(x, winner, mvp.stack_blocks(self.blocks.values()))
        diagnostics = {}
        if trace:
            visits = torch.zeros((len(x), mvp.SLOTS), dtype=torch.int32)
            visits[torch.arange(len(x)), torch.tensor(self.slots)[winner]] = 1
            diagnostics.update(visits=visits, readout=features,
                               candidate_scores=torch.full((len(x),), len(self.slots)))
        return self.head(features, seen_classes), diagnostics

    @torch.no_grad()
    def grow(self, features, count, seed, task):
        km = mvp.KMeans(n_clusters=count, n_init=3, random_state=seed * 10 + task)
        groups = km.fit_predict(features.numpy())
        slots = [slot for slot in range(mvp.SLOTS) if str(slot) not in self.blocks][:count]
        for i, slot in enumerate(slots):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed * 1000 + task * 10 + i)
                self.blocks[str(slot)] = mvp.Block(torch.from_numpy(km.cluster_centers_[i]), 0.05)
            guard.set_admission(self, slot, features[torch.from_numpy(groups == i)])
        self.refresh()
        self.cohort_sizes.append(len(slots))
        return slots

    @torch.no_grad()
    def calibrate(self, features, new_slots):
        # Compare aligned vectors in input space. Post-expert queries would
        # require an extra block call before the entrance decision.
        winner_slots = torch.tensor(self.slots)[self.choose(features)]
        for slot in new_slots:
            guard.set_admission(self, slot, features[winner_slots == slot])
        for slot in winner_slots.unique().tolist():
            if not self.stop_present[slot]:
                self.stop_keys[slot] = F.normalize(features[winner_slots == slot].mean(0), dim=0)
                self.stop_present[slot] = True


def run_flat(base, train, test, seed, args, mode, warm_training):
    model = copy.deepcopy(base)
    stages = []
    for task, data in enumerate(train):
        new_slots = []
        if task:
            new_slots = model.grow(data[0], args.growth_per_task, seed, task)
            trainable, curve = mvp.train(model, data, task, args.epochs, seed * 10 + task,
                                         block_lrs=dict.fromkeys(new_slots, mvp.LR),
                                         freeze_old_head=True)
            model.calibrate(data[0], new_slots)
        else:
            trainable, curve = warm_training
        if mode == "flat_ncm":
            set_prototype_readout(model, data, task)
        record = mvp.evaluate(model, test, task, new_slots)
        record.update(new_slots=new_slots, parameters=mvp.parameter_count(model),
                      trainable=trainable, curve=curve)
        stages.append(record)
        mvp.log_phase(seed, mode, task, record)
    return stages


def summarize(runs):
    summary = {}
    for mode in MODES:
        rows = [mvp.summary_row(run["stages"]) for run in runs if run["mode"] == mode]
        summary[mode] = {}
        for key in rows[0]:
            values = [row[key] for row in rows if key in row]
            summary[mode][key] = {"mean": mean(values),
                                  "sd": stdev(values) if len(values) > 1 else None}
    return summary


def run_controls(train, test, args, policy):
    runs = [{"seed": None, "mode": "input_ncm", "stages": run_input_ncm(train, test)}]
    print(f"Input NCM final: {100 * runs[0]['stages'][-1]['average_accuracy']:.2f}%", flush=True)
    for seed in args.seeds:
        grid = guard.prepare(train, seed, args)
        for mode, readout in (("grid_ce", None), ("grid_ncm", set_prototype_readout)):
            stages = guard.run_five(grid, train, test, seed, args, policy, "freeze_old",
                                    update_readout=readout)
            runs.append({"seed": seed, "mode": mode, "stages": stages})
            print(f"Seed {seed} {mode} final: {100 * stages[-1]['average_accuracy']:.2f}%", flush=True)

        torch.manual_seed(seed)
        flat = FlatPool(train[0][0], seed, args.diffusion_threshold)
        warm_training = mvp.train(flat, train[0], 0, args.epochs, seed * 10)
        flat.calibrate(train[0][0], [])
        for mode in ("flat_ce", "flat_ncm"):
            stages = run_flat(flat, train, test, seed, args, mode, warm_training)
            runs.append({"seed": seed, "mode": mode, "stages": stages})
    return {"runs": runs, "summary": summarize(runs)}
