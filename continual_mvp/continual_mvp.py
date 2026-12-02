"""Five-task class-incremental experiment on a growing 6x6 expert grid."""

import argparse
import copy
import gzip
import json
import math
import platform
import struct
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from sklearn.cluster import KMeans
from torch import nn
from torch.nn import functional as F


SIDE = 6
DIM = 64
SLOTS = SIDE ** 2
STEPS = 4
SEEDS = (14, 15, 20, 21)
BATCH = 64
LR = 0.003
TASKS = 5
GROWTH_VARIANTS = ("inherit", "random_init", "freeze_old", "update_all", "uniform")
METHODS = (*GROWTH_VARIANTS, "fixed_local", "dense", "global_moe", "joint")
ADJACENCY = torch.tensor([
    [
        source != target
        and max(abs(source // SIDE - target // SIDE), abs(source % SIDE - target % SIDE)) <= 1
        for target in range(SLOTS)
    ]
    for source in range(SLOTS)
])


def read_idx(path, shape):
    with gzip.open(path, "rb") as stream:
        header = struct.pack(f">{len(shape) + 1}I", 0x0800 + len(shape), *shape)
        if stream.read(len(header)) != header:
            raise ValueError(f"Unexpected IDX header in {path}")
        return np.frombuffer(stream.read(), dtype=np.uint8).reshape(shape)


def vectorize_images(images, *, center=False):
    x = torch.tensor(images, dtype=torch.float32).unsqueeze(1) / 255
    x = F.adaptive_avg_pool2d(x, (8, 8)).flatten(1)
    if center:
        x = x - x.mean(dim=1, keepdim=True)
    return F.normalize(x, dim=-1)


def load_tasks(directory, train_per_class, test_per_class, *, center=False):
    def load_split(prefix, size, limit, seed):
        images = read_idx(directory / f"{prefix}-images-idx3-ubyte.gz", (size, 28, 28))
        labels = read_idx(directory / f"{prefix}-labels-idx1-ubyte.gz", (size,))
        rng = np.random.default_rng(seed)
        groups = []
        for label in range(TASKS * 2):
            available = np.flatnonzero(labels == label)
            groups.append(rng.choice(available, min(limit, len(available)), replace=False))
        indices = np.concatenate(groups)
        x = vectorize_images(images[indices], center=center)
        y = torch.tensor(labels[indices], dtype=torch.long)
        return [(x[y // 2 == task], y[y // 2 == task]) for task in range(TASKS)]

    return (
        load_split("train", 60000, train_per_class, 42),
        load_split("t10k", 10000, test_per_class, 43),
    )


class ClassHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.rows = nn.ParameterList(
            nn.Parameter(torch.randn(DIM) / DIM ** 0.5) for _ in range(TASKS * 2)
        )

    def forward(self, x, seen_classes):
        rows = torch.stack(list(self.rows)[:seen_classes])
        return 12 * F.normalize(x, dim=-1) @ F.normalize(rows, dim=-1).T


class Block(nn.Module):
    def __init__(self, key, gamma):
        super().__init__()
        self.first = nn.Linear(DIM, DIM)
        self.second = nn.Linear(DIM, DIM)
        self.gamma = nn.Parameter(torch.tensor(gamma))
        self.register_buffer("key", F.normalize(key.detach().clone(), dim=0))


def apply_blocks(state, ids, bank):
    first_w, first_b, second_w, second_b, gamma = bank
    hidden = F.gelu(torch.bmm(first_w[ids], state.unsqueeze(2)).squeeze(2) + first_b[ids])
    delta = torch.bmm(second_w[ids], hidden.unsqueeze(2)).squeeze(2) + second_b[ids]
    return state + gamma[ids, None] * delta


def stack_blocks(blocks):
    blocks = list(blocks)
    return tuple(torch.stack(tensors) for tensors in (
        [b.first.weight for b in blocks], [b.first.bias for b in blocks],
        [b.second.weight for b in blocks], [b.second.bias for b in blocks],
        [b.gamma for b in blocks],
    ))


@dataclass
class GrowthEvent:
    parent: int
    slot: int
    key: torch.Tensor


class Grid(nn.Module):
    def __init__(self, x, seed, threshold):
        super().__init__()
        self.threshold = threshold
        centers = KMeans(n_clusters=4, n_init=3, random_state=seed).fit(x.numpy()).cluster_centers_
        self.blocks = nn.ModuleDict(
            {str(slot): self.make_block(torch.from_numpy(center), 0.5)
             for slot, center in zip(SEEDS, centers)}
        )
        self.head = ClassHead()
        self.uniform = False
        self.refresh()

    def refresh(self):
        # This lookup table changes only when a new cell is added.
        self.slots = [int(slot) for slot in self.blocks]
        occupied = torch.zeros(SLOTS, dtype=torch.bool)
        occupied[self.slots] = True
        self.positions = torch.full((SLOTS,), -1, dtype=torch.long)
        self.positions[self.slots] = torch.arange(len(self.slots))
        neighbors = [
            torch.where(ADJACENCY[slot] & occupied)[0].tolist() for slot in range(SLOTS)
        ]
        self.candidates = torch.tensor([row + [-1] * (8 - len(row)) for row in neighbors])
        self.boundary = occupied & (ADJACENCY[:, ~occupied].any(1))

    def add(self, event, seed, inherit):
        if str(event.slot) in self.blocks or not ADJACENCY[event.parent, event.slot]:
            raise ValueError(f"Invalid growth event {event.parent} -> {event.slot}")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            block = self.make_block(event.key, 0.05)
            if inherit:
                sources = [self.blocks[str(slot)] for slot in self.slots
                           if ADJACENCY[event.slot, slot]]
                with torch.no_grad():
                    for name, value in block.named_parameters():
                        if name != "gamma":
                            neighbors = [source.get_parameter(name) for source in sources]
                            value.copy_(torch.stack(neighbors).mean(0) + 0.001 * torch.randn_like(value))
        self.blocks[str(event.slot)] = block
        self.refresh()

    def make_block(self, key, gamma):
        return Block(key, gamma)

    def block_bank(self):
        return stack_blocks(self.blocks.values())

    def transform(self, state, anchor, positions, bank):
        return apply_blocks(state, positions, bank)

    def select_edges(self, table):
        best, indices = table.max(1)
        source = torch.where(best > self.threshold)[0]
        return source, indices[source], table.new_ones(len(source))

    def aggregate_messages(self, values, weights, inverse, size):
        messages = values * weights[:, None]
        return values.new_zeros((size, DIM)).index_add(0, inverse, messages)

    def filter_route_scores(self, cell, candidates, query, scores):
        return scores

    def forward(self, x, seen_classes, *, trace=False, probe=False, capture=False):
        batch = len(x)
        bank = self.block_bank()
        keys = torch.stack([block.key for block in self.blocks.values()])
        sample = torch.arange(batch)
        # The same four seed slots remain the only entry candidates.
        cell = torch.tensor(SEEDS)[(x @ keys[:4].T).argmax(dim=1)]
        state = x
        readout = x
        visited = torch.zeros((batch, SLOTS), dtype=torch.bool)
        visits = torch.zeros((batch, SLOTS), dtype=torch.int32) if trace else None
        scores = torch.zeros(batch, dtype=torch.long) if trace else None
        hits = torch.zeros(SLOTS, dtype=torch.long) if probe else None
        query_sum = x.new_zeros((SLOTS, DIM)) if probe else None
        decisions = [] if capture else None
        for step in range(STEPS):
            output = self.transform(state, x[sample], self.positions[cell], bank)
            counts = torch.bincount(sample, minlength=batch)
            pooled = x.new_zeros(x.shape).index_add(0, sample, output)
            readout = torch.where(counts[:, None] > 0, pooled / counts.clamp_min(1)[:, None], readout)
            visited[sample, cell] = True
            if trace:
                visits[sample, cell] += 1
            if step == STEPS - 1:
                break
            query = F.normalize(output, dim=-1)
            if probe:
                edge = self.boundary[cell]
                hits.index_add_(0, cell[edge], torch.ones_like(cell[edge]))
                query_sum.index_add_(0, cell[edge], query[edge])

            candidates = self.candidates[cell]
            valid = (candidates >= 0) & ~visited[sample[:, None], candidates.clamp_min(0)]
            if self.uniform:
                source, target_index = valid.nonzero(as_tuple=True)
                weight = 1.0 / valid.sum(1)[source]
            else:
                source, target_index = valid.nonzero(as_tuple=True)
                eligible = candidates[source, target_index]
                similarities = (query[source] * keys[self.positions[eligible]]).sum(-1)
                table = output.new_full(candidates.shape, -torch.inf)
                table[source, target_index] = similarities
                table = self.filter_route_scores(cell, candidates, query, table)
                source, target_index, weight = self.select_edges(table)
                if trace:
                    scores.index_add_(0, sample, valid.sum(1))
            targets = candidates[source, target_index]
            if capture:
                stopped = torch.ones_like(cell, dtype=torch.bool)
                stopped[source] = False
                decisions.append((cell, query, stopped, targets, source))
            if not len(source):
                break
            codes, inverse = torch.unique(sample[source] * SLOTS + targets, return_inverse=True)
            state = self.aggregate_messages(output[source], weight, inverse, len(codes))
            sample, cell = codes // SLOTS, codes % SLOTS

        return self.head(readout, seen_classes), {
            "visits": visits, "candidate_scores": scores, "hit_count": hits, "query_sum": query_sum,
            "readout": readout if trace else None,
            "decisions": decisions,
        }


class GlobalMoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(Block(torch.zeros(DIM), 0.5) for _ in range(SLOTS))
        self.router = nn.Linear(DIM, SLOTS)
        self.head = ClassHead()

    def forward(self, x, seen_classes):
        route = self.router(x)
        values, ids = route.topk(2, dim=1)
        transformed = apply_blocks(x.repeat_interleave(2, dim=0), ids.flatten(),
                                   stack_blocks(self.blocks))
        features = (transformed.reshape(len(x), 2, DIM) * values.softmax(1)[..., None]).sum(1)
        usage = F.one_hot(ids, SLOTS).float().mean((0, 1))
        balance = SLOTS * (usage * route.softmax(1).mean(0)).sum()
        return self.head(features, seen_classes), {"aux": 0.01 * balance}


class Dense(nn.Module):
    def __init__(self, target_parameters):
        super().__init__()
        def parameter_gap(width):
            return abs(width ** 2 + (2 * DIM + 2) * width + (1 + 2 * TASKS) * DIM
                       - target_parameters)

        h = min(range(1, math.isqrt(target_parameters) + 1), key=parameter_gap)
        self.body = nn.Sequential(nn.Linear(DIM, h), nn.GELU(),
                                  nn.Linear(h, h), nn.GELU(), nn.Linear(h, DIM))
        self.head = ClassHead()

    def forward(self, x, seen_classes):
        return self.head(x + self.body(x), seen_classes), {}


@torch.no_grad()
def find_growth(model, data, seen_classes, args):
    x, y = data
    # Keep both incoming classes in the probe with no access to the test set.
    per_class = min(args.probe_per_class, len(y) // 2)
    indices = torch.cat([torch.where(y == label)[0][:per_class] for label in y.unique()])
    logits, probe = model(x[indices], seen_classes, probe=True)
    loss = F.cross_entropy(logits, y[indices]).item()
    order = probe["hit_count"].argsort(descending=True, stable=True)
    best_similarity = None
    for slot in order.tolist():
        if not probe["hit_count"][slot]:
            break
        key = F.normalize(probe["query_sum"][slot], dim=0)
        adjacent = [candidate for candidate in model.slots if ADJACENCY[slot, candidate]]
        similarity = max((float(key @ model.blocks[str(k)].key) for k in adjacent), default=-1.0)
        if best_similarity is None:
            best_similarity = similarity
        if loss <= args.loss_threshold or similarity >= args.similarity_threshold:
            continue
        empty = [candidate for candidate in range(SLOTS)
                 if ADJACENCY[slot, candidate] and str(candidate) not in model.blocks]
        target = min(empty, key=lambda i: (abs(i // SIDE - 2.5) + abs(i % SIDE - 2.5), i))
        return GrowthEvent(slot, target, key), {"loss": loss, "similarity": similarity}
    return None, {"loss": loss, "similarity": best_similarity}


def train(model, data, task, epochs, seed, *, block_lrs=None, freeze_old_head=False):
    x, y = data
    seen_classes = 2 * (task + 1)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    groups = []
    if block_lrs is not None:
        for slot, rate in block_lrs.items():
            block = model.blocks[str(slot)]
            if rate:
                block.requires_grad_(True)
                groups.append({"params": block.parameters(), "lr": rate})
    elif isinstance(model, Grid):
        model.blocks.requires_grad_(True)
        groups.append({"params": model.blocks.parameters()})
    else:
        body = model.body if isinstance(model, Dense) else [model.blocks, model.router]
        modules = [body] if isinstance(body, nn.Module) else body
        for module in modules:
            module.requires_grad_(True)
            groups.append({"params": module.parameters()})
    head = list(model.head.rows)[2 * task if freeze_old_head else 0:seen_classes]
    for row in head:
        row.requires_grad_(True)
    groups.append({"params": head})
    optimizer = torch.optim.Adam(groups, lr=LR)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    shuffle = torch.Generator().manual_seed(seed)
    learning_curve = []
    for _ in range(epochs):
        loss_sum, correct = 0.0, 0
        for batch in torch.randperm(len(y), generator=shuffle).split(BATCH):
            logits, trace = model(x[batch], seen_classes)
            classification_loss = F.cross_entropy(logits, y[batch])
            loss_sum += classification_loss.detach().item() * len(batch)
            correct += int((logits.detach().argmax(dim=1) == y[batch]).sum())
            loss = classification_loss + trace.get("aux", 0)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        learning_curve.append({"loss": loss_sum / len(y), "accuracy": correct / len(y)})
    return trainable, learning_curve


@torch.no_grad()
def evaluate(model, tasks, task, new_slots=()):
    seen_classes = 2 * (task + 1)
    accuracies, calls, scores, new_routes, heatmaps = [], [], [], [], []
    for x, y in tasks[:task + 1]:
        correct, routes, comparisons, reach_new = 0, 0, 0, 0
        heat = torch.zeros(SLOTS, dtype=torch.long)
        for images, labels in zip(x.split(BATCH), y.split(BATCH)):
            if isinstance(model, Grid):
                logits, trace = model(images, seen_classes, trace=True)
                visits = trace["visits"]
                routes += int(visits.sum())
                comparisons += int(trace["candidate_scores"].sum())
                heat += (visits > 0).sum(0)
                if new_slots:
                    reach_new += int((visits[:, new_slots] > 0).any(1).sum())
            else:
                logits, _ = model(images, seen_classes)
                if isinstance(model, GlobalMoE):
                    routes += 2 * len(images)
                    comparisons += SLOTS * len(images)
            correct += int((logits.argmax(1) == labels).sum())
        accuracies.append(correct / len(y))
        if isinstance(model, (Grid, GlobalMoE)):
            calls.append(routes / len(y))
            scores.append(comparisons / len(y))
        if isinstance(model, Grid):
            heatmaps.append((heat.double() / len(y)).tolist())
            new_routes.append(reach_new / len(y))
    result = {"accuracy_by_task": accuracies, "average_accuracy": mean(accuracies)}
    if calls:
        result.update(mean_calls=mean(calls), mean_candidate_scores=mean(scores))
    if isinstance(model, Grid):
        result.update(occupied=len(model.slots), heatmaps=heatmaps,
                      occupied_slots=model.slots.copy(), new_slot_hit_by_task=new_routes)
    return result


def local_rates(model, events, mode, data):
    if mode == "update_all":
        return {slot: LR for slot in model.slots}
    rates = {}
    for event in events:
        if mode != "freeze_old":
            for slot in model.slots:
                if ADJACENCY[slot, event.slot]:
                    rates[slot] = 0.05 * LR
    rates.update({event.slot: LR for event in events})
    if not events and mode != "freeze_old":
        # If growth fails, keep the same small local adaptation policy.
        x, _ = data
        indices = x @ torch.stack([model.blocks[str(k)].key for k in SEEDS]).T
        anchor = SEEDS[int(indices.argmax(1).bincount(minlength=4).argmax())]
        rates[anchor] = 0.05 * LR
    return rates


def run_grid(base, mode, seed, train_tasks, test_tasks, args, starts, schedule=None,
             *, observe_stage=None):
    model = copy.deepcopy(base)
    phases = [copy.deepcopy(starts)]
    realized = []
    for task in range(1, TASKS):
        data = train_tasks[task]
        events = []
        probes = []
        if schedule is None:
            for index in range(args.growth_per_task):
                event, diagnostic = find_growth(model, data, 2 * (task + 1), args)
                probes.append(diagnostic)
                if event is None:
                    break
                model.add(event, seed * 1000 + task * 10 + index, inherit=True)
                events.append(event)
            realized.append(events)
        else:
            events = schedule[task - 1]
            for index, event in enumerate(events):
                model.add(event, seed * 1000 + task * 10 + index, inherit=mode != "random_init")
        if mode == "uniform":
            model.uniform = True
        rates = local_rates(model, events, mode, data)
        trainable, curve = train(model, data, task, args.epochs, seed * 10 + task,
                                 block_lrs=rates, freeze_old_head=True)
        new_slots = [event.slot for event in events]
        record = evaluate(model, test_tasks, task, new_slots)
        record.update(parameters=parameter_count(model), trainable=trainable, curve=curve,
                      new_slots=new_slots, probes=probes,
                      growth_edges=[[event.parent, event.slot] for event in events])
        phases.append(record)
        if observe_stage is not None:
            observe_stage(task, model)
        log_phase(seed, mode, task, record)
    return phases, realized


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


def log_phase(seed, mode, task, record):
    acc = record["accuracy_by_task"]
    print(f"seed={seed} {mode} task={task + 1} avg={100 * mean(acc):.2f}% "
          f"new={100 * acc[-1]:.2f}% blocks={record.get('occupied', '-')}", flush=True)


def run_baseline(mode, seed, train_tasks, test_tasks, args, target_parameters):
    model = None
    stages = []
    for task in range(TASKS):
        if model is None or mode == "joint":
            torch.manual_seed(seed)
            model = GlobalMoE() if mode == "global_moe" else Dense(target_parameters)
        data = train_tasks[task]
        if mode == "joint":
            data = tuple(torch.cat(group) for group in zip(*train_tasks[:task+1]))
        trainable, curve = train(model, data, task, args.epochs, seed * 10 + task)
        record = evaluate(model, test_tasks, task)
        record.update(parameters=parameter_count(model), trainable=trainable, curve=curve)
        stages.append(record)
        log_phase(seed, mode, task, record)
    return stages


def route_overlap(heatmaps):
    masses = [torch.tensor(values) for values in heatmaps]
    distributions = [row / row.sum() for row in masses]
    return mean(float(torch.minimum(left, right).sum() / torch.maximum(left, right).sum())
                for i, left in enumerate(distributions) for right in distributions[i+1:])


def summary_row(phases):
    end = phases[-1]
    history = list(zip(*(stage["accuracy_by_task"] + [None] * (TASKS - index - 1)
                         for index, stage in enumerate(phases))))
    result = {
        "final_average": end["average_accuracy"],
        "old_average": mean(end["accuracy_by_task"][:-1]),
        "last_task": end["accuracy_by_task"][-1],
        "forgetting": mean(max(score for score in history[i][:-1] if score is not None)
                           - end["accuracy_by_task"][i] for i in range(TASKS - 1)),
        "final_parameters": end["parameters"],
    }
    for key in ("occupied", "mean_calls", "mean_candidate_scores"):
        if key in end:
            result[key] = end[key]
    if "heatmaps" in end:
        result["route_overlap"] = route_overlap(end["heatmaps"])
        new_stages = [stage for stage in phases[1:] if stage["new_slots"]]
        if new_stages:
            result["old_new_slot_hit"] = mean(mean(stage["new_slot_hit_by_task"][:-1])
                                             for stage in new_stages)
            result["new_new_slot_hit"] = mean(stage["new_slot_hit_by_task"][-1]
                                             for stage in new_stages)
    return result


def draw_heatmap(run, path, dataset):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    maps = run["stages"][-1]["heatmaps"]
    occupied = run["stages"][-1]["occupied_slots"]
    fig, axes = plt.subplots(1, TASKS, figsize=(13, 3.25), layout="constrained")
    fig.suptitle(f"Split {dataset} | Inherited growth after Task 5 | Seed {run['seed']}",
                 fontsize=15, fontweight="medium")
    for task, (heat, axis) in enumerate(zip(maps, axes)):
        data = np.array(heat) * 100
        mask = ~np.isin(np.arange(SLOTS), occupied)
        grid = np.ma.array(data.reshape(SIDE, SIDE), mask=mask.reshape(SIDE, SIDE))
        cmap = plt.colormaps["Blues"].copy()
        cmap.set_bad("#edf0f3")
        plot = axis.imshow(grid, vmin=0, vmax=100, cmap=cmap, interpolation="nearest")
        axis.set_title(f"Task {task + 1} · Classes {2 * task}, {2 * task + 1}", fontsize=10)
        axis.set_xticks(range(SIDE))
        axis.set_yticks(range(SIDE))
        axis.tick_params(length=0, labelsize=7)
        cell_edges = np.arange(-0.5, SIDE, 1)
        axis.set_xticks(cell_edges, minor=True)
        axis.set_yticks(cell_edges, minor=True)
        axis.grid(which="minor", color="white", linewidth=1.25)
        axis.tick_params(which="minor", length=0)
        for location in occupied:
            row, col = divmod(location, SIDE)
            axis.text(col, row, f"{data[location]:.0f}", ha="center", va="center", fontsize=8,
                      color="white" if data[location] >= 55 else "#17334a")
    fig.colorbar(plot, ax=axes, shrink=0.77, label="Test samples visiting cell (%)")
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def save_report(path, report):
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(report, indent=2) + "\n")
    staged.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--dataset", choices=("MNIST", "Fashion-MNIST"), default="MNIST")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--train-per-class", type=int, default=300)
    parser.add_argument("--test-per-class", type=int, default=200)
    parser.add_argument("--probe-per-class", type=int, default=64)
    parser.add_argument("--growth-per-task", type=int, default=3)
    parser.add_argument("--similarity-threshold", type=float, default=0.97)
    parser.add_argument("--loss-threshold", type=float, default=1.10)
    parser.add_argument("--diffusion-threshold", type=float, default=0.30)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if min(args.epochs, args.train_per_class, args.test_per_class,
           args.probe_per_class, args.growth_per_task) < 1:
        parser.error("Epochs, sample counts and growth budget must be positive")
    if args.train_per_class < 2 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use at least 2 training samples per class and unique seeds")
    torch.set_num_threads(2)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_tasks, test_tasks = load_tasks(args.data_dir, args.train_per_class, args.test_per_class)
    settings = {key: value for key, value in vars(args).items() if not isinstance(value, Path)}
    settings.update(grid_side=SIDE, width=DIM, max_steps=STEPS, learning_rate=LR,
                    batch=BATCH, torch=str(torch.__version__), cpu=platform.machine(),
                    task_protocol="test uses all seen class logits and no task IDs")
    report = {"settings": settings, "runs": [], "summary": {}}
    path = args.output_dir / "continual_results.json"
    for seed in args.seeds:
        torch.manual_seed(seed)
        base = Grid(train_tasks[0][0], seed, args.diffusion_threshold)
        trainable, curve = train(base, train_tasks[0], 0, args.epochs, seed * 10)
        start = evaluate(base, test_tasks, 0)
        start.update(parameters=parameter_count(base), trainable=trainable, new_slots=[], curve=curve)
        stages, schedule = run_grid(base, "inherit", seed, train_tasks, test_tasks, args, start)
        target_parameters = stages[-1]["parameters"]
        report["runs"].append({"seed": seed, "method": "inherit", "stages": stages})
        for mode in GROWTH_VARIANTS[1:]:
            stages, _ = run_grid(base, mode, seed, train_tasks, test_tasks, args, start, schedule)
            report["runs"].append({"seed": seed, "method": mode, "stages": stages})
        stages, _ = run_grid(base, "fixed_local", seed, train_tasks, test_tasks, args, start,
                             [[] for _ in range(TASKS - 1)])
        report["runs"].append({"seed": seed, "method": "fixed_local", "stages": stages})
        for mode in ("dense", "global_moe", "joint"):
            stages = run_baseline(mode, seed, train_tasks, test_tasks, args, target_parameters)
            report["runs"].append({"seed": seed, "method": mode, "stages": stages})
        for mode in METHODS:
            metrics = [summary_row(run["stages"]) for run in report["runs"] if run["method"] == mode]
            report["summary"][mode] = {
                key: {"mean": mean(values), "sd": stdev(values) if len(values) > 1 else 0.0}
                for key in metrics[0]
                if (values := [row[key] for row in metrics if key in row])
            }
        save_report(path, report)
        print(f"Completed seed {seed}", flush=True)
    draw_heatmap(report["runs"][0], args.output_dir / "routing_heatmap.png", args.dataset)


if __name__ == "__main__":
    main()
