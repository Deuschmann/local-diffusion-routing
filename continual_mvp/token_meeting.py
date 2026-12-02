"""Test token interaction on exactly balanced pairs of MNIST images."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import continual_mvp as mvp


DIM = 32
BATCH = 128
TASK_NAMES = ("left_parity", "right_parity", "xor")
MODES = ("no_merge", "fixed_merge", "adaptive_merge", "adaptive_no_coincidence",
         "transformer", "concat_mlp")
COORDS = ((1, 1), (2, 1), (1, 4), (2, 4), (2, 2), (2, 3),
          (1, 2), (1, 3), (3, 2), (3, 3))
ENTRY = ((0, 1), (2, 3))
ARM = (4, 5)
JUNCTION = (6, 7, 8, 9)


def load_pairs(directory, prefix, size, groups, seed):
    images = mvp.read_idx(directory / f"{prefix}-images-idx3-ubyte.gz", (size, 28, 28))
    labels = mvp.read_idx(directory / f"{prefix}-labels-idx1-ubyte.gz", (size,))
    return make_pairs(images, labels, groups, seed)


def make_pairs(images, labels, groups, seed):
    rng = np.random.default_rng(seed)
    choices = np.stack([rng.choice(np.flatnonzero(labels % 2 == parity), (groups, 2))
                        for parity in (0, 1)], axis=2)
    pair_ids = np.stack((choices[:, 0, [0, 0, 1, 1]], choices[:, 1, [0, 1, 0, 1]]), axis=2)
    x = mvp.vectorize_images(images[pair_ids.reshape(-1)], center=True)
    x = x.reshape(-1, 2, mvp.DIM)
    parity = torch.tensor(labels[pair_ids.reshape(-1, 2)] % 2, dtype=torch.bool)
    targets = torch.cat((parity, (parity[:, :1] ^ parity[:, 1:])), dim=1).float()
    expected = torch.tensor([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0.]])
    if not torch.equal(targets.reshape(groups, 4, 3), expected.expand(groups, -1, -1)):
        raise RuntimeError("Invalid crossed-pair composition")
    return x, targets


def compare_prototypes(train, test):
    images, labels = train
    x, y = test
    scores = []
    gaps = []
    for task, features in enumerate((images[:, 0], images[:, 1], images.flatten(1))):
        test_features = (x[:, 0], x[:, 1], x.flatten(1))[task]
        features = features.double()
        centers = torch.stack([features[labels[:, task] == label].mean(0) for label in (0, 1)])
        gaps.append(float((centers[1] - centers[0]).norm()))
        centers = F.normalize(centers, dim=1)
        scores.append(test_features.double() @ (centers[1] - centers[0]))
    predictions = torch.stack(scores, dim=1) > 1e-12
    correct = predictions == y.bool()
    direct = dict(zip(TASK_NAMES, correct.double().mean(0).tolist()))
    explicit_xor = ((predictions[:, 0] ^ predictions[:, 1]) == y[:, 2].bool()).double().mean()
    return {"direct": direct, "centroid_gaps": dict(zip(TASK_NAMES, gaps)),
            "xor_of_independent_parity_predictions": float(explicit_xor)}


class OrderedTokens(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(mvp.DIM, DIM)
        self.position = nn.Parameter(torch.randn(2, DIM) * 0.05)
        self.left = nn.Linear(DIM, 1)
        self.right = nn.Linear(DIM, 1)
        self.relation = nn.Linear(DIM, 1)

    def tokenize(self, x):
        return self.embed(x) + self.position

    def readout(self, tokens):
        return torch.cat((self.left(tokens[:, 0]), self.right(tokens[:, 1]),
                          self.relation(tokens.mean(1))), dim=1)


class Transformer(OrderedTokens):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(*[
            nn.TransformerEncoderLayer(DIM, 4, dim_feedforward=96, dropout=0,
                                       activation="gelu", batch_first=True)
            for _ in range(2)
        ])

    def forward(self, x, *, trace=False):
        return self.readout(self.layers(self.tokenize(x))), {}


class ConcatMLP(OrderedTokens):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(2 * DIM, 105), nn.GELU(),
                                    nn.Linear(105, 105), nn.GELU(), nn.Linear(105, DIM))

    def forward(self, x, *, trace=False):
        joint = self.layers(self.tokenize(x).flatten(1))
        return self.readout(joint[:, None].expand(-1, 2, -1)), {}


class Grid(OrderedTokens):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.entry_keys = nn.Parameter(torch.randn(2, 2, DIM) / DIM ** 0.5)
        self.junction_keys = nn.Parameter(torch.randn(len(JUNCTION), DIM) / DIM ** 0.5)
        self.first = nn.Parameter(torch.randn(len(COORDS), DIM, DIM) / DIM ** 0.5)
        self.second = nn.Parameter(torch.randn(len(COORDS), DIM, DIM) / DIM ** 0.5)
        self.first_bias = nn.Parameter(torch.zeros(len(COORDS), DIM))
        self.second_bias = nn.Parameter(torch.zeros(len(COORDS), DIM))
        self.register_buffer("entry", torch.tensor(ENTRY))
        self.register_buffer("arm", torch.tensor(ARM))
        self.register_buffer("junction", torch.tensor(JUNCTION))

    def apply_experts(self, x, ids):
        hidden = F.gelu(torch.bmm(self.first[ids], x.unsqueeze(2)).squeeze(2)
                        + self.first_bias[ids])
        delta = torch.bmm(self.second[ids], hidden.unsqueeze(2)).squeeze(2) + self.second_bias[ids]
        return x + delta

    @staticmethod
    def choose(scores, candidates):
        probs = scores.softmax(dim=-1)
        winner = probs.argmax(dim=-1, keepdim=True)
        p = probs.gather(-1, winner)
        # Forward chooses exactly one cell. The chosen probability gets a
        # straight-through gradient through this gate, while cell IDs are hard.
        gate = 1 + (p - p.detach())
        ids = candidates.expand_as(scores).gather(-1, winner).squeeze(-1)
        return ids, gate, probs

    def forward(self, x, *, trace=False, force_separate=False):
        tokens = self.tokenize(x)
        batch = len(tokens)
        input_scores = 8 * torch.einsum("brd,rkd->brk", F.normalize(tokens, dim=-1),
                                        F.normalize(self.entry_keys, dim=-1))
        first_ids, first_gate, _ = self.choose(input_scores, self.entry)
        first = self.apply_experts((tokens * first_gate).flatten(0, 1), first_ids.flatten())
        arm_ids = self.arm.expand(batch, -1).flatten()
        middle = self.apply_experts(first, arm_ids).reshape(batch, 2, DIM)
        aux = 0
        if self.mode in ("adaptive_merge", "adaptive_no_coincidence"):
            scores = 8 * (F.normalize(middle, dim=-1) @ F.normalize(self.junction_keys, dim=-1).T)
            last_ids, gate, probabilities = self.choose(scores, self.junction)
            if self.mode == "adaptive_merge":
                coincidence = (probabilities[:, 0] * probabilities[:, 1]).sum(1).clamp_min(1e-8)
                aux = -0.02 * coincidence.log().mean()
            messages = middle * gate
        else:
            last_ids = self.junction[:1].expand(batch, 2)
            messages = middle

        if self.mode == "no_merge" or force_separate:
            last = self.apply_experts(messages.flatten(0, 1), last_ids.flatten())
            combined = torch.zeros(batch, dtype=torch.bool, device=x.device)
            calls = torch.full((batch,), 6, device=x.device)
        else:
            sample = torch.arange(batch, device=x.device)[:, None]
            address = sample * len(COORDS) + last_ids
            unique, inverse, counts = address.flatten().unique(return_inverse=True, return_counts=True)
            gathered = messages.new_zeros((len(unique), DIM))
            gathered.index_add_(0, inverse, messages.flatten(0, 1))
            output = self.apply_experts(gathered / counts[:, None], unique % len(COORDS))
            last = output[inverse]
            combined = last_ids[:, 0] == last_ids[:, 1]
            calls = 6 - combined.long()

        final = last.view(batch, 2, DIM) + 0.25 * middle
        diagnostics = {"aux": aux}
        if trace:
            diagnostics.update(combined=combined, calls=calls, junction_ids=last_ids)
        return self.readout(final), diagnostics


def make_model(mode):
    if mode == "transformer":
        return Transformer()
    if mode == "concat_mlp":
        return ConcatMLP()
    return Grid(mode)


def train_model(model, train, epochs, seed):
    x, y = train
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    shuffle = torch.Generator().manual_seed(seed)
    weights = x.new_tensor([0.25, 0.25, 1.0])
    model.train()
    history = []
    for _ in range(epochs):
        losses = []
        for indices in torch.randperm(len(y), generator=shuffle).split(BATCH):
            logits, diagnostics = model(x[indices])
            task_loss = F.binary_cross_entropy_with_logits(logits, y[indices], weight=weights)
            loss = task_loss + diagnostics.get("aux", 0)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(task_loss.detach()))
        history.append(mean(losses))
    return history


@torch.inference_mode()
def evaluate(model, test):
    model.eval()
    x, y = test
    predictions = []
    traces = defaultdict(list)
    for xb in x.split(BATCH):
        logits, trace = model(xb, trace=True)
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite predictions")
        predictions.append(logits > 0)
        for key in ("combined", "calls", "junction_ids"):
            if key in trace:
                traces[key].append(trace[key])
    correct = torch.cat(predictions) == y.bool()
    stats = dict(zip(TASK_NAMES, correct.double().mean(0).tolist()))
    stats["xor_all_four_pairs"] = correct[:, 2].reshape(-1, 4).all(1).double().mean().item()
    if traces:
        stats["collision_rate"] = torch.cat(traces["combined"]).double().mean().item()
        stats["expert_calls"] = torch.cat(traces["calls"]).double().mean().item()
        assigned = torch.cat(traces["junction_ids"]).flatten().bincount(minlength=len(COORDS))
        stats["junction_fraction"] = (assigned[JUNCTION[0]:].double() / assigned.sum()).tolist()

    batch = x[:BATCH]
    for _ in range(8):
        model(batch)
    samples = []
    for _ in range(30):
        start = perf_counter()
        model(batch)
        samples.append((perf_counter() - start) * 1e6 / len(batch))
    stats["cpu_us_per_image_at_batch128"] = median(samples)
    return stats


def summarize(runs):
    summary = {}
    for mode in MODES:
        group = [run["test"] for run in runs if run["mode"] == mode]
        summary[mode] = {}
        for key in group[0]:
            if key == "junction_fraction":
                continue
            values = [row[key] for row in group]
            summary[mode][key] = {"mean": mean(values),
                                  "sd": stdev(values) if len(values) > 1 else None}
        summary[mode]["parameters"] = next(r["parameters"] for r in runs if r["mode"] == mode)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--train-groups", type=int, default=2400)
    parser.add_argument("--test-groups", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    if min(args.train_groups, args.test_groups, args.epochs) < 1:
        parser.error("Group counts and epoch count must be positive")
    torch.set_num_threads(2)
    train = load_pairs(args.data_dir, "train", 60000, args.train_groups, 42)
    test = load_pairs(args.data_dir, "t10k", 10000, args.test_groups, 43)
    baselines = compare_prototypes(train, test)
    print(json.dumps(baselines), flush=True)
    runs = []
    for seed in args.seeds:
        for mode in MODES:
            torch.manual_seed(seed)
            model = make_model(mode)
            history = train_model(model, train, args.epochs, seed)
            result = evaluate(model, test)
            runs.append({"seed": seed, "mode": mode, "test": result, "train_loss": history,
                         "parameters": mvp.parameter_count(model)})
            print(f"seed={seed} mode={mode} xor={100 * result['xor']:.2f}% "
                  f"loss={history[-1]:.4f} collision={result.get('collision_rate', '-')}", flush=True)
    report = {
        "settings": {"train_groups": args.train_groups, "test_groups": args.test_groups,
                     "epochs": args.epochs, "seeds": args.seeds, "width": DIM,
                     "split_seeds": [42, 43], "threads": 2, "torch": str(torch.__version__)},
        "grid_coordinates": COORDS, "baselines": baselines, "runs": runs, "summary": summarize(runs),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mvp.save_report(args.output, report)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
