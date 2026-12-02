"""Run parameter-matched local diffusion benchmarks on classic datasets."""
import argparse
import gzip
import json
import math
import platform
import struct
from statistics import mean, stdev
from time import perf_counter
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn


def neighbors(local):
    rows = []
    for cell in range(64):
        if local:
            row, col = divmod(cell, 8)
            candidates = [
                r * 8 + c
                for r in range(row - 1, row + 2)
                for c in range(col - 1, col + 2)
                if 0 <= r < 8 and 0 <= c < 8 and (r, c) != (row, col)
            ]
            candidates += [-1] * (8 - len(candidates))
        else:
            candidates = [target for target in range(64) if target != cell]
        rows.append(candidates)
    return torch.tensor(rows)


class Diffusion(nn.Module):
    def __init__(self, local, input_dim, classes, *, width=24, steps=4,
                 threshold=0.0, top_k=2):
        super().__init__()
        self.steps, self.threshold, self.top_k = steps, threshold, top_k
        self.encoder = nn.Linear(input_dim, width)
        self.blocks = nn.Parameter(torch.randn(64, width, width) / width**0.5)
        self.query = nn.Linear(width, width, bias=False)
        self.keys = nn.Parameter(torch.randn(64, width))
        self.head = nn.Linear(width, classes)
        self.register_buffer("neighbors", neighbors(local))

    def forward(self, x, measure=False):
        state = self.encoder(x).tanh()
        batch, width = state.shape
        sample = torch.arange(batch, device=x.device)
        cell = torch.full_like(sample, 27)
        last = torch.full((batch, 64), -2, dtype=torch.long, device=x.device)
        pooled = torch.zeros_like(state)
        leaves, calls, depth, scored = (torch.zeros_like(sample) for _ in range(4))

        for step in range(self.steps):
            output = torch.bmm(state.unsqueeze(1), self.blocks[cell]).squeeze(1).tanh()
            last[sample, cell] = step
            if measure:
                calls.index_add_(0, sample, torch.ones_like(sample))
                depth[sample] = step + 1

            if step + 1 == self.steps:
                terminal = torch.ones_like(sample, dtype=torch.bool)
            else:
                candidates = self.neighbors[cell]
                valid = candidates >= 0
                # Score only existing edges, including at grid boundaries. Pad
                # the score table for Top-K without evaluating padded keys.
                source, slot = valid.nonzero(as_tuple=True)
                target = candidates[source, slot]
                query = self.query(output)
                scores = (query[source] * self.keys[target]).sum(dim=1) / width**0.5
                if step:
                    scores = scores - 0.75 * (last[sample[source], target] == step - 1)
                if measure:
                    scored.index_add_(0, sample[source], torch.ones_like(source))
                table = output.new_full(candidates.shape, -torch.inf)
                table[source, slot] = scores
                values, slots = table.topk(self.top_k, dim=1)
                selected = (values > self.threshold) & torch.isfinite(values)
                terminal = ~selected.any(dim=1)

            terminal_sample = sample[terminal]
            pooled = pooled.index_add(0, terminal_sample, output[terminal])
            leaves.index_add_(0, terminal_sample, torch.ones_like(terminal_sample))
            if step + 1 == self.steps:
                break
            parent, rank = selected.nonzero(as_tuple=True)
            if parent.numel() == 0:
                break
            target = candidates[parent, slots[parent, rank]]
            alpha = values[parent, rank].sigmoid()
            codes, inverse = torch.unique(sample[parent] * 64 + target, return_inverse=True)
            messages = alpha.unsqueeze(1) * output[parent]
            state = output.new_zeros((codes.numel(), width)).index_add(0, inverse, messages)
            sample, cell = codes // 64, codes % 64

        logits = self.head(pooled / leaves.unsqueeze(1))
        return logits, (calls, depth, scored)


class MLP(nn.Module):
    def __init__(self, input_dim, classes, width):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(),
            nn.Linear(width, classes),
        )

    def forward(self, x, measure=False):
        return self.layers(x), None


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Unflatten(1, (1, 28, 28)),
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
            nn.Linear(512, 102), nn.ReLU(), nn.Linear(102, 10),
        )

    def forward(self, x, measure=False):
        return self.layers(x), None


BATCH_SIZE = 64
ROUTER_WIDTH = 24
ROUTER_STEPS = 4
ROUTER_THRESHOLD = 0.0
SPLIT_SEED = 42
TABULAR_LOADERS = {
    "iris": load_iris,
    "wine": load_wine,
    "breast_cancer_wisconsin": load_breast_cancer,
}
MODES = ("local_top2", "global_top2", "local_top1", "matched_mlp")


def read_idx(path, shape):
    with gzip.open(path, "rb") as stream:
        header = stream.read(4 * (len(shape) + 1))
        expected = struct.pack(f">{len(shape) + 1}I", 0x0800 + len(shape), *shape)
        if header != expected:
            raise ValueError(f"Unexpected MNIST header in {path}")
        data = stream.read()
    return np.frombuffer(data, dtype=np.uint8).reshape(shape)


def load_mnist(directory, train_size):
    x_train = read_idx(directory / "train-images-idx3-ubyte.gz", (60000, 28, 28))
    y_train = read_idx(directory / "train-labels-idx1-ubyte.gz", (60000,))
    x_test = read_idx(directory / "t10k-images-idx3-ubyte.gz", (10000, 28, 28))
    y_test = read_idx(directory / "t10k-labels-idx1-ubyte.gz", (10000,))
    if train_size < len(y_train):
        train_ids, _ = train_test_split(
            np.arange(len(y_train)), train_size=train_size,
            random_state=SPLIT_SEED, stratify=y_train,
        )
        x_train, y_train = x_train[train_ids], y_train[train_ids]
    return (
        torch.tensor(x_train.reshape(-1, 784), dtype=torch.float32).div_(255),
        torch.tensor(y_train, dtype=torch.long),
        torch.tensor(x_test.reshape(-1, 784), dtype=torch.float32).div_(255),
        torch.tensor(y_test, dtype=torch.long),
    )


def load_tabular(name):
    features, labels = TABULAR_LOADERS[name](return_X_y=True)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED)
    for fold, (train_ids, test_ids) in enumerate(folds.split(features, labels)):
        scaler = StandardScaler().fit(features[train_ids])
        yield fold, (
            torch.tensor(scaler.transform(features[train_ids]), dtype=torch.float32),
            torch.tensor(labels[train_ids], dtype=torch.long),
            torch.tensor(scaler.transform(features[test_ids]), dtype=torch.float32),
            torch.tensor(labels[test_ids], dtype=torch.long),
        )


def make_model(mode, input_dim, classes):
    if mode == "matched_cnn":
        return CNN()
    if mode == "matched_mlp":
        target = 64 * (ROUTER_WIDTH ** 2 + ROUTER_WIDTH) + ROUTER_WIDTH ** 2
        target += (input_dim + 1) * ROUTER_WIDTH + (ROUTER_WIDTH + 1) * classes

        def parameter_gap(width):
            count = 3 * width ** 2 + (input_dim + classes + 4) * width + classes
            return abs(count - target)

        width = min(range(1, math.isqrt(target) + 1), key=parameter_gap)
        return MLP(input_dim, classes, width)
    return Diffusion(
        mode != "global_top2", input_dim, classes,
        width=ROUTER_WIDTH, steps=ROUTER_STEPS, threshold=ROUTER_THRESHOLD,
        top_k=1 if mode == "local_top1" else 2,
    )


@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    predictions, stats = [], []
    for images in x.split(BATCH_SIZE):
        logits, counts = model(images, measure=True)
        predictions.append(logits.argmax(1))
        if counts is not None:
            stats.append(torch.stack(counts))
    labels = torch.cat(predictions)
    result = {
        "test_accuracy": int((labels == y).sum()) / len(y),
        "macro_f1": float(f1_score(y, labels, average="macro", zero_division=0)),
    }
    if stats:
        calls, depth, scores = torch.cat(stats, dim=1).double()
        result.update(
            mean_calls=calls.mean().item(),
            mean_rounds=depth.mean().item(),
            early_stop_fraction=(depth < ROUTER_STEPS).double().mean().item(),
            mean_candidate_scores=scores.mean().item(),
        )
    return result


def run_model(mode, seed, epochs, split):
    x_train, y_train, x_test, y_test = split
    torch.manual_seed(seed)
    model = make_model(mode, x_train.shape[1], len(y_train.unique()))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    shuffle = torch.Generator().manual_seed(seed)
    started = perf_counter()
    for _ in range(epochs):
        for indices in torch.randperm(len(y_train), generator=shuffle).split(BATCH_SIZE):
            optimizer.zero_grad()
            logits, _ = model(x_train[indices])
            nn.functional.cross_entropy(logits, y_train[indices]).backward()
            optimizer.step()
    elapsed = perf_counter() - started
    return {
        "seed": seed,
        "mode": mode,
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_samples": len(y_train),
        "test_samples": len(y_test),
        "train_seconds": round(elapsed, 3),
        **evaluate(model, x_test, y_test),
    }


def summarize(rows):
    summary = []
    for mode in dict.fromkeys(row["mode"] for row in rows):
        runs = [row for row in rows if row["mode"] == mode]
        accuracy = [row["test_accuracy"] for row in runs]
        result = {
            "mode": mode,
            "parameters": runs[0]["parameters"],
            "runs": len(runs),
            "mean_accuracy": mean(accuracy),
            "accuracy_sample_sd": stdev(accuracy) if len(accuracy) > 1 else None,
            "mean_macro_f1": mean(row["macro_f1"] for row in runs),
        }
        for field in ("mean_calls", "mean_rounds", "early_stop_fraction", "mean_candidate_scores"):
            if field in runs[0]:
                result[field] = mean(row[field] for row in runs)
        summary.append(result)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=(*TABULAR_LOADERS, "mnist"),
                        default=[*TABULAR_LOADERS, "mnist"])
    parser.add_argument("--mnist-dir", type=Path,
                        help="Directory containing the four MNIST IDX .gz files")
    parser.add_argument("--mnist-train-size", type=int, default=12000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("classic_results.json"))
    args = parser.parse_args()
    if "mnist" in args.datasets and args.mnist_dir is None:
        parser.error("--mnist-dir is required for MNIST")
    if args.mnist_train_size != 60000 and not 10 <= args.mnist_train_size <= 59990:
        parser.error("MNIST needs 10–59990 samples for stratification, or all 60000")
    if min(args.epochs, args.threads) < 1:
        parser.error("Epochs and threads must be positive")
    torch.set_num_threads(args.threads)

    report = {
        "settings": {
            "epochs": args.epochs, "batch_size": BATCH_SIZE, "split_seed": SPLIT_SEED,
            "mnist_training_subset": args.mnist_train_size,
            "tabular_protocol": "5 stratified folds with training-only standardization",
            "mnist_protocol": "official test set and stratified subset of official training set",
            "optimizer": "Adam", "learning_rate": 0.003, "device": "CPU",
            "torch": str(torch.__version__), "cpu_arch": platform.machine(),
            "threads": args.threads, "experts": 64, "expert_width": ROUTER_WIDTH,
            "max_rounds": ROUTER_STEPS, "threshold": ROUTER_THRESHOLD,
        },
        "datasets": {},
    }
    for dataset in args.datasets:
        if dataset == "mnist":
            split = load_mnist(args.mnist_dir, args.mnist_train_size)
            splits = [(seed, split) for seed in (0, 1, 2)]
            modes = (*MODES, "matched_cnn")
        else:
            splits = load_tabular(dataset)
            modes = MODES
        rows = []
        for seed, split in splits:
            for mode in modes:
                row = run_model(mode, seed, args.epochs, split)
                rows.append(row)
                print(f"{dataset} {mode} seed={seed} "
                      f"accuracy={row['test_accuracy']:.4f} time={row['train_seconds']:.1f}s",
                      flush=True)
        report["datasets"][dataset] = {"runs": rows, "summary": summarize(rows)}
        temporary = args.output.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(args.output)


if __name__ == "__main__":
    main()
