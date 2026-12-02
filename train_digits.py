"""Compare selective diffusion routers with MLP and CNN baselines on Digits."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F


GRID = 8
WIDTH = 32
KEY_WIDTH = 16
STEPS = 4
THRESHOLD = 0.15
COOLDOWN = 2
TOP_K = 2
START = 3 * GRID + 3
SEEDS = (11, 23, 37, 51, 73)


class RoutedClassifier(nn.Module):
    def __init__(self, local, *, width=WIDTH, key_width=KEY_WIDTH,
                 top_k=TOP_K, threshold=THRESHOLD):
        super().__init__()
        self.local = local
        self.top_k = top_k
        self.threshold = threshold
        self.encoder = nn.Linear(64, width)
        self.query = nn.Linear(width, key_width, bias=False)
        self.keys = nn.Parameter(torch.randn(GRID ** 2, key_width))
        self.weights = nn.Parameter(
            torch.randn(GRID ** 2, width, width) / width ** 0.5
        )
        self.head = nn.Linear(width, 10)
        self.register_buffer("all_experts", torch.arange(GRID ** 2))
        offsets = torch.cartesian_prod(torch.arange(-1, 2), torch.arange(-1, 2))
        offsets = offsets[offsets.ne(0).any(dim=-1)]
        positions = torch.cartesian_prod(torch.arange(GRID), torch.arange(GRID))
        neighbors = positions[:, None, :] + offsets[None, :, :]
        valid = ((neighbors >= 0) & (neighbors < GRID)).all(dim=-1)
        neighbors = neighbors.clamp(0, GRID - 1)
        self.register_buffer("neighbors", neighbors[..., 0] * GRID + neighbors[..., 1])
        self.register_buffer("valid_neighbors", valid)

    def forward(self, images, trace=False):
        state = F.gelu(self.encoder(images))
        batch_size = len(images)
        cells = GRID ** 2
        sample = torch.arange(batch_size, device=images.device)
        position = torch.full_like(sample, START)
        last_active = torch.full((batch_size, cells), -COOLDOWN, device=images.device)
        readout = torch.zeros_like(state)
        stats = {
            "scores": 0, "calls": 0, "steps": 0, "early_stops": 0,
            "merged_messages": 0, "cells_used": set(),
        }
        for step in range(STEPS):
            response = F.gelu((self.weights[position] @ state[..., None]).squeeze(-1))
            counts = torch.bincount(sample, minlength=batch_size)
            pooled = torch.zeros_like(readout).index_add(0, sample, response)
            pooled = pooled / counts.clamp_min(1)[:, None]
            readout = torch.where(counts[:, None] > 0, pooled, readout)
            last_active[sample, position] = step

            if trace:
                stats["calls"] += len(position)
                stats["steps"] += int((counts > 0).sum())
                stats["cells_used"].update(position.tolist())
            if step == STEPS - 1:
                break

            query = F.normalize(self.query(response), dim=-1)
            if self.local:
                candidates = self.neighbors[position]
                valid = self.valid_neighbors[position]
                scores = (query[:, None, :] * F.normalize(
                    self.keys[candidates], dim=-1
                )).sum(dim=-1)
            else:
                candidates = self.all_experts.expand(len(position), -1)
                valid = candidates != position[:, None]
                scores = query @ F.normalize(self.keys, dim=-1).T

            if trace:
                stats["scores"] += scores.numel()
            available = step - last_active[sample[:, None], candidates] >= COOLDOWN
            scores = scores.masked_fill(~(valid & available), -torch.inf)
            selected_scores, slots = scores.topk(self.top_k, dim=-1)
            passed = selected_scores > self.threshold
            source, slot = passed.nonzero(as_tuple=True)
            destination_sample = sample[source]
            destination_position = candidates.gather(1, slots)[source, slot]
            if trace:
                stats["early_stops"] += int(
                    ((counts > 0) & (torch.bincount(
                        destination_sample, minlength=batch_size
                    ) == 0)).sum()
                )
            if len(source) == 0:
                break

            # Gates scale messages without canceling for single-source destinations.
            gate = torch.sigmoid(4 * (selected_scores[source, slot] - self.threshold))
            messages = gate[:, None] * response[source]
            destinations = destination_sample * cells + destination_position
            unique, inverse, incoming = destinations.unique(
                return_inverse=True, return_counts=True
            )
            state = messages.new_zeros(len(unique), messages.shape[1]).index_add(
                0, inverse, messages
            )
            state = state / incoming[:, None]
            sample, position = unique // cells, unique % cells
            if trace:
                stats["merged_messages"] += len(source) - len(unique)

        logits = self.head(readout)
        return (logits, stats) if trace else logits


def dense_classifier(width=WIDTH):
    return nn.Sequential(
        nn.Linear(64, width), nn.GELU(),
        nn.Linear(width, width), nn.GELU(),
        nn.Linear(width, width), nn.GELU(),
        nn.Linear(width, 10),
    )


def cnn_classifier():
    return nn.Sequential(
        nn.Unflatten(1, (1, 8, 8)),
        nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.GELU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.GELU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(64 * 2 * 2, 83), nn.GELU(),
        nn.Linear(83, 10),
    )


def train(model, x_train, y_train, epochs, seed):
    batches = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    model.train()
    for _ in range(epochs):
        for indices in torch.randperm(len(x_train), generator=batches).split(64):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x_train[indices]), y_train[indices])
            loss.backward()
            optimizer.step()


@torch.inference_mode()
def evaluate(model, x_test, y_test):
    model.eval()
    result = {}
    if isinstance(model, RoutedClassifier):
        logits, stats = model(x_test, trace=True)
        size = len(x_test)
        result.update(
            scores_per_image=stats["scores"] / size,
            expert_calls_per_image=stats["calls"] / size,
            mean_steps=stats["steps"] / size,
            early_stop_pct=100 * stats["early_stops"] / size,
            merged_messages_per_image=stats["merged_messages"] / size,
            experts_used=len(stats["cells_used"]),
        )
    else:
        logits = model(x_test)

    result["accuracy_pct"] = 100 * (logits.argmax(-1) == y_test).sum().item() / len(y_test)
    return result


def run(epochs, output, *, matched=False):
    torch.set_num_threads(2)
    digits = load_digits()
    train_idx, test_idx = train_test_split(
        np.arange(len(digits.target)), test_size=0.2, random_state=42,
        stratify=digits.target,
    )
    images = torch.tensor(digits.data / 16, dtype=torch.float32)
    labels = torch.tensor(digits.target, dtype=torch.long)
    rows = []
    model_factories = {
        "mlp": dense_classifier,
        "local": lambda: RoutedClassifier(local=True),
        "global": lambda: RoutedClassifier(local=False),
    }
    seeds = SEEDS
    if matched:
        routing = dict(width=24, key_width=24, threshold=0.0)
        model_factories = {
            "local": lambda: RoutedClassifier(local=True, **routing),
            "local_top1": lambda: RoutedClassifier(local=True, top_k=1, **routing),
            "global": lambda: RoutedClassifier(local=False, **routing),
            "mlp_matched": lambda: dense_classifier(width=125),
            "cnn_matched": cnn_classifier,
        }
        seeds = (0, 1, 2)
    print(f"{len(train_idx)} train / {len(test_idx)} test, {epochs} epochs, CPU", flush=True)
    for seed in seeds:
        for name, factory in model_factories.items():
            torch.manual_seed(seed)
            model = factory()
            started = perf_counter()
            train(model, images[train_idx], labels[train_idx], epochs, seed)
            elapsed = perf_counter() - started
            scores = evaluate(model, images[test_idx], labels[test_idx])
            row = dict(model=name, seed=seed, epochs=epochs,
                       parameters=sum(p.numel() for p in model.parameters()),
                       train_seconds=round(elapsed, 3), **scores)
            rows.append(row)
            print(row, flush=True)

    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(
            key for row in rows for key in row
        )))
        writer.writeheader()
        writer.writerows(rows)
    for name in model_factories:
        values = [row["accuracy_pct"] for row in rows if row["model"] == name]
        print(f"{name}: {np.mean(values):.2f}% ± {np.std(values, ddof=1):.2f} pp")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched", action="store_true",
                        help="Run the parameter-matched Digits comparison")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    epochs = args.epochs if args.epochs is not None else (20 if args.matched else 35)
    default_name = "digits_matched_results.csv" if args.matched else "digits_routing_results.csv"
    output = args.output or Path(__file__).with_name(default_name)
    run(epochs, output, matched=args.matched)
