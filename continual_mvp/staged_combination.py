"""Append a relation block to two frozen, sequentially learned image arms."""

import argparse
import copy
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import continual_mvp as mvp
import token_meeting as joint


DIM = joint.DIM
SIDES = ("left", "right")


def load_data(directory, train_groups, test_groups):
    images = mvp.read_idx(directory / "train-images-idx3-ubyte.gz", (60000, 28, 28))
    labels = mvp.read_idx(directory / "train-labels-idx1-ubyte.gz", (60000,))
    rng = np.random.default_rng(4201)
    stage_ids = [[], [], []]
    for digit in range(10):
        partition = np.array_split(rng.permutation(np.flatnonzero(labels == digit)), 3)
        for stage, ids in enumerate(partition):
            stage_ids[stage].extend(ids.tolist())
    if sum(map(len, stage_ids)) != len(labels) or len(set().union(*stage_ids)) != len(labels):
        raise RuntimeError("Training-image partitions must exhaust the dataset without overlap")
    train = []
    for side in range(2):
        source = np.asarray(stage_ids[side])
        picks = np.concatenate([rng.choice(source[labels[source] % 2 == parity],
                                           train_groups, replace=False)
                                for parity in (0, 1)])
        train.append((mvp.vectorize_images(images[picks], center=True),
                      torch.tensor(labels[picks] % 2, dtype=torch.float32)))
    pair_ids = np.asarray(stage_ids[2])
    pair_x, pair_labels = joint.make_pairs(images[pair_ids], labels[pair_ids], train_groups, 42)
    train.append((pair_x, pair_labels[:, 2]))
    test_x, test_labels = joint.load_pairs(directory, "t10k", 10000, test_groups, 43)
    return train, (test_x, test_labels), [len(ids) for ids in stage_ids]


class Residual(nn.Module):
    def __init__(self, output_bias=True):
        super().__init__()
        self.first = nn.Linear(DIM, DIM)
        self.second = nn.Linear(DIM, DIM, bias=output_bias)

    def forward(self, x):
        return x + self.second(F.gelu(self.first(x)))


class StagedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(mvp.DIM, DIM)
        self.position = nn.Parameter(torch.randn(2, DIM) * 0.05)
        self.heads = nn.ModuleDict()
        self.relation = None
        self.relation_kind = None

    def add_side(self, side):
        self.heads[SIDES[side]] = nn.Linear(DIM, 1)

    def add_relation(self, kind):
        self.relation_kind = kind
        if kind == "merge":
            self.relation = nn.Sequential(Residual(output_bias=False), nn.Linear(DIM, 1))
        elif kind == "mlp":
            self.relation = nn.Sequential(nn.Linear(2 * DIM, DIM), nn.GELU(), nn.Linear(DIM, 1))
        elif kind == "linear":
            self.relation = nn.Linear(2 * DIM, 1)

    def parity_logits(self, x, side):
        return self.heads[SIDES[side]](self.side_features(x, side)).squeeze(-1)

    def xor_logits(self, x):
        features = self.pair_features(x)
        representation = features.mean(1) if self.relation_kind == "merge" else features.flatten(1)
        return self.relation(representation).squeeze(-1)


class GrowingGrid(StagedModel):
    def __init__(self):
        super().__init__()
        self.arms = nn.ModuleDict()

    def add_side(self, side):
        super().add_side(side)
        self.arms[SIDES[side]] = nn.Sequential(Residual(), Residual())

    def side_features(self, x, side):
        return self.arms[SIDES[side]](self.embed(x) + self.position[side])

    def pair_features(self, x):
        return torch.stack([self.side_features(x[:, side], side) for side in range(2)], dim=1)


class SharedTransformer(StagedModel):
    def __init__(self):
        super().__init__()
        self.encoder = nn.TransformerEncoderLayer(DIM, 4, dim_feedforward=64, dropout=0,
                                                  activation="gelu", batch_first=True)

    def side_features(self, x, side):
        token = self.embed(x) + self.position[side]
        return self.encoder(token[:, None]).squeeze(1)

    def pair_features(self, x):
        return self.encoder(self.embed(x) + self.position)


def snapshot(model):
    return {name: value.detach().clone() for name, value in model.named_parameters()}


def unchanged(snapshot_before, model):
    params = dict(model.named_parameters())
    return all(torch.equal(previous, params[name]) for name, previous in snapshot_before.items())


def set_trainable(model, prefixes):
    for name, param in model.named_parameters():
        param.requires_grad_(any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes))
    return [param for param in model.parameters() if param.requires_grad]


def fit(model, train, stage, epochs, seed, prefixes):
    x, y = train
    variables = set_trainable(model, prefixes)
    optimizer = torch.optim.AdamW(variables, lr=0.003)
    shuffle = torch.Generator().manual_seed(seed)
    model.train()
    loss_curve = []
    for _ in range(epochs):
        losses = []
        for indices in torch.randperm(len(y), generator=shuffle).split(joint.BATCH):
            features = x[indices]
            logits = model.xor_logits(features) if stage == 2 else model.parity_logits(features, stage)
            loss = F.binary_cross_entropy_with_logits(logits, y[indices])
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        loss_curve.append(mean(losses))
    return {"trainable": sum(param.numel() for param in variables), "loss": loss_curve}


@torch.inference_mode()
def parity_outputs(model, test, sides):
    model.eval()
    x, _ = test
    return [torch.cat([model.parity_logits(batch, side)
                       for batch in x[:, side].split(joint.BATCH)]) for side in range(sides)]


def parity_accuracy(logits, target):
    return [((score > 0) == target[:, side].bool()).double().mean().item()
            for side, score in enumerate(logits)]


@torch.inference_mode()
def relation_outputs(model, test):
    model.eval()
    x, _ = test
    return torch.cat([model.xor_logits(batch) for batch in x.split(joint.BATCH)])


def relation_accuracy(predictions, y):
    correct = predictions == y[:, 2].bool()
    return {"xor": correct.double().mean().item(),
            "all_four": correct.reshape(-1, 4).all(1).double().mean().item()}


def input_baselines(train, test):
    features, y = train[2]
    features = features.flatten(1).double()
    centers = torch.stack([features[y == label].mean(0) for label in (0, 1)])
    test_features = test[0].flatten(1).double()
    unit = F.normalize(centers, dim=1)
    cosine = test_features @ (unit[1] - unit[0])
    centered = features - centers[y.long()]
    cov = centered.T @ centered / (len(features) - 2)
    cov = 0.9 * cov + 0.1 * cov.diagonal().mean() * torch.eye(cov.shape[0], dtype=cov.dtype)
    weights = torch.linalg.solve(cov, centers[1] - centers[0])
    score = (test_features - centers.mean(0)) @ weights
    return {"input_ncm": relation_accuracy(cosine > 1e-12, test[1]),
            "input_lda": relation_accuracy(score > 1e-10, test[1]),
            "xor_centroid_distance": (centers[0] - centers[1]).norm().item()}


def run_seed(seed, train, test, epochs):
    def prepare(model_type):
        torch.manual_seed(seed)
        model = model_type()
        model.add_side(0)
        first = fit(model, train[0], 0, epochs, seed * 10, ("embed", "position", "heads", "arms", "encoder"))
        return model, first, parity_outputs(model, test, 1)

    def learn_right(model, kind):
        record = snapshot(model)
        torch.manual_seed(seed + 1000)
        model.add_side(1)
        if kind == "grid":
            active = ("arms.right", "heads.right")
        elif kind == "backbone_frozen":
            active = ("heads.right",)
        else:
            active = ("heads.right", "embed", "position", "encoder")
        fitted = fit(model, train[1], 1, epochs, seed * 10 + 1, active)
        return fitted, unchanged(record, model), parity_outputs(model, test, 2)

    grid, first_grid, grid_s1 = prepare(GrowingGrid)
    grid_second, grid_frozen_right, grid_s2 = learn_right(grid, "grid")
    tf, first_tf, tf_s1 = prepare(SharedTransformer)
    frozen_tf = copy.deepcopy(tf)
    tf_second, tf_frozen_right, tf_s2 = learn_right(tf, "finetune")
    frozen_second, frozen_right, frozen_s2 = learn_right(frozen_tf, "backbone_frozen")
    if not (grid_frozen_right and torch.equal(grid_s1[0], grid_s2[0])
            and frozen_right and torch.equal(tf_s1[0], frozen_s2[0])):
        raise RuntimeError("An append-only second stage changed an old branch")

    results = []
    configs = (
        ("grid_merge", grid, "merge", False, first_grid, grid_second, grid_s1, grid_s2, grid_frozen_right),
        ("grid_linear", grid, "linear", False, first_grid, grid_second, grid_s1, grid_s2, grid_frozen_right),
        ("grid_mlp_head", grid, "mlp", False, first_grid, grid_second, grid_s1, grid_s2, grid_frozen_right),
        ("grid_rule", grid, "rule", False, first_grid, grid_second, grid_s1, grid_s2, grid_frozen_right),
        ("tf_finetune", tf, "linear", True, first_tf, tf_second, tf_s1, tf_s2, tf_frozen_right),
        ("tf_frozen_linear", tf, "linear", False, first_tf, tf_second, tf_s1, tf_s2, tf_frozen_right),
        ("tf_frozen_mlp", tf, "mlp", False, first_tf, tf_second, tf_s1, tf_s2, tf_frozen_right),
        ("tf_append_mlp", frozen_tf, "mlp", False, first_tf, frozen_second, tf_s1, frozen_s2, frozen_right),
    )
    for mode, base, kind, fine_tune, s1, s2, predicted_s1, predicted_s2, frozen_s2 in configs:
        model = copy.deepcopy(base)
        saved = snapshot(model)
        if kind == "rule":
            training = {"trainable": 0, "loss": []}
            predictions = (predicted_s2[0] > 0) ^ (predicted_s2[1] > 0)
        else:
            torch.manual_seed(seed + 2000)
            model.add_relation(kind)
            active = ("relation", "embed", "position", "encoder") if fine_tune else ("relation",)
            training = fit(model, train[2], 2, epochs, seed * 10 + 2, active)
            predictions = relation_outputs(model, test) > 0
        predicted_s3 = parity_outputs(model, test, 2)
        preserved = unchanged(saved, model)
        logits_match = [torch.equal(a, b) for a, b in zip(predicted_s2, predicted_s3)]
        if not fine_tune and not (preserved and all(logits_match)):
            raise RuntimeError(f"{mode}: frozen parameters or logits changed")
        result = {
            "seed": seed, "mode": mode, "stage_training": [s1, s2, training],
            "stage_accuracy": [parity_accuracy(values, test[1])
                               for values in (predicted_s1, predicted_s2, predicted_s3)],
            "stage2_preserved_stage1_parameters": frozen_s2,
            "stage2_left_logits_equal": torch.equal(predicted_s1[0], predicted_s2[0]),
            "stage3_preserved_old_parameters": preserved, "stage3_old_logits_equal": logits_match,
            "params": mvp.parameter_count(model), **relation_accuracy(predictions, test[1]),
        }
        results.append(result)
        print(f"{seed} {mode}: {result['xor']:.4f}, old {result['stage_accuracy'][-1]}, "
              f"new trainable {training['trainable']}, exact {logits_match}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--train-groups", type=int, default=2400)
    parser.add_argument("--test-groups", type=int, default=1000)
    args = parser.parse_args()
    if min(args.epochs, args.train_groups, args.test_groups) < 1:
        parser.error("Epoch and group counts must be positive")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    train, test, image_partitions = load_data(args.data_dir, args.train_groups, args.test_groups)
    stats = input_baselines(train, test)
    runs = [r for seed in args.seeds for r in run_seed(seed, train, test, args.epochs)]
    summary = {}
    for mode in dict.fromkeys(r["mode"] for r in runs):
        selected = [r for r in runs if r["mode"] == mode]
        xor = [r["xor"] for r in selected]
        summary[mode] = {
            "xor": mean(xor), "xor_sd": stdev(xor) if len(xor) > 1 else None,
            "all_four": mean(r["all_four"] for r in selected),
            "stage_accuracy": [[mean(r["stage_accuracy"][i][j] for r in selected)
                                for j in range(min(i + 1, 2))] for i in range(3)],
            "stage3_trainable": selected[0]["stage_training"][2]["trainable"],
            "params": selected[0]["params"],
            "stage3_old_logits_equal": all(all(r["stage3_old_logits_equal"]) for r in selected),
        }
    settings = {"seeds": args.seeds, "epochs": args.epochs, "train_groups": args.train_groups,
                "test_groups": args.test_groups, "image_partition_sizes": image_partitions,
                "stage_training_sizes": [len(targets) for _, targets in train],
                "image_partition_seed": 4201, "pair_seeds": [42, 43], "width": DIM,
                "threads": 2, "torch": str(torch.__version__), "deterministic_algorithms": True}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mvp.save_report(args.output, {"settings": settings, "baselines": stats,
                                 "runs": runs, "summary": summary})


if __name__ == "__main__":
    main()
