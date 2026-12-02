"""Test longer fixed diffusion with matched sender and receiver normalization."""

import argparse
import math
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

import peptide_models
import train_peptides
from convergence_01 import train_convergence as runner
from convergence_01.ablation_models import AblationModel
from peptide_data import Dataset, TASKS, sha256
from peptide_models import sum_at
from train_peptides import atomic_save, objective
from train_peptides_struct_mass_scale import SCALE_REFERENCE, read_json
from train_peptides_width import readout_config


DIRECTIONS = ("sender", "receiver")
TASK_ORDER = ("struct", "func")
BASELINE = Path("width_48_01")
DIMS = dict(WIDTH=48, QUERY_WIDTH=16, REACTION_WIDTH=96)
DROPOUT = 0.1


class DirectionalDiffusion(AblationModel):
    def __init__(self, direction, atom_width, bond_width, task, steps):
        super().__init__("fixed", atom_width, bond_width, TASKS[task][1], steps, "reference")
        self.direction = direction
        self.task = task
        self.dropout = nn.Dropout(DROPOUT)

    def outgoing_weights(self, h, edges, bond_bias):
        if self.direction == "sender":
            return super().outgoing_weights(h, edges, bond_bias)
        source, target = edges
        normalized = self.norm(h)
        query, key = self.query(normalized), self.key(normalized)
        similarity = (query[source]*key[target]).sum(dim=1)/math.sqrt(query.size(-1))
        weights = (2*(similarity+bond_bias).tanh()).exp()
        return weights/sum_at(target, weights, len(h))[target]

    def predict(self, batch, h, mass, initial):
        graph, counts = batch[3:5]
        pooled = sum_at(graph, self.norm(h)*mass[:, None], len(counts))
        if self.task == "struct":
            pooled = pooled*(counts[:, None]/SCALE_REFERENCE)
        x = torch.cat((pooled, counts.log1p()[:, None]/6), dim=1)
        for layer in self.readout:
            x = layer(x)
            if isinstance(layer, nn.GELU):
                x = self.dropout(x)
        return x


def build_model(args, data):
    return DirectionalDiffusion(args.mode, data.node_width, data.bond_width, args.task, args.steps)


def protocol(run, steps, task, direction):
    args = argparse.Namespace(mode="fixed", task=task, variant="original", seed=0,
                              epochs=80, steps=steps, lr=0.002, max_nodes=24000, threads=2,
                              cache=Path("data/packed_official"), run=run/f"{task}_{direction}")
    manifest, val_ids, settings = runner.setup(args)
    ref = BASELINE/f"{task}_fixed"
    baseline = read_json(ref/"lock.json")
    ignored = {"variant", "steps", "readout", "code"}
    if (any(settings[key] != baseline["settings"][key] for key in settings.keys()-ignored)
            or baseline["settings"]["readout"] != readout_config(task)
            or sha256(ref/"state.pt") != baseline["state_sha256"]):
        raise RuntimeError(f"Baseline protocol or checkpoint changed: {ref}")
    args.mode = direction
    args.variant = "direction_depth"
    settings.update(mode=direction, variant=args.variant, readout=readout_config(task),
                    dropout=DROPOUT, dropout_location="both readout GELU outputs")
    for name in (__file__, "convergence_01/ablation_models.py", "train_peptides_width.py",
                 "train_peptides_struct_mass_scale.py"):
        path = Path(name)
        settings["code"][path.name] = sha256(path)
    return args, manifest, val_ids, settings


def verify_lock(args, settings):
    record = read_json(args.run/"lock.json")
    ref = read_json(BASELINE/f"{args.task}_fixed"/"lock.json")
    if (record["settings"] != settings or len(record["history"]) != args.epochs
            or record["parameters"] != ref["parameters"]
            or record["state_sha256"] != sha256(args.run/"state.pt")):
        raise RuntimeError(f"Incomplete or changed lock: {args.run}")
    fields = ("epoch", "lr", "batches")
    if any(tuple(a[k] for k in fields) != tuple(b[k] for k in fields)
           for a, b in zip(record["history"], ref["history"], strict=True)):
        raise RuntimeError(f"Changed update budget: {args.run}")
    select = max if args.task == "func" else min
    if record["best"]["validation"] != select(x["validation"] for x in record["history"]):
        raise RuntimeError(f"Invalid checkpoint selection: {args.run}")
    return record


def check_graph_support(data, ids):
    for batch in data.batches(ids, "func", 24000):
        source, target = batch[2]
        has_incoming = torch.bincount(target, minlength=len(batch[0])) > 0
        has_outgoing = torch.bincount(source, minlength=len(batch[0])) > 0
        if not torch.equal(has_incoming, has_outgoing):
            raise RuntimeError("Receiver averaging requires matching incoming and outgoing support")


def smoke(run, steps):
    for task in TASK_ORDER:
        args, manifest, ids, _ = protocol(run, steps, task, "sender")
        data = Dataset(args.cache, "val", manifest)
        if task == "func":
            training = Dataset(args.cache, "train", manifest)
            check_graph_support(training, range(len(training)))
            check_graph_support(data, ids)
        batch = next(iter(data.batches(ids[:20], task, args.max_nodes)))
        graph, counts = batch[3:5]
        weights, end_masses = {}, {}
        params = []
        for direction in DIRECTIONS:
            args.mode = direction
            torch.manual_seed(args.seed)
            model = build_model(args, data)
            params.append({name: value.detach().clone() for name, value in model.named_parameters()})
            h = model.atom_encoder(batch[0])
            bond = model.bond_score(model.bond_encoder(batch[1])).squeeze(1)
            scores = model.outgoing_weights(h, batch[2], bond)
            norm_index = batch[2][int(direction == "receiver")]
            active = torch.bincount(norm_index, minlength=len(h)) > 0
            torch.testing.assert_close(sum_at(norm_index, scores, len(h))[active],
                                       torch.ones(int(active.sum())), rtol=0, atol=2e-6)
            out = model(batch)
            assert out.shape == batch[-1].shape
            objective(task, out, batch[-1]).backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            weights[direction] = scores.detach()
            end_masses[direction] = model.transport(batch)[1].detach()
        assert params[0].keys() == params[1].keys()
        for key in params[0]:
            torch.testing.assert_close(params[0][key], params[1][key], rtol=0, atol=0)
        assert not torch.allclose(weights["sender"], weights["receiver"])
        torch.testing.assert_close(end_masses["receiver"], counts[graph].reciprocal(), rtol=0, atol=2e-7)
        for mass in end_masses.values():
            torch.testing.assert_close(sum_at(graph, mass, len(counts)), torch.ones(len(counts)),
                                       rtol=0, atol=3e-6)
        count = sum(value.numel() for value in params[0].values())
        print(f"{task}: {count} matched parameters, valid axes, finite gradients, graph mass preserved", flush=True)


def test_all(run, steps):
    protocols = [protocol(run, steps, task, d) for task in TASK_ORDER for d in DIRECTIONS]
    records = [verify_lock(args, settings) for args, _, _, settings in protocols]
    for i in (0, 2):
        assert records[i]["parameters"] == records[i+1]["parameters"]
    results, baselines = [], {}
    for (args, manifest, _, settings), record in zip(protocols, records, strict=True):
        if args.task not in baselines:
            test = Dataset(args.cache, "test", manifest)
            check_graph_support(test, range(len(test)))
            baseline_dir = BASELINE/f"{args.task}_fixed"
            base = read_json(baseline_dir/"test.json")
            assert base["selection"] == read_json(baseline_dir/"lock.json")["best"]
            baselines[args.task] = base
        runner.test(args, manifest, settings)
        test = read_json(args.run/"test.json")
        assert test["selection"] == record["best"]
        assert (test["official_graphs"], test["exact_disjoint_graphs"]) == (2331, 2287)
        results.append({"task": args.task, "normalization": args.mode, "parameters": record["parameters"],
                        "result": test, "checkpoint_sha256": record["state_sha256"]})
    atomic_save(run/"summary.json", {"seed": 0, "epochs": 80, "width": 48,
                                    "steps": steps, "dropout": DROPOUT,
                                    "results": results, "baseline_8_step": baselines})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "train", "test"))
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=12, choices=(8, 12, 16))
    parser.add_argument("--task", choices=TASK_ORDER)
    parser.add_argument("--direction", choices=DIRECTIONS)
    args = parser.parse_args()
    if args.phase == "train" and (args.task is None or args.direction is None):
        parser.error("train requires --task and --direction")
    if args.phase != "train" and (args.task is not None or args.direction is not None):
        parser.error("smoke and test cover both directions and tasks")
    with (patch.multiple(peptide_models, **DIMS), patch.multiple(train_peptides, **DIMS),
          patch.object(runner, "build_model", build_model)):
        if args.phase == "smoke":
            smoke(args.run, args.steps)
        elif args.phase == "test":
            test_all(args.run, args.steps)
        else:
            a, manifest, ids, settings = protocol(args.run, args.steps, args.task, args.direction)
            runner.train(a, manifest, ids, settings)
            runner.lock(a, settings)
            verify_lock(a, settings)


if __name__ == "__main__":
    main()
