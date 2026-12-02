"""Compare fixed mass diffusion and GINE under a matched width and readout protocol."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

import peptide_models
import train_peptides
from convergence_01 import train_convergence as runner
from peptide_data import Dataset, TASKS, sha256
from peptide_models import PeptideModel, sum_at
from train_peptides import atomic_save, objective
from train_peptides_struct_mass_scale import SCALE_REFERENCE, ScaledMassModel, read_json


MODES = ("fixed", "gine")
TASK_ORDER = ("struct", "func")
COSINE_BASE = Path("convergence_01/seed0_80")
SCALED_BASE = Path("struct_mass_scale_01")


class RegressorGINE(PeptideModel):
    def forward(self, batch):
        x, bonds, edges, graph, counts, _, _ = batch
        h = self.atom_encoder(x)
        bond = self.bond_encoder(bonds)
        for _ in range(self.steps):
            h = h + self.residual_gain*self.conv(self.norm(h), edges, bond)
        pooled = sum_at(graph, self.norm(h)*counts[graph].reciprocal()[:, None], len(counts))
        features = torch.cat((pooled*(counts[:, None]/SCALE_REFERENCE),
                              counts.log1p()[:, None]/6), dim=1)
        return self.readout(features)


def readout_config(task):
    return f"pooled_mean_times_N_over_{SCALE_REFERENCE}" if task == "struct" else "pooled_mean"


def build_model(args, data):
    if args.task == "struct":
        if args.mode == "gine":
            return RegressorGINE(args.mode, data.node_width, data.bond_width, 11, args.steps)
        return ScaledMassModel(args.mode, data.node_width, data.bond_width, args.steps)
    return PeptideModel(args.mode, data.node_width, data.bond_width, TASKS[args.task][1], args.steps)


def reference_dir(task, mode):
    root = SCALED_BASE if (task, mode) == ("struct", "fixed") else COSINE_BASE
    return root/f"{task}_{mode}"


def common_protocol(settings):
    excluded = {"width", "query_width", "reaction_hidden", "code", "readout", "variant", "scale_reference"}
    return {name: value for name, value in settings.items() if name not in excluded}


def protocol(run, task, mode):
    args = argparse.Namespace(mode=mode, task=task, variant="original", seed=0,
                              epochs=80, steps=8, lr=0.002, max_nodes=24000, threads=2,
                              cache=Path("data/packed_official"), run=run/f"{task}_{mode}")
    manifest, val_ids, settings = runner.setup(args)
    reference = reference_dir(task, mode)
    lock = read_json(reference/"lock.json")
    if (common_protocol(settings) != common_protocol(lock["settings"])
            or sha256(reference/"state.pt") != lock["state_sha256"]):
        raise RuntimeError(f"Baseline protocol or checkpoint changed: {reference}")
    args.variant = "width_probe"
    settings.update(variant=args.variant, readout=readout_config(task))
    for path in (Path(__file__), Path("train_peptides_struct_mass_scale.py"),
                 Path("convergence_01/ablation_models.py")):
        settings["code"][path.name] = sha256(path)
    return args, manifest, val_ids, settings


def verify_lock(args, settings):
    record = read_json(args.run/"lock.json")
    if (record["settings"] != settings or len(record["history"]) != args.epochs
            or record["state_sha256"] != sha256(args.run/"state.pt")):
        raise RuntimeError(f"Incomplete or changed checkpoint: {args.run}")
    select = max if args.task == "func" else min
    if record["best"]["validation"] != select(row["validation"] for row in record["history"]):
        raise RuntimeError(f"Wrong selection: {args.run}")
    base = read_json(reference_dir(args.task, args.mode)/"lock.json")
    fields = ("epoch", "lr", "batches")
    if any(tuple(a[k] for k in fields) != tuple(b[k] for k in fields)
           for a, b in zip(record["history"], base["history"], strict=True)):
        raise RuntimeError(f"Changed training budget: {args.run}")
    return record


def smoke(run):
    for task in TASK_ORDER:
        sizes = []
        for mode in MODES:
            args, manifest, val_ids, _ = protocol(run, task, mode)
            val = Dataset(args.cache, "val", manifest)
            batch = next(iter(val.batches(val_ids[:12], task, args.max_nodes)))
            torch.manual_seed(args.seed)
            model = build_model(args, val)
            sizes.append(sum(p.numel() for p in model.parameters()))
            logits = model(batch)
            assert logits.shape == batch[-1].shape and torch.isfinite(logits).all()
            objective(task, logits, batch[-1]).backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            if task == "struct":
                raw = PeptideModel(mode, val.node_width, val.bond_width, 11, args.steps)
                raw.load_state_dict(model.state_dict())
                features = []
                with raw.readout.register_forward_pre_hook(lambda _, args: features.append(args[0])):
                    raw(batch)
                z = features[0]
                expected = torch.cat((z[:, :-1]*(batch[4][:, None]/SCALE_REFERENCE), z[:, -1:]), dim=1)
                torch.testing.assert_close(raw.readout(expected), logits, rtol=0, atol=0)
        assert sizes[0] == sizes[1]
        print(f"{task}: fixed and GINE each have {sizes[0]} parameters, finite gradients", flush=True)


def evaluate_all(run, width):
    protocols = [protocol(run, task, mode) for task in TASK_ORDER for mode in MODES]
    locked = [verify_lock(args, settings) for args, _, _, settings in protocols]
    for i in (0, 2):
        if locked[i]["parameters"] != locked[i+1]["parameters"]:
            raise RuntimeError("Parameter budgets differ within the task")
    results = []
    for (args, manifest, _, settings), record in zip(protocols, locked):
        runner.test(args, manifest, settings)
        test = read_json(args.run/"test.json")
        ref = reference_dir(args.task, args.mode)
        reference = read_json(ref/"test.json")
        baseline = read_json(ref/"lock.json")
        assert test["selection"] == record["best"] and reference["selection"] == baseline["best"]
        assert (test["official_graphs"], test["exact_disjoint_graphs"]) == (2331, 2287)
        assert (reference["official_graphs"], reference["exact_disjoint_graphs"]) == (2331, 2287)
        results.append({"task": args.task, "mode": args.mode, "width": width,
                        "parameters": record["parameters"], "checkpoint_sha256": record["state_sha256"],
                        "result": test, "width24_reference": reference,
                        "width24_reference_parameters": baseline["parameters"],
                        "width24_matched_readout": (args.task, args.mode) != ("struct", "gine")})
    atomic_save(run/"summary.json", {"seed": 0, "epochs": 80, "steps": 8, "width": width, "results": results})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("smoke", "train", "test"))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--width", type=int, choices=(24, 48, 64), default=48)
    p.add_argument("--task", choices=TASK_ORDER)
    p.add_argument("--mode", choices=MODES)
    args = p.parse_args()
    if args.phase == "train" and (args.task is None or args.mode is None):
        p.error("train requires both --task and --mode")
    if args.phase != "train" and (args.task is not None or args.mode is not None):
        p.error("smoke and test cover all four runs")
    dims = dict(WIDTH=args.width, QUERY_WIDTH=args.width//3, REACTION_WIDTH=2*args.width)
    # Scope architecture dimensions to this worker and preserve the original locked files.
    with (patch.multiple(peptide_models, **dims), patch.multiple(train_peptides, **dims),
          patch.object(runner, "build_model", build_model)):
        if args.phase == "smoke":
            smoke(args.run)
        elif args.phase == "test":
            evaluate_all(args.run, args.width)
        else:
            a, manifest, val_ids, settings = protocol(args.run, args.task, args.mode)
            runner.train(a, manifest, val_ids, settings)
            runner.lock(a, settings)
            verify_lock(a, settings)


if __name__ == "__main__":
    main()
