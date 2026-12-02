"""Train size-scaled Peptides-struct readouts under the locked cosine protocol."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from convergence_01 import train_convergence as runner
from convergence_01.ablation_models import AblationModel
from peptide_data import Dataset, sha256
from peptide_models import sum_at
from train_peptides import atomic_save, make_model


MODES = ("dynamic", "fixed")
SCALE_REFERENCE = 150
BASELINES = Path("convergence_01/seed0_80")


class ScaledMassModel(AblationModel):
    def __init__(self, mode, atom_width, bond_width, steps):
        super().__init__(mode, atom_width, bond_width, 11, steps, "reference")

    def predict(self, batch, h, mass, initial):
        graph, counts = batch[3:5]
        pooled = sum_at(graph, self.norm(h)*mass[:, None], len(counts))
        pooled = pooled*(counts[:, None]/SCALE_REFERENCE)
        return self.readout(torch.cat((pooled, counts.log1p()[:, None]/6), dim=1))


def build_model(args, data):
    return ScaledMassModel(args.mode, data.node_width, data.bond_width, args.steps)


def read_json(path):
    return json.loads(path.read_text())


def protocol(run, mode):
    args = argparse.Namespace(mode=mode, task="struct", variant="original", seed=0,
                              epochs=80, steps=8, lr=0.002, max_nodes=24000, threads=2,
                              cache=Path("data/packed_official"), run=run/f"struct_{mode}")
    manifest, val_ids, settings = runner.setup(args)
    baseline_dir = BASELINES/f"struct_{mode}"
    baseline = read_json(baseline_dir/"lock.json")
    if settings != baseline["settings"] or baseline["parameters"] != 7068:
        raise RuntimeError(f"Existing baseline uses different settings: {baseline_dir}")
    if sha256(baseline_dir/"state.pt") != baseline["state_sha256"]:
        raise RuntimeError(f"Existing baseline checkpoint changed: {baseline_dir}")
    args.variant = "mass_scaled"
    settings["variant"] = args.variant
    settings["scale_reference"] = SCALE_REFERENCE
    for path in (Path(__file__), Path("convergence_01/ablation_models.py")):
        settings["code"][path.name] = sha256(path)
    return args, manifest, val_ids, settings


@torch.no_grad()
def smoke(args, manifest, val_ids):
    data = Dataset(args.cache, "val", manifest)
    torch.manual_seed(args.seed)
    original = make_model(args.mode, data, args.task, args.steps).eval()
    torch.manual_seed(args.seed)
    scaled = build_model(args, data).eval()
    for key, tensor in original.state_dict().items():
        torch.testing.assert_close(scaled.state_dict()[key], tensor, rtol=0, atol=0)
    assert sum(p.numel() for p in scaled.parameters()) == 7068

    batch = next(iter(data.batches(val_ids[:32], args.task, args.max_nodes)))
    graph, counts = batch[3:5]
    h, mass, initial = scaled.transport(batch)
    pooled = sum_at(graph, scaled.norm(h)*mass[:, None], len(counts))
    count_input = counts.log1p()[:, None]/6
    original_input = torch.cat((pooled, count_input), dim=1)
    torch.testing.assert_close(original.readout(original_input), original(batch), rtol=0, atol=0)
    expected = torch.cat((pooled*(counts[:, None]/SCALE_REFERENCE), count_input), dim=1)
    torch.testing.assert_close(scaled.readout(expected), scaled(batch), rtol=0, atol=0)
    assert initial.shape == h.shape
    print(f"{args.mode}: matched initialization, 7068 parameters, exact readout transformation", flush=True)


def verify_lock(args, settings):
    selection = read_json(args.run/"lock.json")
    if (selection["settings"] != settings or selection["parameters"] != 7068
            or len(selection["history"]) != args.epochs
            or selection["state_sha256"] != sha256(args.run/"state.pt")):
        raise RuntimeError(f"Missing or unmatched validation lock: {args.run}")
    baseline = read_json(BASELINES/f"struct_{args.mode}"/"lock.json")
    schedule = [(row["epoch"], row["lr"], row["batches"]) for row in selection["history"]]
    reference = [(row["epoch"], row["lr"], row["batches"]) for row in baseline["history"]]
    if schedule != reference:
        raise RuntimeError(f"Learning-rate or update schedule differs: {args.run}")
    if selection["best"]["validation"] != min(row["validation"] for row in selection["history"]):
        raise RuntimeError(f"Best validation checkpoint is inconsistent: {args.run}")
    return selection


def test_all(run):
    protocols = [protocol(run, mode) for mode in MODES]
    locked = [verify_lock(args, settings) for args, _, _, settings in protocols]
    results = []
    for (args, manifest, _, settings), selection in zip(protocols, locked):
        runner.test(args, manifest, settings)
        modified = read_json(args.run/"test.json")
        original_dir = BASELINES/f"struct_{args.mode}"
        original = read_json(original_dir/"test.json")
        original_lock = read_json(original_dir/"lock.json")
        assert original["selection"] == original_lock["best"]
        assert modified["selection"] == selection["best"]
        assert (modified["official_graphs"], modified["exact_disjoint_graphs"]) == (2331, 2287)
        assert (original["official_graphs"], original["exact_disjoint_graphs"]) == (2331, 2287)
        results.append({"mode": args.mode, "parameters": selection["parameters"],
                        "original": original, "mass_scaled": modified,
                        "original_checkpoint_sha256": original_lock["state_sha256"],
                        "mass_scaled_checkpoint_sha256": selection["state_sha256"]})
    atomic_save(run/"summary.json", {"task": "struct", "seed": 0, "epochs": 80,
                                    "scale_reference": SCALE_REFERENCE, "results": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "train", "test"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES)
    args = parser.parse_args()
    if args.phase == "train" and args.mode is None:
        parser.error("select one --mode per training process")
    if args.phase == "test" and args.mode is not None:
        parser.error("test evaluates both locked modes")
    # Keep the existing trainer and its locked baseline hashes intact.
    with patch.object(runner, "build_model", build_model):
        if args.phase == "test":
            test_all(args.run)
        else:
            modes = (args.mode,) if args.mode else MODES
            for mode in modes:
                protocol_args, manifest, val_ids, settings = protocol(args.run, mode)
                if args.phase == "smoke":
                    smoke(protocol_args, manifest, val_ids)
                else:
                    runner.train(protocol_args, manifest, val_ids, settings)
                    runner.lock(protocol_args, settings)
                    verify_lock(protocol_args, settings)


if __name__ == "__main__":
    main()
