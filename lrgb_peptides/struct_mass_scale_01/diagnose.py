"""Compare locked Peptides-struct models by test graph size and by output."""

import argparse
from pathlib import Path

import torch

from peptide_data import Dataset, sha256
from train_peptides import atomic_save, evaluate, make_model
from train_peptides_struct_mass_scale import BASELINES, MODES, build_model, protocol, read_json, verify_lock


def bootstrap(delta):
    rng = torch.Generator().manual_seed(19)
    draws = []
    for _ in range(20):
        index = torch.randint(len(delta), (100, len(delta)), generator=rng)
        draws.append(delta[index].mean(dim=1))
    return torch.quantile(torch.cat(draws), torch.tensor([0.025, 0.975])).tolist()


def analyze(run):
    protocols = [protocol(run, mode) for mode in MODES]
    locked = [verify_lock(args, settings) for args, _, _, settings in protocols]
    summary = read_json(run/"summary.json")
    rows = []
    for (args, manifest, val_ids, settings), lock in zip(protocols, locked):
        val = Dataset(args.cache, "val", manifest)
        val_sizes = torch.tensor(val.sizes)[val_ids].float()
        cutoffs = torch.quantile(val_sizes, torch.tensor([0.25, 0.5, 0.75]), interpolation="lower").long()
        test = Dataset(args.cache, "test", manifest)
        seen = set(manifest["splits"]["train"]["fingerprints"]) | set(manifest["splits"]["val"]["fingerprints"])
        clean = torch.tensor([fp not in seen for fp in manifest["splits"]["test"]["fingerprints"]])
        assert int(clean.sum()) == 2287
        batches = list(test.batches(range(len(test)), args.task, args.max_nodes))
        original = make_model(args.mode, test, args.task, args.steps)
        scaled = build_model(args, test)
        original_checkpoint = BASELINES/f"struct_{args.mode}"/"state.pt"
        scaled_checkpoint = args.run/"state.pt"
        original.load_state_dict(torch.load(original_checkpoint, weights_only=True)["best"]["model"])
        scaled.load_state_dict(torch.load(scaled_checkpoint, weights_only=True)["best"]["model"])
        _, y, orig = evaluate(original, batches, args.task)
        _, ys, pred = evaluate(scaled, batches, args.task)
        torch.testing.assert_close(y, ys, rtol=0, atol=0)
        old_errors, new_errors = (y-orig).abs()[clean], (y-pred).abs()[clean]
        scores = next(r for r in summary["results"] if r["mode"] == args.mode)
        for key, ckpt, errors in (("original", original_checkpoint, old_errors),
                                   ("mass_scaled", scaled_checkpoint, new_errors)):
            assert scores[f"{key}_checkpoint_sha256"] == sha256(ckpt)
            assert abs(float(errors.mean())-scores[key]["test_without_exact_seen"]) < 1e-7

        old, new = old_errors.mean(dim=1), new_errors.mean(dim=1)
        bins = torch.bucketize(torch.tensor(test.sizes)[clean], cutoffs)
        by_size = []
        for group in range(len(cutoffs)+1):
            mask = bins == group
            by_size.append({"n": int(mask.sum()), "original_mae": old[mask].mean().item(),
                            "scaled_mae": new[mask].mean().item(),
                            "mae_reduction": (old[mask]-new[mask]).mean().item()})
        rows.append({"mode": args.mode, "bins": by_size,
                     "target_mae_reductions": (old_errors-new_errors).mean(dim=0).tolist(),
                     "paired_graph_bootstrap_ci": bootstrap(old-new)})
    atomic_save(run/"diagnostics.json", {"scope": "exact-deduplicated test",
                                          "n": 2287,
                                          "validation_size_quartile_cutoffs": cutoffs.tolist(),
                                          "results": rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("struct_mass_scale_01"))
    args = parser.parse_args()
    analyze(args.run)


if __name__ == "__main__":
    main()
