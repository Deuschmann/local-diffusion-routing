"""Check width and matched-backbone effects by graph size on Peptides-struct."""

from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import torch

import peptide_models
from peptide_data import Dataset, sha256
from struct_mass_scale_01.diagnose import bootstrap
from train_peptides import atomic_save, evaluate
from train_peptides_width import build_model, read_json, reference_dir


RUN = Path("width_48_01")


def errors(data, batches, directory, width, mode):
    lock = read_json(directory/"lock.json")
    checkpoint = directory/"state.pt"
    if sha256(checkpoint) != lock["state_sha256"] or lock["settings"]["width"] != width:
        raise RuntimeError(f"Unexpected checkpoint: {directory}")
    args = Namespace(mode=mode, task="struct", steps=lock["settings"]["steps"])
    dims = dict(WIDTH=width, QUERY_WIDTH=width//3, REACTION_WIDTH=2*width)
    with patch.multiple(peptide_models, **dims):
        model = build_model(args, data)
        model.load_state_dict(torch.load(checkpoint, weights_only=True)["best"]["model"])
        _, target, pred = evaluate(model, batches, args.task)
    return (target-pred).abs()


def main():
    summary = read_json(RUN/"summary.json")
    refs = {(a["task"], a["mode"]): a for a in summary["results"]}
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    cache = Path("data/packed_official")
    manifest = read_json(cache/"manifest.json")
    val = Dataset(cache, "val", manifest)
    test = Dataset(cache, "test", manifest)
    seen = set(manifest["splits"]["train"]["fingerprints"])
    val_ids = [i for i, fp in enumerate(manifest["splits"]["val"]["fingerprints"]) if fp not in seen]
    seen.update(manifest["splits"]["val"]["fingerprints"])
    clean = torch.tensor([fp not in seen for fp in manifest["splits"]["test"]["fingerprints"]])
    assert len(val_ids) == 2278 and int(clean.sum()) == 2287
    thresholds = torch.quantile(torch.tensor(val.sizes)[val_ids].float(),
                                torch.tensor([0.25, 0.5, 0.75]), interpolation="lower").long()
    bins = torch.bucketize(torch.tensor(test.sizes)[clean], thresholds)
    batches = list(test.batches(range(len(test)), "struct", 24000))
    models = {"fixed24": (reference_dir("struct", "fixed"), 24, "fixed",
                          refs["struct", "fixed"]["width24_reference"]),
              "fixed48": (RUN/"struct_fixed", 48, "fixed", refs["struct", "fixed"]["result"]),
              "gine48": (RUN/"struct_gine", 48, "gine", refs["struct", "gine"]["result"])}
    values = {}
    for label, (directory, width, mode, expected) in models.items():
        metric = errors(test, batches, directory, width, mode)
        assert abs(metric.mean().item()-expected["official_test"]) < 1e-7
        clean_metric = metric[clean]
        assert abs(clean_metric.mean().item()-expected["test_without_exact_seen"]) < 1e-7
        values[label] = clean_metric.mean(dim=1)
    rows = [{"graphs": int((bins==i).sum()), "mae": {name: x[bins==i].mean().item() for name,x in values.items()}}
            for i in range(len(thresholds)+1)]
    ci = {name: bootstrap(values[base]-values["fixed48"]) for name, base in
          (("width_gain", "fixed24"), ("matched_gine_gain", "gine48"))}
    atomic_save(RUN/"struct_size_diagnostics.json",
                {"scope": "exact-deduplicated test", "n": int(clean.sum()), "node_cutoffs": thresholds.tolist(),
                 "rows": rows, "graph_bootstrap_95": ci})
    print(rows, ci)


if __name__ == "__main__":
    main()
