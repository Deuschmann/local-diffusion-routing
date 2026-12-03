"""Official splits and deterministic, graph-local random-walk encodings."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from lrgb_peptides.peptide_data import Dataset, prepare, sha256

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "lrgb_peptides/data/packed_official"


def random_walk_diagonals(job):
    n, edges, steps = job
    source, target = edges
    adjacency = sp.csr_matrix((np.ones(len(source)), (source, target)), shape=(n, n))
    degree = np.asarray(adjacency.sum(1)).ravel()
    transition = sp.diags(1 / np.maximum(degree, 1)) @ adjacency
    power = sp.eye(n, format="csr")
    result = []
    for _ in range(steps):
        power = power @ transition
        result.append(power.diagonal())
    return np.stack(result, axis=1).astype(np.float32)


def prepare_rwse(cache, split, steps=20, workers=4):
    manifest = json.loads((cache / "manifest.json").read_text())
    data = Dataset(cache, split, manifest)
    destination = cache / f"{split}_rwse{steps}.pt"
    source = {"graph_sha256": manifest["splits"][split]["sha256"], "steps": steps,
              "algorithm": "outgoing random walk, no self loops, diagonal P^1..P^K, float64 powers"}
    meta = destination.with_suffix(".json")
    if destination.exists() and meta.exists():
        record = json.loads(meta.read_text())
        if record["source"] == source and record["sha256"] == sha256(destination):
            return
        raise RuntimeError(f"RWSE cache changed: {destination}")
    jobs = [(n, data.data["edge"][:, data.e_ptr[i]:data.e_ptr[i+1]].numpy(), steps)
            for i, n in enumerate(data.sizes)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        encoded = list(pool.map(random_walk_diagonals, jobs, chunksize=32))
    tmp = destination.with_suffix(".tmp")
    torch.save(torch.from_numpy(np.concatenate(encoded)), tmp)
    tmp.replace(destination)
    meta.write_text(json.dumps({"source": source, "sha256": sha256(destination)}, indent=2)+"\n")
    print(f"RWSE prepared: {split}, {len(data)} graphs", flush=True)


class Graphs(Dataset):
    def __init__(self, cache, split, manifest, use_rwse=True):
        super().__init__(cache, split, manifest)
        self.rwse = None
        if use_rwse:
            path = cache / f"{split}_rwse20.pt"
            meta = json.loads(path.with_suffix(".json").read_text())
            if (meta["source"]["graph_sha256"] != manifest["splits"][split]["sha256"]
                    or meta["sha256"] != sha256(path)):
                raise RuntimeError("RWSE cache/source mismatch")
            self.rwse = torch.load(path, weights_only=True)

    def batch(self, ids, task):
        batch = super().batch(ids, task)
        if self.rwse is None:
            rwse = torch.zeros(len(batch[0]), 20)
        else:
            rwse = torch.cat([self.rwse[self.n_ptr[i]:self.n_ptr[i+1]] for i in ids])
        return (*batch, rwse)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val", "test"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not (args.cache / "manifest.json").exists():
        prepare(args.cache.parent, args.cache)
    for split in args.splits:
        prepare_rwse(args.cache, split, workers=args.workers)


if __name__ == "__main__":
    main()
