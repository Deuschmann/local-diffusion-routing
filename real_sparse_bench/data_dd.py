"""Read the public TU graph archive and make a fixed graph-level split."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch


BINS = (64, 128, 256, 512)
BIN_NAMES = ("<64", "64–127", "128–255", "256–511", "512+")
DATA_SEED = 20261202
OBSERVED_FRACTION = 0.125


@dataclass
class Graph:
    number: int
    y: int
    residue: np.ndarray
    edges: torch.Tensor
    degree: torch.Tensor
    x: torch.Tensor = None

    @property
    def nodes(self):
        return len(self.residue)


def read_archive(path):
    with ZipFile(path) as archive:
        def read(field, **options):
            with archive.open(f"DD/DD_{field}.txt") as stream:
                return np.loadtxt(stream, dtype=np.int64, **options)

        indicator = read("graph_indicator") - 1
        labels = read("graph_labels")
        residue = read("node_labels")
        pairs = read("A", delimiter=",", ndmin=2) - 1
    if len(residue) != len(indicator) or pairs.min() < 0 or pairs.max() >= len(residue):
        raise ValueError("Invalid TU graph archive")
    if (indicator[pairs[:, 0]] != indicator[pairs[:, 1]]).any():
        raise ValueError("Found an edge between distinct graphs")
    np.testing.assert_array_equal(indicator, np.sort(indicator))
    sizes = np.bincount(indicator, minlength=len(labels))
    starts = np.r_[0, sizes.cumsum()]
    valid = pairs[:, 0] != pairs[:, 1]
    pairs = pairs[valid]
    # Canonicalize symmetric contacts and remove repeated copies.
    contacts = np.unique(np.sort(pairs, axis=1), axis=0)
    contact_counts = np.bincount(indicator[contacts[:, 0]], minlength=len(labels))
    offsets = np.r_[0, contact_counts.cumsum()]
    _, target = np.unique(labels, return_inverse=True)
    graphs, exact = [], set()
    for g, (begin, end) in enumerate(zip(starts[:-1], starts[1:])):
        undirected = contacts[offsets[g]:offsets[g+1]] - begin
        kinds = residue[begin:end].copy()
        signature = hashlib.sha256(kinds.tobytes() + undirected.tobytes()).digest()
        if signature in exact:
            continue
        exact.add(signature)
        directed = np.concatenate((undirected, undirected[:, ::-1]), axis=0)
        edges = torch.from_numpy(directed.T.copy())
        deg = torch.bincount(edges[0], minlength=end-begin).float()
        graphs.append(Graph(g, int(target[g]), kinds, edges, deg))
    return graphs, len(labels)


def prepare_data(archive, output):
    graphs, raw_count = read_archive(archive)
    if any(g.nodes <= 0 for g in graphs):
        raise ValueError("Empty graph")
    rng = np.random.default_rng(DATA_SEED)
    splits = {"train": [], "val": [], "test": []}
    for y in range(2):
        for size_bin in range(len(BIN_NAMES)):
            candidates = [g.number for g in graphs if g.y == y and np.searchsorted(
                BINS, g.nodes, side="right") == size_bin]
            ids = rng.permutation(candidates).tolist()
            k = max(1, round(len(ids) * 0.15)) if len(ids) >= 3 else 0
            splits["test"] += ids[:k]
            splits["val"] += ids[k:2*k]
            splits["train"] += ids[2*k:]
    assert sum(map(len, splits.values())) == len(graphs)
    assert len({i for ids in splits.values() for i in ids}) == len(graphs)
    by_id = {g.number: g for g in graphs}
    known = sorted({int(v) for i in splits["train"] for v in by_id[i].residue})

    def describe(ids):
        sample = [by_id[i] for i in ids]
        n = np.array([g.nodes for g in sample])
        m = np.array([g.edges.size(1)//2 for g in sample])
        return {
            "graphs": len(sample), "labels": np.bincount([g.y for g in sample], minlength=2).tolist(),
            "min_nodes": int(n.min()), "median_nodes": float(np.median(n)), "max_nodes": int(n.max()),
            "total_undirected_edges": int(m.sum()), "median_undirected_edges": float(np.median(m)),
            "median_density": float(np.median(2*m/np.maximum(1, n*(n-1)))),
            "size_bins": dict(zip(BIN_NAMES, np.bincount(
                np.searchsorted(BINS, n, side="right"), minlength=len(BIN_NAMES)).tolist())),
        }
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    manifest = {"archive_sha256": digest, "seed": DATA_SEED, "raw_graphs": raw_count,
                "exact_duplicate_graphs_removed": raw_count-len(graphs), "splits": splits,
                "training_residue_vocabulary": known, "stats": {
                    "all": describe(list(by_id)), **{part: describe(ids) for part, ids in splits.items()}}}
    (output / "01_split.json").write_text(json.dumps(manifest, indent=2)+"\n")
    return manifest


def load_data(archive, output):
    manifest = json.loads((output / "01_split.json").read_text())
    if hashlib.sha256(archive.read_bytes()).hexdigest() != manifest["archive_sha256"]:
        raise RuntimeError("Dataset does not match the locked split")
    graphs, _ = read_archive(archive)
    by_id = {g.number: g for g in graphs}
    vocab = {v: i for i, v in enumerate(manifest["training_residue_vocabulary"])}
    for g in graphs:
        kind = torch.tensor([vocab.get(int(v), len(vocab)) for v in g.residue])
        one_hot = torch.nn.functional.one_hot(kind, len(vocab)+1).float()
        # The degree is part of an observed node's input; its endpoints are
        # always known because the original graph topology is given.
        g.x = torch.cat((one_hot, g.degree.log1p().unsqueeze(1)/4), dim=1)
    return {part: [by_id[i] for i in ids] for part, ids in manifest["splits"].items()}


def observe(g, condition, epoch=None):
    if condition == "mixed":
        condition = "full" if (g.number+epoch) % 2 == 0 else "partial"
    mask = torch.ones(g.nodes, dtype=torch.bool)
    if condition == "partial":
        rng = np.random.default_rng([30107, g.number, 0 if epoch is None else epoch+1])
        count = max(1, round(g.nodes*OBSERVED_FRACTION))
        mask.zero_()
        mask[rng.choice(g.nodes, size=count, replace=False)] = True
    return mask


def pack(graphs, condition, epoch=None):
    starts = np.r_[0, np.cumsum([g.nodes for g in graphs])]
    graph_index = torch.repeat_interleave(torch.arange(len(graphs)), torch.from_numpy(np.diff(starts)))
    edges = torch.cat([g.edges+offset for g, offset in zip(graphs, starts)], 1)
    x = torch.cat([g.x for g in graphs])
    return {
        "x": x, "index": graph_index, "edges": edges, "y": torch.tensor([g.y for g in graphs]),
        "mask": torch.cat([observe(g, condition, epoch) for g in graphs]),
        "sizes": np.diff(starts).tolist(), "ids": [g.number for g in graphs],
    }


def batches(graphs, order, condition, epoch=None, max_nodes=5200, max_graphs=24):
    chunk, nodes = [], 0
    for i in order:
        g = graphs[i]
        if chunk and (nodes+g.nodes > max_nodes or len(chunk) >= max_graphs):
            yield pack(chunk, condition, epoch)
            chunk, nodes = [], 0
        chunk.append(g)
        nodes += g.nodes
    if chunk:
        yield pack(chunk, condition, epoch)
