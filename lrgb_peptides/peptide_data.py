"""Pack official LRGB graph tensors without altering the published splits."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch


SIZES = {"train": 10873, "val": 2331, "test": 2331}
TASKS = {"func": ("peptidesfunc", 10), "struct": ("peptidesstruct", 11)}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def graphs_from_archive(source, name, split):
    with ZipFile(source) as archive, archive.open(f"{name}/{split}.pt") as stream:
        graphs = torch.load(stream, map_location="cpu", weights_only=True)
    if len(graphs) != SIZES[split]:
        raise ValueError(f"Unexpected {name} {split} graph count")
    return graphs


def digest_graph(nodes, bonds, edges):
    signature = hashlib.blake2b(digest_size=16)
    for tensor in (nodes, edges, bonds):
        signature.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
        signature.update(tensor.contiguous().numpy().tobytes())
    return signature.hexdigest()


def prepare(root, cache):
    cache.mkdir(parents=True, exist_ok=True)
    manifest = {"archives": {name: sha256(root/f"{name}.zip") for name, _ in TASKS.values()}, "splits": {}}
    for split in SIZES:
        first = graphs_from_archive(root/"peptidesfunc.zip", "peptidesfunc", split)
        second = graphs_from_archive(root/"peptidesstruct.zip", "peptidesstruct", split)
        nodes, bonds, edges, yf, ys = [], [], [], [], []
        fingerprints = []
        for a, b in zip(first, second):
            # Each task has distinct targets on the same graph in the same order.
            if any(not torch.equal(a[i], b[i]) for i in range(3)):
                raise ValueError("The archives disagree about the graph order or features")
            x, e, ij, y = a
            if (x.shape[1] != 9 or e.shape[1] != 3 or ij.shape != (2, len(e))
                    or y.shape != (1, 10) or b[3].shape != (1, 11)):
                raise ValueError("Malformed official graph tensors")
            if int(ij.min()) < 0 or int(ij.max()) >= len(x) or int(x.min()) < 0 or int(e.min()) < 0:
                raise ValueError("Invalid edge or feature indexing")
            nodes.append(x.to(torch.int16))
            bonds.append(e.to(torch.int16))
            edges.append(ij.to(torch.int32))
            yf.append(y)
            ys.append(b[3])
            fingerprints.append(digest_graph(x, e, ij))
        del first, second
        n_ptr = torch.tensor([0] + [len(x) for x in nodes]).cumsum(0)
        e_ptr = torch.tensor([0] + [len(x) for x in bonds]).cumsum(0)
        x = torch.cat(nodes)
        e = torch.cat(bonds)
        if split == "train":
            # Keep a dedicated unknown category for each field, based on train only.
            manifest["node_cardinalities"] = (x.amax(0).long()+2).tolist()
            manifest["bond_cardinalities"] = (e.amax(0).long()+2).tolist()
        packed = {"x": x, "bond": e, "edge": torch.cat(edges, 1),
                  "node_ptr": n_ptr, "edge_ptr": e_ptr, "func": torch.cat(yf), "struct": torch.cat(ys)}
        path = cache/f"{split}.pt"
        torch.save(packed, path)
        manifest["splits"][split] = {
            "graphs": SIZES[split], "nodes": int(n_ptr[-1]), "directed_edges": int(e_ptr[-1]),
            "sha256": sha256(path), "fingerprints": fingerprints,
        }
        print(f"Prepared {split}: {SIZES[split]} official graphs", flush=True)
    (cache/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")


class Dataset:
    def __init__(self, cache, split, manifest):
        path = cache/f"{split}.pt"
        if sha256(path) != manifest["splits"][split]["sha256"]:
            raise ValueError(f"Packed {split} does not match the manifest")
        self.data = torch.load(path, map_location="cpu", weights_only=True)
        self.sizes = torch.diff(self.data["node_ptr"]).tolist()
        self.n_ptr = self.data["node_ptr"].tolist()
        self.e_ptr = self.data["edge_ptr"].tolist()
        self.node_dims = manifest["node_cardinalities"]
        self.edge_dims = manifest["bond_cardinalities"]
        self.noff = torch.tensor(np.r_[0, np.cumsum(self.node_dims[:-1])])
        self.eoff = torch.tensor(np.r_[0, np.cumsum(self.edge_dims[:-1])])
        self.nlimit = torch.tensor(self.node_dims)-1
        self.elimit = torch.tensor(self.edge_dims)-1
        self.node_width = sum(self.node_dims)
        self.bond_width = sum(self.edge_dims)

    def __len__(self):
        return len(self.sizes)

    def batch(self, ids, task):
        nodes, bonds, sides = [], [], []
        ns = [self.sizes[i] for i in ids]
        start = 0
        for ident, count in zip(ids, ns):
            a, b = self.n_ptr[ident:ident+2]
            c, d = self.e_ptr[ident:ident+2]
            nodes.append(self.data["x"][a:b])
            bonds.append(self.data["bond"][c:d])
            sides.append(self.data["edge"][:, c:d]+start)
            start += count
        x = torch.cat(nodes).long().minimum(self.nlimit)+self.noff
        e = torch.cat(bonds).long().minimum(self.elimit)+self.eoff
        ij = torch.cat(sides, dim=1).long()
        sizes = torch.tensor(ns)
        batch = torch.repeat_interleave(torch.arange(len(ids)), sizes, output_size=len(x))
        outgoing = torch.bincount(ij[0], minlength=len(x)) > 0
        return (torch.zeros(len(x), self.node_width).scatter_(1, x, 1.0),
                torch.zeros(len(e), self.bond_width).scatter_(1, e, 1.0),
                ij, batch, sizes.float(), outgoing, self.data[task][ids])

    def batches(self, order, task, max_nodes):
        chunk, total = [], 0
        for ident in order:
            n = self.sizes[ident]
            if chunk and total+n > max_nodes:
                yield self.batch(chunk, task)
                chunk, total = [], 0
            chunk.append(ident)
            total += n
        if chunk:
            yield self.batch(chunk, task)
