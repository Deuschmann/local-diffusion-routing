"""Paired cross-dataset replication of shared sender and receiver diffusion."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter
from unittest.mock import patch

import torch
import torch_geometric
from torch.nn import functional as F
from torch_geometric.datasets import ZINC

STAGE = Path(__file__).resolve().parent
PROJECT = STAGE.parent
sys.path[:0] = [str(PROJECT), str(PROJECT / "lrgb_peptides")]

import peptide_models
from convergence_01.ablation_models import AblationModel
from peptide_models import PeptideModel, sum_at
from real_sparse_bench.data_dd import load_data as load_dd
from train_peptides import atomic_save, batch_to, execution_device, measure_step
from peptide_data import sha256

MODES = ("sender", "receiver", "gine")
SEEDS = (0, 1, 2)
SPLITS = ("train", "val", "test")
DIMS = dict(WIDTH=48, QUERY_WIDTH=16, REACTION_WIDTH=96)
EPOCHS = 80
STEPS = 8
LR = 0.002
THREADS = 2
MAX_NODES = 6000
MAX_GRAPHS = 256
DD_PATH = PROJECT / "real_sparse_bench"
ZINC_PATH = STAGE / "data" / "ZINC"
DEFAULT_OUTPUT = PROJECT / "runs_local" / "cross_graph"


class Diffusion(AblationModel):
    def __init__(self, direction, atom_width, bond_width):
        super().__init__("fixed", atom_width, bond_width, 1, STEPS, "reference")
        self.direction = direction

    def outgoing_weights(self, h, edges, bond_bias):
        source, target = edges
        normalized = self.norm(h)
        query, key = self.query(normalized), self.key(normalized)
        similarity = (query[source] * key[target]).sum(1) / math.sqrt(query.size(1))
        positive = (2 * (similarity + bond_bias).tanh()).exp()
        index = source if self.direction == "sender" else target
        return positive / sum_at(index, positive, len(h))[index]


def model_for(mode, first_graph):
    x, edge_attr, _, _ = first_graph
    with patch.multiple(peptide_models, **DIMS):
        if mode == "gine":
            return PeptideModel(mode, x.size(1), edge_attr.size(1), 1, STEPS)
        return Diffusion(mode, x.size(1), edge_attr.size(1))


def load_graphs(dataset, split):
    if dataset == "zinc":
        data = ZINC(str(ZINC_PATH), subset=True, split=split)
        graphs = []
        for graph in data:
            x = F.one_hot(graph.x.flatten(), data.num_atom_types).float()
            bonds = F.one_hot(graph.edge_attr.flatten(), data.num_bond_types).float()
            graphs.append((x, bonds, graph.edge_index, float(graph.y.item())))
        return graphs
    data = load_dd(DD_PATH / "data" / "DD.zip", DD_PATH / "dd_v2")
    return [(g.x, g.x.new_ones((g.edges.size(1), 1)), g.edges, float(g.y))
            for g in data[split]]


def graph_signature(graph):
    x, bonds, edges, _ = graph
    source, target = edges
    order = (source * len(x) + target).argsort(stable=True)
    digest = hashlib.sha256()
    for tensor in (x, edges[:, order], bonds[order]):
        digest.update(str(tensor.shape).encode())
        digest.update(tensor.contiguous().numpy().tobytes())
    return digest.digest()


def pack(graphs):
    sizes = torch.tensor([len(x) for x, _, _, _ in graphs])
    offsets = (sizes.cumsum(0) - sizes).tolist()
    membership = torch.repeat_interleave(torch.arange(len(graphs)), sizes)
    nodes = torch.cat([x for x, _, _, _ in graphs])
    bonds = torch.cat([b for _, b, _, _ in graphs])
    edges = torch.cat([e + off for (_, _, e, _), off in zip(graphs, offsets)], dim=1)
    source, target = edges
    can_send = torch.bincount(source, minlength=len(nodes)) > 0
    labels = torch.tensor([y for _, _, _, y in graphs]).unsqueeze(1)
    return nodes, bonds, edges, membership, sizes.float(), can_send, labels


def batches(graphs, order):
    members, nodes = [], 0
    for index in order:
        graph = graphs[index]
        size = len(graph[0])
        if members and (nodes + size > MAX_NODES or len(members) == MAX_GRAPHS):
            yield pack(members)
            members, nodes = [], 0
        members.append(graph)
        nodes += size
    if members:
        yield pack(members)


@torch.inference_mode()
def evaluate(model, inputs, dataset):
    model.eval()
    device = next(model.parameters()).device
    scores = torch.cat([model(batch_to(batch, device)).cpu() for batch in inputs]).flatten().double()
    y = torch.cat([batch[-1].cpu() for batch in inputs]).flatten().double()
    if not torch.isfinite(scores).all():
        raise RuntimeError("Non-finite output")
    if dataset == "zinc":
        return {"mae": float((scores - y).abs().mean())}, scores
    correct = (scores > 0) == y.bool()
    return {
        "accuracy": float(correct.double().mean()),
        "balanced_accuracy": mean(float(correct[y == label].double().mean())
                                  for label in (0, 1)),
    }, scores


def settings(dataset, train, val):
    counts = {"train": len(train), "val": len(val)}
    if dataset == "zinc" and counts != {"train": 10000, "val": 1000}:
        raise RuntimeError(f"Unexpected official ZINC split sizes: {counts}")
    if dataset == "dd" and counts != {"train": 826, "val": 176}:
        raise RuntimeError(f"Unexpected D&D split sizes: {counts}")
    seen = set()
    for part, graphs in (("train", train), ("val", val)):
        for batch in batches(graphs, range(len(graphs))):
            support_in = torch.bincount(batch[2][1], minlength=len(batch[0])) > 0
            if not torch.equal(support_in, batch[5]):
                raise RuntimeError(f"Mismatched edge support: {dataset}/{part}")
        fingerprints = {graph_signature(g) for g in graphs}
        if seen & fingerprints:
            raise RuntimeError(f"Exact duplicate crossed train and validation: {dataset}")
        seen.update(fingerprints)
    if dataset == "dd":
        paths = [DD_PATH / "data" / "DD.zip", DD_PATH / "dd_v2" / "01_split.json"]
    else:
        paths = [ZINC_PATH / "subset" / "processed" / f"{part}.pt" for part in ("train", "val")]
    return {
        "dataset": dataset, "seeds": SEEDS, "modes": MODES, "epochs": EPOCHS,
        "steps": STEPS, "dims": DIMS, "learning_rate": LR, "final_learning_rate": LR / 100,
        "optimizer": "AdamW", "weight_decay": 0.0001, "max_nodes": MAX_NODES,
        "max_graphs": MAX_GRAPHS, "threads": THREADS, "torch": str(torch.__version__),
        "pyg": torch_geometric.__version__, "graphs": counts,
        "readout": "mass-weighted mean (uniform for GINE), log1p(N)/6, shared head layout",
        "checkpoint_metric": "mae" if dataset == "zinc" else "accuracy",
        "data_sha256": {p.name: sha256(p) for p in paths},
        "code_sha256": {p.name: sha256(p) for p in (
            Path(__file__), PROJECT / "lrgb_peptides" / "peptide_models.py",
            PROJECT / "lrgb_peptides" / "convergence_01" / "ablation_models.py",
            PROJECT / "lrgb_peptides" / "train_peptides.py",
            DD_PATH / "data_dd.py",
        )},
    }


def save_state(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def setup(dataset):
    train, val = (load_graphs(dataset, part) for part in ("train", "val"))
    protocol = settings(dataset, train, val)
    # Round trip to align tuple fields with the JSON lock representation.
    protocol = json.loads(json.dumps(protocol))
    return train, val, protocol


def validate_model_parameters(dataset, train, val, device):
    instances = {}
    predictions = {}
    batch = batch_to(pack(val[:3]), device)
    for mode in MODES:
        torch.manual_seed(0)
        model = model_for(mode, train[0]).to(device)
        instances[mode] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        with torch.no_grad():
            predictions[mode] = model(batch)
            if mode != "gine":
                _, mass, _ = model.transport(batch)
                uniform = batch[4][batch[3]].reciprocal()
                torch.testing.assert_close(sum_at(batch[3], mass, len(batch[4])),
                                           torch.ones_like(batch[4]))
                if mode == "receiver":
                    torch.testing.assert_close(mass, uniform)
        assert predictions[mode].shape == batch[-1].shape
    assert len(set(instances.values())) == 1, instances
    assert not torch.equal(predictions["sender"], predictions["receiver"])
    answer, _ = evaluate(model, [batch], dataset) if dataset == "zinc" else evaluate(
        model, list(batches(val, range(len(val)))), dataset)
    print(f"{dataset} parts=train:{len(train)} val:{len(val)} parameters={instances} "
          f"untrained_gine={answer}", flush=True)
    return instances


def train_model(dataset, mode, seed, output, device, epochs):
    train, val, protocol = setup(dataset)
    protocol.update(epochs=epochs, device=str(device))
    run = output / dataset / f"{mode}_{seed}"
    run.mkdir(parents=True, exist_ok=True)
    key = protocol["checkpoint_metric"]
    loss = "struct" if dataset == "zinc" else "func"
    torch.manual_seed(seed)
    model = model_for(mode, train[0]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=LR/100)
    best_path, state_path, lock_path = (run / name for name in ("best.pt", "latest.pt", "lock.json"))
    history, best_value, best_epoch, best_model = [], math.inf if dataset == "zinc" else -math.inf, 0, None
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state["protocol"] != protocol or state["mode"] != mode or state["seed"] != seed:
            raise RuntimeError(f"Resume settings changed: {run}")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        history, best_value, best_epoch, best_model = (
            state["history"], state["best_value"], state["best_epoch"], state["best_model"])
    val_batches = list(batches(val, range(len(val))))
    for epoch in range(len(history) + 1, epochs + 1):
        clock = perf_counter()
        lr = opt.param_groups[0]["lr"]
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(
            seed * epochs + epoch)).tolist()
        losses, examples = [], 0
        model.train()
        for batch in batches(train, order):
            batch_loss, _, _ = measure_step(loss, model, batch, opt)
            size = len(batch[-1])
            losses.append(batch_loss * size)
            examples += size
        assert examples == len(train)
        scores, _ = evaluate(model, val_batches, dataset)
        value = scores[key]
        improved = value < best_value if dataset == "zinc" else value > best_value
        if improved:
            best_value, best_epoch = value, epoch
            best_model = {name: value.detach().clone() for name, value in model.state_dict().items()}
        schedule.step()
        row = dict(epoch=epoch, lr=lr, batches=len(losses), loss=sum(losses)/examples,
                   validation=scores, seconds=perf_counter()-clock)
        history.append(row)
        save_state(state_path, dict(protocol=protocol, mode=mode, seed=seed, history=history,
                                    model=model.state_dict(), optimizer=opt.state_dict(),
                                    schedule=schedule.state_dict(), best_value=best_value,
                                    best_epoch=best_epoch, best_model=best_model))
        if epoch == 1 or epoch % 5 == 0:
            print(f"{dataset} {mode} seed={seed} epoch={epoch}/{epochs} "
                  f"val_{key}={value:.5f} best={best_value:.5f}@{best_epoch} "
                  f"updates={len(losses)} seconds={row['seconds']:.2f}", flush=True)
    save_state(best_path, best_model)
    atomic_save(lock_path, dict(protocol=protocol, mode=mode, seed=seed, history=history,
                                parameters=sum(p.numel() for p in model.parameters()),
                                best=dict(epoch=best_epoch, value=best_value),
                                checkpoint_sha256=sha256(best_path)))


def test_models(dataset, output, device, epochs):
    train, val, protocol = setup(dataset)
    protocol.update(epochs=epochs, device=str(device))
    base = output / dataset
    validate_model_parameters(dataset, train, val, device)
    runs = []
    for seed in SEEDS:
        budget = None
        for mode in MODES:
            path = base / f"{mode}_{seed}"
            lock = json.loads((path / "lock.json").read_text())
            if (lock["protocol"] != protocol or lock["mode"] != mode or lock["seed"] != seed
                    or lock["checkpoint_sha256"] != sha256(path / "best.pt")
                    or len(lock["history"]) != epochs):
                raise RuntimeError(f"Incomplete or changed training lock: {path}")
            key = protocol["checkpoint_metric"]
            chooser = min if dataset == "zinc" else max
            selected = chooser(lock["history"], key=lambda row: row["validation"][key])
            if (lock["best"]["epoch"] != selected["epoch"]
                    or lock["best"]["value"] != selected["validation"][key]):
                raise RuntimeError(f"Incorrect validation selection: {path}")
            updates = [(row["epoch"], row["lr"], row["batches"]) for row in lock["history"]]
            if budget is not None and budget != updates:
                raise RuntimeError(f"Paired budgets do not match: {path}")
            budget = updates
            runs.append((mode, seed, path, lock))
    assert len({lock["parameters"] for _, _, _, lock in runs}) == 1

    test = load_graphs(dataset, "test")
    assert len(test) == (1000 if dataset == "zinc" else 176)
    known = {graph_signature(g) for g in train + val}
    held_out = [g for g in test if graph_signature(g) not in known]
    test_batches = list(batches(test, range(len(test))))
    strict_batches = list(batches(held_out, range(len(held_out))))
    rows = []
    for mode, seed, path, lock in runs:
        model = model_for(mode, train[0]).to(device)
        model.load_state_dict(torch.load(path / "best.pt", map_location="cpu", weights_only=True))
        scores, pred = evaluate(model, test_batches, dataset)
        strict_scores = scores
        if len(held_out) < len(test):
            strict_scores, _ = evaluate(model, strict_batches, dataset)
        row = dict(mode=mode, seed=seed, parameters=lock["parameters"], best=lock["best"],
                   test=scores, exact_disjoint_test=strict_scores,
                   epoch_seconds=mean(h["seconds"] for h in lock["history"]),
                   updates=sum(h["batches"] for h in lock["history"]),
                   final_validation=lock["history"][-1]["validation"])
        if dataset == "dd":
            size = torch.tensor([len(g[0]) for g in test])
            correct = (pred > 0) == torch.tensor([bool(g[-1]) for g in test])
            bins = [(0, 64), (64, 128), (128, 256), (256, 512), (512, math.inf)]
            row["size_bins"] = []
            for lower, upper in bins:
                mask = (size >= lower) & (size < upper)
                row["size_bins"].append({"graphs": int(mask.sum()),
                                         "accuracy": float(correct[mask].double().mean())})
        rows.append(row)
        print(dataset, row, flush=True)
    key = protocol["checkpoint_metric"]
    totals = {}
    for mode in MODES:
        values = [r["test"][key] for r in rows if r["mode"] == mode]
        totals[mode] = {"mean": mean(values), "sd": stdev(values)}
    deltas = {}
    for alt in MODES[1:]:
        per_seed = []
        for seed in SEEDS:
            values = {r["mode"]: r["test"][key] for r in rows if r["seed"] == seed}
            sign = -1 if dataset == "zinc" else 1
            per_seed.append(sign * (values["sender"] - values[alt]))
        deltas[alt] = {"mean": mean(per_seed), "sd": stdev(per_seed),
                       "seeds": per_seed, "wins": sum(x > 0 for x in per_seed)}
    sizes = torch.tensor([len(g[0]) for g in test]).float()
    atomic_save(base / "test.json", dict(protocol=protocol, graphs=len(test),
                exact_disjoint_graphs=len(held_out), test_node_range=[int(sizes.min()), int(sizes.max())],
                test_median_nodes=float(sizes.quantile(0.5)), rows=rows, summary=totals,
                sender_advantage=deltas))
    print(dataset, totals, deltas, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("smoke", "train", "test"))
    p.add_argument("dataset", choices=("dd", "zinc"))
    p.add_argument("--mode", choices=MODES)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--device", type=execution_device, default="cpu", help="cpu, cuda, or cuda:N")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    args = p.parse_args()
    if args.epochs < 1:
        p.error("--epochs must be positive")
    if args.output.resolve() == (STAGE / "runs").resolve():
        p.error("use a new --output directory for server runs")
    device = args.device
    if device.type == "cuda":
        torch.use_deterministic_algorithms(True)
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    if args.action == "smoke":
        train, val, protocol = setup(args.dataset)
        validate_model_parameters(args.dataset, train, val, device)
        protocol.update(epochs=args.epochs, device=str(device))
        print(json.dumps(protocol, ensure_ascii=False, indent=2), flush=True)
    elif args.action == "train":
        if args.mode is None or args.seed is None:
            p.error("train requires --mode and --seed")
        train_model(args.dataset, args.mode, args.seed, args.output, device, args.epochs)
    else:
        test_models(args.dataset, args.output, device, args.epochs)


if __name__ == "__main__":
    main()
