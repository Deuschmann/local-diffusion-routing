"""A no-message control for graph size, degree, and residue composition."""

import argparse
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F

from data_dd import load_data, observe
from run_dd import OBSERVATIONS, calibrate_threshold, metrics, save


def features(graphs, condition, include_residues):
    rows = []
    for graph in graphs:
        deg = graph.degree
        topology = deg.new_tensor([graph.nodes]).log1p()
        topology = torch.cat((topology, deg.mean().log1p()[None], deg.std().log1p()[None],
                              deg.max().log1p()[None], (deg == 0).float().mean()[None]))
        if include_residues:
            residues = graph.x[observe(graph, condition), :-1].mean(0)
            topology = torch.cat((topology, residues))
        rows.append(topology)
    return torch.stack(rows).double(), torch.tensor([g.y for g in graphs])


def fit(x, y, penalty):
    weights = torch.zeros(x.size(1), dtype=x.dtype, requires_grad=True)
    bias = torch.zeros((), dtype=x.dtype, requires_grad=True)
    solver = torch.optim.LBFGS((weights, bias), max_iter=100, line_search_fn="strong_wolfe")
    rate = torch.bincount(y, minlength=2).double()
    costs = rate.sum()/(2*rate[y])

    def objective():
        solver.zero_grad(set_to_none=True)
        bce = F.binary_cross_entropy_with_logits(x@weights+bias, y.double(), weight=costs)
        loss = bce + penalty*weights.square().sum()
        loss.backward()
        return loss

    solver.step(objective)
    return weights.detach(), bias.detach()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = load_data(args.archive, args.run)
    locked = []
    for name in ("topology_only", "residue_histogram_and_topology"):
        include_residues = name != "topology_only"
        train = [features(data["train"], condition, include_residues) for condition in OBSERVATIONS]
        val = {c: features(data["val"], c, include_residues) for c in OBSERVATIONS}
        x, y = torch.cat([a for a, _ in train]), torch.cat([b for _, b in train])
        location = x.mean(0)
        scale = x.std(0).clamp_min(1e-6)
        candidates = []
        for l2 in (0.001, 0.01, 0.1, 1.0):
            weights, bias = fit((x-location)/scale, y, l2)
            val_stats = {}
            for cond, (a, b) in val.items():
                scores = ((a-location)/scale)@weights+bias
                threshold = calibrate_threshold(scores, b)
                val_stats[cond] = {**metrics(scores, b, threshold), "threshold": threshold}
            candidates.append({"lambda": l2, "weights": weights.tolist(), "bias": float(bias),
                               "validation": val_stats})
        selected = max(candidates, key=lambda r: mean(v["auc"] for v in r["validation"].values()))
        locked.append({"method": name, "params": len(selected["weights"])+1,
                       "centers": location.tolist(), "scales": scale.tolist(), **selected})
    save(args.run/"05_controls_calibration.json", {"methods": locked})
    for row in locked:
        for cond in OBSERVATIONS:
            x, y = features(data["test"], cond, row["method"] != "topology_only")
            scores = ((x-x.new_tensor(row["centers"]))/x.new_tensor(row["scales"])) @ x.new_tensor(row["weights"]) + row["bias"]
            threshold = row["validation"][cond]["threshold"]
            row.setdefault("test", {})[cond] = metrics(scores, y, threshold)
        print(row["method"], row["test"], flush=True)
    save(args.run/"05_controls_test.json", {"methods": locked})


if __name__ == "__main__":
    main()
