"""Cross mass weighting and graph-size scaling with matched frozen-encoder readouts."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from statistics import mean

import torch
from torch import nn

from peptide_data import Dataset, sha256
from peptide_models import sum_at
from peptide_pool_probe import transport_state
from train_peptides import atomic_save, make_model, report_metric


READOUTS = ("uniform_mean", "mass_mean", "uniform_sum", "mass_sum")
HEAD_SEEDS = (0, 1, 2)
EPOCHS = 60
GRAPH_BATCH_SIZE = 512
SCALE_REFERENCE = 150
SOURCE_A = Path("convergence_01/seed0_80")
SOURCE_B = Path("neural_duration_01")


def read_json(path):
    return json.loads(path.read_text())


def load_network(agent, task, mode, dataset, dataset_sha, summary):
    if agent == "agent1_cosine":
        directory = SOURCE_A/f"{task}_{mode}"
        path = directory/"state.pt"
        expected = read_json(directory/"lock.json")["state_sha256"]
    else:
        path = SOURCE_B/f"{task}_{mode}_0.pt"
        expected = summary["duration"][f"{task}_{mode}"]["checkpoint_sha256"]
    if sha256(path) != expected:
        raise RuntimeError(f"Changed source checkpoint: {path}")
    state = torch.load(path, weights_only=True)
    settings = state["settings"]
    if settings["dataset"] != dataset_sha or settings["steps"] != 8 or len(state["history"]) != 80:
        raise RuntimeError(f"Unexpected source protocol: {path}")
    net = make_model(mode, dataset, task, settings["steps"]).eval()
    weights = state["best"]["model"] if agent == "agent1_cosine" else state["best_weights"]
    net.load_state_dict(weights)
    return net, {"sha256": expected, "epoch": state["best"]["epoch"],
                 "learned_scalar_rate": net.rate_logit.sigmoid().item()}


@torch.no_grad()
def embed(net, data, ids, task, *, inspect_mass=False):
    pieces = {name: [] for name in READOUTS}
    labels, diagnostics = [], {"degree1_uniform": [], "degree1_mass": [], "tv": []}
    for batch_no, batch in enumerate(data.batches(ids, task, 24000)):
        _, _, edges, graph, counts, _, y = batch
        features, mass = transport_state(net, batch, frozen=net.mode == "fixed")
        uniform = counts[graph].reciprocal()
        pooled_uniform = sum_at(graph, features*uniform[:, None], len(counts))
        pooled_mass = sum_at(graph, features*mass[:, None], len(counts))
        count_input = counts.log1p()[:, None]/6
        scale = counts[:, None]/SCALE_REFERENCE
        pooled = (pooled_uniform, pooled_mass, pooled_uniform*scale, pooled_mass*scale)
        for name, value in zip(READOUTS, pooled):
            pieces[name].append(torch.cat((value, count_input), dim=1))
        labels.append(y)
        if batch_no == 0:
            torch.testing.assert_close(net.readout(pieces["mass_mean"][-1]), net(batch), rtol=0, atol=0)
        if inspect_mass:
            degree = torch.bincount(edges[0], minlength=len(features))
            at_terminal = (degree == 1).to(mass.dtype)
            diagnostics["degree1_uniform"].append(sum_at(graph, uniform*at_terminal, len(counts)))
            diagnostics["degree1_mass"].append(sum_at(graph, mass*at_terminal, len(counts)))
            diagnostics["tv"].append(0.5*sum_at(graph, (mass-uniform).abs(), len(counts)))
    stats = {name: torch.cat(values).mean().item() for name, values in diagnostics.items() if values}
    return {name: torch.cat(value) for name, value in pieces.items()}, torch.cat(labels), stats


def fit_head(template, x, y, val_x, val_y, task, seed):
    torch.manual_seed(seed)
    head = deepcopy(template)
    for module in head.modules():
        if isinstance(module, nn.Linear):
            module.reset_parameters()
    loss_fn = nn.BCEWithLogitsLoss() if task == "func" else nn.L1Loss()
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.0001)
    order_rng = torch.Generator().manual_seed(seed+87231)
    scores = {}
    for epoch in range(1, EPOCHS+1):
        order = torch.randperm(len(y), generator=order_rng)
        for batch in order.split(GRAPH_BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            loss_fn(head(x[batch]), y[batch]).backward()
            optimizer.step()
        if epoch in (20, 40, EPOCHS):
            with torch.inference_mode():
                scores[str(epoch)] = report_metric(task, val_y, head(val_x))
    return scores


def paired_effects(task, runs):
    sign = 1 if task == "func" else -1
    um, mm, us, ms = READOUTS
    per_seed = []
    for seed in HEAD_SEEDS:
        q = {name: sign*runs[name][str(seed)][str(EPOCHS)] for name in READOUTS}
        scale_uniform = q[us]-q[um]
        scale_mass = q[ms]-q[mm]
        per_seed.append({"mass_at_mean": q[mm]-q[um],
                         "scale_at_uniform": scale_uniform,
                         "scale_at_mass": scale_mass,
                         "mass_at_sum": q[ms]-q[us],
                         "interaction": scale_mass-scale_uniform})
    return {name: mean(row[name] for row in per_seed) for name in per_seed[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    cache = Path("data/packed_official")
    path = cache/"manifest.json"
    manifest = read_json(path)
    train, val = (Dataset(cache, split, manifest) for split in ("train", "val"))
    seen = set(manifest["splits"]["train"]["fingerprints"])
    ids = [i for i, fp in enumerate(manifest["splits"]["val"]["fingerprints"]) if fp not in seen]
    if len(train) != 10873 or len(ids) != 2278:
        raise RuntimeError("Unexpected split size")
    dataset_sha = sha256(path)
    summary = read_json(SOURCE_B/"followup_summary.json")
    results = {"settings": {"dataset": dataset_sha, "splits": ["train", "val"],
                             "train_count": len(train), "deduplicated_val_count": len(ids),
                             "encoder_seed": 0, "head_seeds": HEAD_SEEDS, "head_epochs": EPOCHS,
                             "graph_batch_size": GRAPH_BATCH_SIZE, "lr": 0.002,
                             "weight_decay": 0.0001, "size_reference": SCALE_REFERENCE,
                             "probe_sha256": sha256(Path(__file__))},
               "runs": []}
    for task in ("func", "struct"):
        for mode in ("fixed", "dynamic"):
            for agent in ("agent1_cosine", "agent2_constant"):
                net, identity = load_network(agent, task, mode, train, dataset_sha, summary)
                x, y, _ = embed(net, train, range(len(train)), task)
                vx, vy, distribution = embed(net, val, ids, task, inspect_mass=True)
                runs = {name: {str(seed): fit_head(net.readout, x[name], y, vx[name], vy, task, seed)
                               for seed in HEAD_SEEDS} for name in READOUTS}
                means = {name: mean(run[str(EPOCHS)] for run in values.values()) for name, values in runs.items()}
                row = {"task": task, "mode": mode, "encoder": agent, "checkpoint": identity,
                       "num_head_params": sum(t.numel() for t in net.readout.parameters()),
                       "mean_score_at_60": means, "scores": runs, "mass_distribution": distribution,
                       "paired_effects_positive_is_better": paired_effects(task, runs)}
                results["runs"].append(row)
                atomic_save(args.output, results)
                print(task, mode, agent, {k: round(v, 5) for k, v in means.items()}, flush=True)


if __name__ == "__main__":
    main()
