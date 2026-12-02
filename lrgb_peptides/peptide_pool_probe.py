"""Cross the transported features and readout masses on validation graphs."""

import argparse
import json
from pathlib import Path

import torch

from peptide_data import Dataset, sha256
from peptide_models import sum_at
from train_peptides import atomic_save, make_model, report_metric


def transport_state(model, batch, *, frozen):
    x, bonds, edges, membership, counts, can_send, _ = batch
    source, target = edges
    h = model.atom_encoder(x)
    encoded_bond = model.bond_encoder(bonds)
    mass = counts[membership].reciprocal()
    rate = model.rate_logit.sigmoid()
    retention = 1-rate*can_send.to(h.dtype)
    bond_bias = model.bond_score(encoded_bond).squeeze(1)
    bond_value = 0.25*encoded_bond
    cached = model.outgoing_weights(h, edges, bond_bias) if frozen else None
    for _ in range(model.steps):
        weights = cached if frozen else model.outgoing_weights(h, edges, bond_bias)
        moved = rate*mass[source]*weights
        remaining = mass*retention
        mass = remaining.index_add(0, target, moved)
        content = moved.unsqueeze(1)*(h[source]+bond_value)
        fused = (remaining.unsqueeze(1)*h).index_add(0, target, content)
        h = fused/mass.unsqueeze(1).clamp_min(1e-10)
        h = h + 0.45*model.reaction(model.norm(h))
    return model.norm(h), mass


def readout(model, batch, features, mass):
    _, _, _, membership, counts, _, _ = batch
    pooled = sum_at(membership, features*mass.unsqueeze(1), len(counts))
    return model.readout(torch.cat((pooled, counts.log1p().unsqueeze(1)/6), dim=1))


@torch.inference_mode()
def probe(args, val, row, checkpoint):
    task, mode = row["task"], row["mode"]
    net = make_model(mode, val, task, args.steps).eval()
    net.load_state_dict(torch.load(checkpoint, weights_only=True))
    predictions, ys, shifts = {}, [], []
    mass_error = 0.
    for i, batch in enumerate(val.batches(range(len(val)), task, args.node_limit)):
        _, _, _, membership, counts, _, targets = batch
        uniform = counts[membership].reciprocal()
        features, mass = transport_state(net, batch, frozen=mode == "fixed")
        actual = readout(net, batch, features, mass)
        if i == 0:
            torch.testing.assert_close(actual, net(batch), rtol=0, atol=0)
        values = {"original": actual, "uniform": readout(net, batch, features, uniform)}
        if mode == "dynamic":
            frozen_features, frozen_mass = transport_state(net, batch, frozen=True)
            both_frozen = readout(net, batch, frozen_features, frozen_mass)
            if i == 0:
                torch.testing.assert_close(both_frozen, net(batch, freeze_scores=True), rtol=0, atol=0)
            values.update(
                frozen_both=both_frozen,
                frozen_features=readout(net, batch, frozen_features, mass),
                frozen_pool_mass=readout(net, batch, features, frozen_mass),
                frozen_features_uniform_pool=readout(net, batch, frozen_features, uniform),
            )
            shifts.append(0.5*sum_at(membership, (mass-frozen_mass).abs(), len(counts)))
        for key, result in values.items():
            predictions.setdefault(key, []).append(result)
        mass_error = max(mass_error, float((sum_at(membership, mass, len(counts))-1).abs().max()))
        ys.append(targets)
    y = torch.cat(ys)
    scores = {key: report_metric(task, y, torch.cat(values)) for key, values in predictions.items()}
    assert abs(scores["original"]-row["validation"]) < 1e-7
    result = {k: row[k] for k in ("task", "mode", "seed", "best_epoch", "parameters")}
    result.update(scores=scores, rate=float(net.rate_logit.sigmoid()), max_mass_error=mass_error)
    if shifts:
        result["mean_pool_total_variation"] = float(torch.cat(shifts).mean())
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("neural_01"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    cache = Path("data/packed_official")
    manifest_path = cache/"manifest.json"
    training = json.loads((args.run/"training.json").read_text())
    settings = training["settings"]
    if settings["dataset"] != sha256(manifest_path):
        raise RuntimeError("The dataset differs from the experiment ledger")
    if any(sha256(Path(name)) != digest for name, digest in settings["code"].items()):
        raise RuntimeError("The original model or data code differs from the experiment ledger")
    args.node_limit, args.steps = settings["node_batch_limit"], settings["steps"]
    val = Dataset(cache, "val", json.loads(manifest_path.read_text()))
    runs = []
    outdegree = torch.zeros(4, dtype=torch.long)
    for batch in val.batches(range(len(val)), "func", args.node_limit):
        edge, nodes = batch[2], batch[0].size(0)
        d = torch.bincount(edge[0], minlength=nodes).clamp_max(3)
        outdegree += torch.bincount(d, minlength=4)
    for row in training["runs"]:
        if row["mode"] == "gine":
            continue
        checkpoint = args.run/row["checkpoint"]
        if sha256(checkpoint) != row["sha256"]:
            raise RuntimeError("Checkpoint differs from the experiment ledger")
        result = probe(args, val, row, checkpoint)
        runs.append(result)
        print(row["seed"], row["task"], row["mode"], result["scores"], flush=True)
    atomic_save(args.output, {"split": "val", "graphs": len(val), "validation_node_outdegree_0_1_2_3plus": outdegree.tolist(),
                              "source_training": sha256(args.run/"training.json"),
                              "probe_code": sha256(Path(__file__)), "runs": runs})


if __name__ == "__main__":
    main()
