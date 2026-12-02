"""Single-factor, matched Peptides-func transport ablations on validation only."""

import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch
from torch import nn

from peptide_data import Dataset, sha256
from peptide_models import WIDTH, PeptideModel, sum_at
from train_peptides import atomic_save, evaluate, measure_step, state_settings
from train_peptides_duration import save_state


VARIANTS = ("uniform_pool", "input_skip", "raw_pool", "graph_rate", "node_rate")
SKIP_FRAC = 0.1


class TransportAblation(PeptideModel):
    def __init__(self, variant, atom_width, bond_width, outputs=10, steps=8):
        super().__init__("fixed", atom_width, bond_width, outputs, steps)
        self.variant = variant
        if variant in ("graph_rate", "node_rate"):
            self.rate_net = nn.Linear(WIDTH, 1, bias=False)
            nn.init.zeros_(self.rate_net.weight)

    def node_rates(self, h, membership, counts):
        score = self.rate_net(self.norm(h)).squeeze(1)
        if self.variant == "graph_rate":
            score = (sum_at(membership, score, len(counts))/counts)[membership]
        return (score+self.rate_logit).sigmoid()

    def forward(self, batch):
        x, bonds, edges, membership, counts, can_send, _ = batch
        source, target = edges
        h0 = h = self.atom_encoder(x)
        encoded_bond = self.bond_encoder(bonds)
        uniform = mass = counts[membership].reciprocal()
        bias = self.bond_score(encoded_bond).squeeze(1)
        weights = self.outgoing_weights(h, edges, bias)
        bond_value = 0.25*encoded_bond
        scalar_rate = self.rate_logit.sigmoid()
        for _ in range(self.steps):
            rate = scalar_rate
            source_rate = scalar_rate
            if self.variant in ("graph_rate", "node_rate"):
                rate = self.node_rates(h, membership, counts)
                source_rate = rate[source]
            moved = source_rate*mass[source]*weights
            remaining = mass*(1-rate*can_send.to(h.dtype))
            mass = remaining.index_add(0, target, moved)
            content = moved.unsqueeze(1)*(h[source]+bond_value)
            fused = (remaining.unsqueeze(1)*h).index_add(0, target, content)
            h = fused/mass.unsqueeze(1).clamp_min(1e-10)
            h = h + 0.45*self.reaction(self.norm(h))
            if self.variant == "input_skip":
                h = (1-SKIP_FRAC)*h + SKIP_FRAC*h0
        features = h if self.variant == "raw_pool" else self.norm(h)
        pool_mass = uniform if self.variant == "uniform_pool" else mass
        pooled = sum_at(membership, features*pool_mass.unsqueeze(1), len(counts))
        return self.readout(torch.cat((pooled, counts.log1p().unsqueeze(1)/6), dim=1))


def check_controls(train):
    args = (train.node_width, train.bond_width)
    torch.manual_seed(0)
    original = PeptideModel("fixed", *args, 10, 8)
    torch.manual_seed(0)
    control = TransportAblation("control", *args)
    batch = train.batch(list(range(32)), "func")
    with torch.no_grad():
        torch.testing.assert_close(original(batch), control(batch), rtol=0, atol=0)
        outputs = []
        for variant in ("graph_rate", "node_rate"):
            torch.manual_seed(0)
            model = TransportAblation(variant, *args)
            assert sum(p.numel() for p in model.parameters()) == 7067
            outputs.append(model(batch))
        torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
    print("Control logits identical and gate parameters match", flush=True)


def run_variant(args, train, evaluation, variant, settings):
    dest = args.run/f"{variant}.json"
    checkpoint = args.run/f"{variant}.pt"
    if dest.exists():
        report = json.loads(dest.read_text())
        if (report["settings"] == settings and len(report["history"]) == args.epochs
                and report["checkpoint"] == sha256(checkpoint)):
            return
        raise RuntimeError(f"Incomplete or mismatched record at {dest}")
    torch.manual_seed(args.seed)
    model = TransportAblation(variant, train.node_width, train.bond_width)
    params = sum(p.numel() for p in model.parameters())
    assert params == (7067 if variant in ("graph_rate", "node_rate") else 7043)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0001)
    rng = torch.Generator().manual_seed(args.seed+87231)
    history = []
    if checkpoint.exists():
        state = torch.load(checkpoint, weights_only=True)
        if state["settings"] != settings:
            raise RuntimeError(f"Mismatched checkpoint at {checkpoint}")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        rng.set_state(state["rng"])
        history = state["history"]
    for epoch in range(len(history)+1, args.epochs+1):
        start = perf_counter()
        model.train()
        order = torch.randperm(len(train), generator=rng).tolist()
        losses = [measure_step("func", model, batch, opt)[0]
                  for batch in train.batches(order, "func", args.max_nodes)]
        metric, _, _ = evaluate(model, evaluation, "func")
        history.append({"epoch": epoch, "train_loss": mean(losses), "validation": metric,
                        "seconds": perf_counter()-start, "batches": len(losses)})
        save_state(checkpoint, {"model": model.state_dict(), "optimizer": opt.state_dict(),
                                "rng": rng.get_state(), "history": history, "settings": settings})
        print(f"{variant} e{epoch:02d}/{args.epochs} val={metric:.5f} time={history[-1]['seconds']:.1f}s",
              flush=True)
    atomic_save(dest, {"settings": settings, "variant": variant, "parameters": params,
                      "checkpoint": sha256(checkpoint), "history": history})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, nargs="+", default=list(VARIANTS))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.epochs, args.seed, args.threads = 20, 0, 2
    args.steps, args.max_nodes, args.lr, args.seeds = 8, 24000, 0.002, [args.seed]
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    cache = Path("data/packed_official")
    manifest = json.loads((cache/"manifest.json").read_text())
    train, val = (Dataset(cache, name, manifest) for name in ("train", "val"))
    check_controls(train)
    if args.smoke:
        return
    settings = state_settings(args, cache)
    settings["code"][Path(__file__).name] = sha256(Path(__file__))
    settings["code"]["train_peptides_duration.py"] = sha256(Path("train_peptides_duration.py"))
    settings["evaluated_splits"] = ["train", "val"]
    settings["input_skip"] = SKIP_FRAC
    args.run.mkdir(parents=True, exist_ok=True)
    evaluation = list(val.batches(range(len(val)), "func", args.max_nodes))
    for variant in args.variant:
        run_variant(args, train, evaluation, variant, settings)


if __name__ == "__main__":
    main()
