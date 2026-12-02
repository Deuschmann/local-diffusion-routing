"""Shared continuous diffusion and a parameter-matched PyG GINE."""

import math

import torch
from torch import nn
from torch_geometric.nn import GINEConv


MODES = ("dynamic", "fixed", "gine")
WIDTH = 24
REACTION_WIDTH = 48
QUERY_WIDTH = 8


def sum_at(index, x, rows):
    return x.new_zeros((rows, *x.shape[1:])).index_add_(0, index, x)


def ff(width, hidden):
    return nn.Sequential(nn.Linear(width, hidden, bias=False), nn.GELU(),
                         nn.Linear(hidden, width, bias=False))


class PeptideModel(nn.Module):
    def __init__(self, mode, atom_width, bond_width, outputs, steps):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown model {mode}")
        d = WIDTH
        self.mode, self.steps = mode, steps
        self.atom_encoder = nn.Linear(atom_width, d, bias=False)
        self.bond_encoder = nn.Linear(bond_width, d, bias=False)
        self.norm = nn.LayerNorm(d, elementwise_affine=False)
        self.readout = nn.Sequential(nn.Linear(d+1, 2*d), nn.GELU(),
                                     nn.Linear(2*d, d), nn.GELU(), nn.Linear(d, outputs))
        if mode == "gine":
            self.conv = GINEConv(ff(d, REACTION_WIDTH + QUERY_WIDTH), train_eps=True)
            # Match the bond scorer's parameter count with a channel-wise
            # residual scale in the GINE scaffold.
            self.residual_gain = nn.Parameter(torch.full((d,), 0.45))
        else:
            self.reaction = ff(d, REACTION_WIDTH)
            self.query = nn.Linear(d, QUERY_WIDTH, bias=False)
            self.key = nn.Linear(d, QUERY_WIDTH, bias=False)
            self.bond_score = nn.Linear(d, 1, bias=False)
            self.rate_logit = nn.Parameter(torch.tensor(1.4))

    def outgoing_weights(self, h, edges, bond_bias):
        source, target = edges
        normalized = self.norm(h)
        query, key = self.query(normalized), self.key(normalized)
        similarity = (query[source]*key[target]).sum(dim=1)/math.sqrt(QUERY_WIDTH)
        positive = (2*(similarity+bond_bias).tanh()).exp()
        return positive/sum_at(source, positive, len(h))[source]

    def forward(self, batch, *, freeze_scores=False, steps=None):
        x, bonds, edges, membership, counts, can_send, _ = batch
        n = x.size(0)
        rounds = self.steps if steps is None else steps
        h = self.atom_encoder(x)
        encoded_bond = self.bond_encoder(bonds)
        if self.mode == "gine":
            for _ in range(rounds):
                h = h + self.residual_gain*self.conv(self.norm(h), edges, encoded_bond)
            mass = counts[membership].reciprocal()
        else:
            source, target = edges
            mass = counts[membership].reciprocal()
            rate = self.rate_logit.sigmoid()
            retention = 1-rate*can_send.to(h.dtype)
            bond_bias = self.bond_score(encoded_bond).squeeze(1)
            bond_value = 0.25*encoded_bond
            cached = self.outgoing_weights(h, edges, bond_bias) if self.mode == "fixed" or freeze_scores else None
            for _ in range(rounds):
                weights = cached if cached is not None else self.outgoing_weights(h, edges, bond_bias)
                moved = rate*mass[source]*weights
                remaining = mass*retention
                mass = remaining.index_add(0, target, moved)
                content = moved.unsqueeze(1)*(h[source]+bond_value)
                fused = (remaining.unsqueeze(1)*h).index_add(0, target, content)
                h = fused/mass.unsqueeze(1).clamp_min(1e-10)
                h = h + 0.45*self.reaction(self.norm(h))
        pooled = sum_at(membership, self.norm(h)*mass.unsqueeze(1), len(counts))
        data = torch.cat((pooled, counts.log1p().unsqueeze(1)/6), dim=1)
        return self.readout(data)
