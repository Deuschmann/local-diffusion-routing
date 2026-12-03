"""Scaled transport and independent-layer external operator baselines.

GPS uses PyG's GPSConv with GINE local layers and RWSE, not an exact
reproduction of the published GraphGPS+LapPE configuration. GatedGCN follows
the residual gated convolution equations (Bresson & Laurent, 2017).
"""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GINEConv, GPSConv

MODES = ("sender", "receiver", "sender_rwse", "gine", "gatedgcn", "gps")


def scatter(index, value, n):
    return value.new_zeros((n, *value.shape[1:])).index_add(0, index, value)


def mlp(d, hidden):
    return nn.Sequential(nn.Linear(d, hidden, bias=False), nn.GELU(),
                         nn.Linear(hidden, d, bias=False))


class GatedLayer(nn.Module):
    def __init__(self, d, dropout, update_edges=True):
        super().__init__()
        self.A, self.B, self.C, self.D, self.E = [nn.Linear(d, d) for _ in range(5)]
        self.node_bn = nn.BatchNorm1d(d)
        self.edge_bn = nn.BatchNorm1d(d) if update_edges else None
        self.dropout = dropout

    def forward(self, h, edges, e):
        source, target = edges
        gate_logits = self.C(e) + self.D(h)[target] + self.E(h)[source]
        gate = gate_logits.sigmoid()
        aggregated = scatter(target, gate * self.B(h)[source], len(h))
        aggregated = aggregated / (scatter(target, gate, len(h)) + 1e-6)
        dh = F.gelu(self.node_bn(self.A(h) + aggregated))
        de = F.gelu(self.edge_bn(gate_logits)) if self.edge_bn is not None else None
        return (h + F.dropout(dh, self.dropout, self.training),
                e + F.dropout(de, self.dropout, self.training) if de is not None else e)


class Model(nn.Module):
    def __init__(self, mode, node_dim, edge_dim, outputs, width, steps=8,
                 dropout=0.1, rw_steps=20, readout="mean"):
        super().__init__()
        if mode not in MODES or readout not in ("mean", "size_scaled"):
            raise ValueError((mode, readout))
        self.mode, self.width, self.steps = mode, width, steps
        self.dropout, self.readout_kind = dropout, readout
        self.use_rwse = mode in ("sender_rwse", "gine", "gatedgcn", "gps")
        self.is_diffusion = mode in ("sender", "receiver", "sender_rwse")
        d = width
        self.atom_encoder = nn.Linear(node_dim, d, bias=False)
        self.bond_encoder = nn.Linear(edge_dim, d, bias=False)
        if self.use_rwse:
            self.rw_encoder = nn.Sequential(nn.BatchNorm1d(rw_steps),
                                            nn.Linear(rw_steps, d, bias=False))
        self.norm = nn.LayerNorm(d, elementwise_affine=False)
        self.head = nn.Sequential(nn.Linear(d + 1, 2*d), nn.GELU(),
                                  nn.Linear(2*d, d), nn.GELU(), nn.Linear(d, outputs))
        if self.is_diffusion:
            self.reaction = mlp(d, 2*d)
            self.query = nn.Linear(d, max(1, d//3), bias=False)
            self.key = nn.Linear(d, max(1, d//3), bias=False)
            self.bond_score = nn.Linear(d, 1, bias=False)
            self.rate_logit = nn.Parameter(torch.tensor(1.4))
        elif mode == "gatedgcn":
            self.layers = nn.ModuleList([GatedLayer(d, dropout, i < steps-1) for i in range(steps)])
        elif mode == "gps":
            self.layers = nn.ModuleList([
                GPSConv(d, GINEConv(mlp(d, 2*d), train_eps=True), heads=4,
                        dropout=dropout, act="gelu", norm="batch_norm",
                        attn_kwargs={"dropout": dropout}) for _ in range(steps)])
        else:
            self.layers = nn.ModuleList([GINEConv(mlp(d, 2*d), train_eps=True)
                                         for _ in range(steps)])
            self.layer_norms = nn.ModuleList([nn.BatchNorm1d(d) for _ in range(steps)])

    def transport(self, h, e, edges, graph, counts, can_send):
        source, target = edges
        normalized = self.norm(h)
        q, k = self.query(normalized), self.key(normalized)
        score = (q[source]*k[target]).sum(-1) / math.sqrt(q.size(1))
        positive = (2*(score + self.bond_score(e).flatten()).tanh()).exp()
        index = target if self.mode == "receiver" else source
        weights = positive / scatter(index, positive, len(h))[index]
        mass = counts[graph].reciprocal()
        rate = self.rate_logit.sigmoid()
        retain = 1-rate*can_send.to(h.dtype)
        for _ in range(self.steps):
            moved, remaining = rate*mass[source]*weights, mass*retain
            mass = remaining.index_add(0, target, moved)
            content = moved[:, None]*(h[source] + 0.25*e)
            h = (remaining[:, None]*h).index_add(0, target, content)/mass[:, None].clamp_min(1e-10)
            h = h + 0.45*self.reaction(self.norm(h))
        return h, mass

    def forward(self, batch, return_mass=False):
        x, e, edges, graph, counts, can_send, _, rwse = batch
        h, e = self.atom_encoder(x), self.bond_encoder(e)
        if self.use_rwse:
            h = h + self.rw_encoder(rwse)
        if self.is_diffusion:
            h, mass = self.transport(h, e, edges, graph, counts, can_send)
        else:
            mass = counts[graph].reciprocal()
            for i, layer in enumerate(self.layers):
                if self.mode == "gps":
                    h = layer(h, edges, graph, edge_attr=e)
                elif self.mode == "gatedgcn":
                    h, e = layer(h, edges, e)
                else:
                    delta = F.gelu(self.layer_norms[i](layer(h, edges, e)))
                    h = h + F.dropout(delta, self.dropout, self.training)
        pooled = scatter(graph, self.norm(h)*mass[:, None], len(counts))
        if self.readout_kind == "size_scaled":
            pooled = pooled * counts[:, None]/150
        prediction = self.head(torch.cat([pooled, counts.log1p()[:, None]/6], dim=1))
        return (prediction, mass) if return_mass else prediction


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def budget_config(mode, node_dim, edge_dim, outputs, budget=500_000, **kwargs):
    # Allocate useful width only: no disconnected parameters to pad the count.
    stride = 4 if mode == "gps" else 1
    low, high = 1, 512//stride
    def count(unit):
        with torch.device("meta"):
            return parameter_count(Model(mode, node_dim, edge_dim, outputs, unit*stride, **kwargs))
    while low < high:
        middle = (low+high+1)//2
        if count(middle) <= budget:
            low = middle
        else:
            high = middle-1
    config = dict(mode=mode, node_dim=node_dim, edge_dim=edge_dim, outputs=outputs,
                  width=low*stride, **kwargs)
    n = count(low)
    if not budget*0.95 <= n <= budget:
        raise ValueError(f"Budget mismatch: {mode} {n}/{budget}")
    return config, n
