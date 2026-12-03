"""Independent interventions for the published follow-up plan."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GINEConv

from scale500.models import Model as OriginalModel, mlp, scatter


class Model(OriginalModel):
    def __init__(self, mode, node_dim, edge_dim, outputs, width, steps=8,
                 dropout=0.1, rw_steps=20, readout="mean", fusion="actual",
                 pooling="mass", reaction_dropout=0., shared_gine_hidden=540):
        if fusion not in ("actual", "uniform") or pooling not in ("mass", "uniform"):
            raise ValueError((fusion, pooling))
        if not 0 <= reaction_dropout < 1:
            raise ValueError(reaction_dropout)
        super().__init__("gine" if mode == "shared_gine" else mode,
                         node_dim, edge_dim, outputs, width, steps, dropout, rw_steps, readout)
        self.fusion, self.pooling = fusion, pooling
        self.reaction_dropout = reaction_dropout
        if mode == "shared_gine":
            # The convolution and epsilon are shared; all eight original BNs remain distinct.
            conv = GINEConv(mlp(width, shared_gine_hidden), train_eps=True)
            self.layers = nn.ModuleList([conv] * steps)
        elif mode not in ("sender", "sender_rwse"):
            raise ValueError(mode)

    def transport(self, h, e, edges, graph, counts, can_send, history=None):
        source, target = edges
        normalized = self.norm(h)
        q, k = self.query(normalized), self.key(normalized)
        score = (q[source]*k[target]).sum(-1) / math.sqrt(q.size(1))
        positive = (2*(score + self.bond_score(e).flatten()).tanh()).exp()
        weights = positive / scatter(source, positive, len(h))[source]
        uniform = counts[graph].reciprocal()
        mass = uniform
        rate = self.rate_logit.sigmoid()
        retain = 1-rate*can_send.to(h.dtype)
        for _ in range(self.steps):
            moved, remaining = rate*mass[source]*weights, mass*retain
            mass = remaining.index_add(0, target, moved)
            if self.fusion == "uniform":
                # True mass still evolves; feature normalization uses its own surrogate mass.
                moved_features, remaining_features = rate*uniform[source]*weights, uniform*retain
                denominator = remaining_features.index_add(0, target, moved_features)
            else:
                moved_features, remaining_features, denominator = moved, remaining, mass
            content = moved_features[:, None]*(h[source] + 0.25*e)
            h = (remaining_features[:, None]*h).index_add(0, target, content)/denominator[:, None].clamp_min(1e-10)
            reaction = self.reaction(self.norm(h))
            if self.reaction_dropout:
                reaction = F.dropout(reaction, self.reaction_dropout, self.training)
            h = h + 0.45*reaction
            if history is not None:
                history.append((h.detach().clone(), mass.detach().clone()))
        return h, mass

    def forward(self, batch, return_mass=False):
        if not self.is_diffusion:
            return super().forward(batch, return_mass=return_mass)
        x, e, edges, graph, counts, can_send, _, rwse = batch
        h, e = self.atom_encoder(x), self.bond_encoder(e)
        if self.use_rwse:
            h = h + self.rw_encoder(rwse)
        h, mass = self.transport(h, e, edges, graph, counts, can_send)
        readout_mass = mass if self.pooling == "mass" else counts[graph].reciprocal()
        pooled = scatter(graph, self.norm(h)*readout_mass[:, None], len(counts))
        if self.readout_kind == "size_scaled":
            pooled = pooled * counts[:, None]/150
        prediction = self.head(torch.cat([pooled, counts.log1p()[:, None]/6], dim=1))
        return (prediction, mass) if return_mass else prediction
