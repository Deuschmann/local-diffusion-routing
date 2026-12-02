"""Controlled changes to the Peptides diffusion model."""

import torch
from torch import nn

from peptide_models import WIDTH, PeptideModel, sum_at


VARIANTS = ('reference', 'uniform', 'h0_skip', 'uniform_sum', 'raw_pool', 'graph_gate', 'node_gate')


class AblationModel(PeptideModel):
    def __init__(self, mode, atom_width, bond_width, outputs, steps, variant):
        if mode not in ('dynamic', 'fixed') or variant not in VARIANTS:
            raise ValueError(f'Unsupported diffusion ablation: {mode}/{variant}')
        super().__init__(mode, atom_width, bond_width, outputs, steps)
        self.variant = variant
        if variant in ('graph_gate', 'node_gate'):
            self.rate_net = nn.Linear(WIDTH, 1, bias=False)
            nn.init.zeros_(self.rate_net.weight)

    def transport(self, batch, *, freeze_scores=False, steps=None):
        x, bonds, edges, graph, counts, can_send, _ = batch
        source, target = edges
        rounds = self.steps if steps is None else steps
        initial = h = self.atom_encoder(x)
        encoded_bond = self.bond_encoder(bonds)
        bond_bias = self.bond_score(encoded_bond).squeeze(1)
        bond_value = 0.25 * encoded_bond
        weights_once = None
        if self.mode == 'fixed' or freeze_scores:
            weights_once = self.outgoing_weights(h, edges, bond_bias)
        mass = counts[graph].reciprocal()
        rate = self.rate_logit.sigmoid()
        for _ in range(rounds):
            if self.variant == 'node_gate':
                rate = (self.rate_logit + self.rate_net(self.norm(h)).squeeze(1)).sigmoid()
            elif self.variant == 'graph_gate':
                summary = sum_at(graph, self.norm(h), len(counts)) / counts.unsqueeze(1)
                rate = (self.rate_logit + self.rate_net(summary).squeeze(1)).sigmoid()[graph]
            weights = weights_once if weights_once is not None else self.outgoing_weights(h, edges, bond_bias)
            send_rate = rate if rate.ndim == 0 else rate[source]
            moved = send_rate * mass[source] * weights
            remaining = mass * (1 - rate * can_send.to(h.dtype))
            mass = remaining.index_add(0, target, moved)
            content = moved.unsqueeze(1) * (h[source] + bond_value)
            fused = (remaining.unsqueeze(1) * h).index_add(0, target, content)
            h = fused / mass.unsqueeze(1).clamp_min(1e-10)
            h = h + 0.45 * self.reaction(self.norm(h))
        return h, mass, initial

    def predict(self, batch, h, mass, initial):
        graph, counts = batch[3:5]
        uniform = counts[graph].reciprocal()
        if self.variant == 'uniform':
            mass = uniform
        elif self.variant == 'uniform_sum':
            # Scale by a fixed constant to keep initial activations comparable.
            mass = torch.full_like(mass, 1 / 150)
        features = h if self.variant == 'raw_pool' else self.norm(h)
        pooled = sum_at(graph, features * mass.unsqueeze(1), len(counts))
        if self.variant == 'h0_skip':
            pooled = pooled + sum_at(graph, self.norm(initial) * uniform.unsqueeze(1), len(counts))
        readout_input = torch.cat((pooled, counts.log1p().unsqueeze(1) / 6), dim=1)
        return self.readout(readout_input)

    def forward(self, batch, *, freeze_scores=False, steps=None):
        h, mass, initial = self.transport(batch, freeze_scores=freeze_scores, steps=steps)
        return self.predict(batch, h, mass, initial)
