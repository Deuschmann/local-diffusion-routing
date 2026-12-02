"""Shared recurrent diffusion on continuously positioned activation carriers."""

import math

import torch
from torch import nn
from torch.nn import functional as F


MODES = ("local_distance", "local_attention", "local_flow", "global_attention", "no_transport")
ATTENTION_MODES = ("local_attention", "local_flow", "global_attention")


class SharedDiffusion(nn.Module):
    def __init__(self, mode, width=32, radius=0.80, steps=4):
        super().__init__()
        if mode not in MODES or min(radius, width, steps) <= 0:
            raise ValueError("Expected a known mode and positive width, radius, and steps")
        self.mode = mode
        self.radius = radius
        self.steps = steps
        self.embed = nn.Linear(64, width)
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        # Each extra hidden unit costs 2 * width. Use the same parameter
        # budget whether it is spent in the reaction, attention, or motion.
        if mode == "local_flow":
            hidden = 2 * width
        elif mode in ATTENTION_MODES:
            hidden = 2 * width + 1
        else:
            hidden = 3 * width + 2
        self.reaction = nn.Sequential(
            nn.Linear(width, hidden, bias=False), nn.GELU(),
            nn.Linear(hidden, width, bias=False),
        )
        self.parity = nn.Linear(width, 1)
        self.relation = nn.Linear(width, 1)
        if mode == "no_transport":
            self.reaction_logit = nn.Parameter(torch.zeros(()))
        else:
            self.rate_logit = nn.Parameter(torch.tensor(1.4))
        if mode in ATTENTION_MODES:
            self.query = nn.Linear(width, width + 2, bias=False)
            self.key = nn.Linear(width, width, bias=False)
        if mode == "local_flow":
            self.velocity = nn.Linear(width, 2, bias=False)
            nn.init.zeros_(self.velocity.weight)

    def update(self, state):
        scale = 0.45
        if self.mode == "no_transport":
            scale = 0.90 * self.reaction_logit.sigmoid()
        return state + scale * self.reaction(self.norm(state))

    def update_at(self, state, mass):
        return self.update(state)

    def transport(self, state, positions, *, geometry_only=False):
        relative = (positions[:, None, :, :] - positions[:, :, None, :]) / self.radius
        distance_squared = relative.square().sum(-1)
        if self.mode == "global_attention":
            support = torch.ones_like(distance_squared)
        else:
            # The kernel and its first derivative vanish at the radius.
            support = (1 - distance_squared).clamp_min(0).square()
        if self.mode in ATTENTION_MODES and not geometry_only:
            normalized = self.norm(state)
            query = self.query(normalized)
            keys = self.key(normalized)
            content = query[..., :-2] @ keys.transpose(1, 2) / math.sqrt(keys.size(-1))
            direction = (query[..., -2:].unsqueeze(2) * relative.tanh()).sum(-1)
            support = support * (2 * (content + direction).tanh()).exp()
        rate = self.rate_logit.sigmoid()
        spread = rate * support / support.sum(-1, keepdim=True)
        identity = torch.eye(state.size(1), dtype=state.dtype, device=state.device)
        return spread + (1 - rate) * identity

    def forward(self, x, positions, *, steps=None, disable_transport=False, freeze_positions=False,
                geometry_only=False, record=False):
        """The first coordinates hold observations, and the rest start unexcited."""
        batch, sources = x.shape[:2]
        count = positions.size(1)
        state = self.embed(8 * x)
        state = torch.cat((state, state.new_zeros(batch, count - sources, state.size(-1))), dim=1)
        mass = F.pad(state.new_full((batch, sources), 1 / sources), (0, count - sources))
        state = self.update_at(state, mass)
        parity = self.parity(state[:, :sources]).squeeze(-1)
        history = [(mass, positions)] if record else None
        for _ in range(self.steps if steps is None else steps):
            if self.mode != "no_transport" and not disable_transport:
                if self.mode == "local_flow" and not freeze_positions:
                    movement = 0.08 * self.radius * self.velocity(self.norm(state)).tanh()
                    positions = positions + movement * (mass / (mass + 0.05)).unsqueeze(-1)
                weights = self.transport(state, positions, geometry_only=geometry_only)
                incoming = (mass.unsqueeze(-1) * weights).transpose(1, 2)
                mass = incoming.sum(-1)
                state = (incoming @ state) / mass.unsqueeze(-1).clamp_min(1e-8)
            state = self.update_at(state, mass)
            if record:
                history.append((mass, positions))
        relation = self.relation((mass.unsqueeze(-1) * state).sum(1))
        outputs = torch.cat((parity, relation), dim=1)
        return (outputs, history) if record else outputs
