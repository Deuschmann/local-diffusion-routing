"""A field of activations with a shared, soft local update."""

import torch
from torch import nn
from torch.nn import functional as F


class SharedDiffusion(nn.Module):
    """Diffuse token states using a single transition at all sites and steps."""

    def __init__(self, input_dim, width=32, side=5, steps=4):
        super().__init__()
        if min(input_dim, width, steps) < 1 or side < 2:
            raise ValueError("Use positive dimensions and steps, and at least two sites per axis")
        self.steps = steps
        self.input_dim = input_dim
        self.tokenizer = nn.Linear(input_dim + 2, width)
        self.entry_offset = nn.Linear(width, 2)
        nn.init.zeros_(self.entry_offset.weight)
        nn.init.zeros_(self.entry_offset.bias)
        self.update = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width + 2, width, bias=False)
        self.diffusion_logit = nn.Parameter(torch.zeros(()))
        self.heads = nn.ModuleDict()

        axis = torch.arange(side)
        sites = torch.cartesian_prod(axis, axis)
        offsets = torch.cartesian_prod(torch.arange(-1, 2), torch.arange(-1, 2))
        target = sites[:, None, :] + offsets
        valid = ((target >= 0) & (target < side)).all(-1)
        target = target.clamp(0, side - 1)
        neighbors = target[..., 0] * side + target[..., 1]
        directions = torch.arange(len(offsets))
        # The inverse edge has the opposite direction in the 3x3 stencil.
        incoming = neighbors * len(offsets) + directions.flip(0)
        self.sites_per_axis = side
        self.register_buffer("coordinates", 2 * sites.float() / (side - 1) - 1, persistent=False)
        self.register_buffer("neighbors", neighbors, persistent=False)
        self.register_buffer("valid", valid, persistent=False)
        self.register_buffer("incoming", incoming, persistent=False)
        self.register_buffer("distance", offsets.square().sum(-1).float(), persistent=False)
        self.register_buffer("identity_edge", (directions == len(offsets) // 2).float(), persistent=False)

    def add_head(self, name, outputs=1):
        if name in self.heads:
            raise ValueError(f"Head {name} already exists")
        self.heads[name] = nn.Linear(self.tokenizer.out_features, outputs,
                                     device=self.tokenizer.weight.device,
                                     dtype=self.tokenizer.weight.dtype)

    def inject(self, inputs, positions):
        batch, tokens, _ = inputs.shape
        if positions is None:
            x = torch.linspace(-0.70, 0.70, tokens, device=inputs.device, dtype=inputs.dtype)
            if tokens == 1:
                x = x.new_zeros(1)
            positions = torch.stack((x, x.new_zeros(tokens)), dim=-1)
        if positions.shape not in ((tokens, 2), (batch, tokens, 2)):
            raise ValueError("Positions must have shape (tokens, 2) or (batch, tokens, 2)")
        positions = positions.to(inputs).expand(batch, -1, -1)
        values = self.tokenizer(torch.cat((inputs, positions), dim=-1))
        centers = positions + 0.35 * self.entry_offset(values).tanh()
        distances = (centers[:, :, None, :] - self.coordinates).square().sum(-1)
        assignment = (-3 * distances).softmax(dim=-1) / tokens
        mass = assignment.sum(1)
        state = torch.bmm(assignment.transpose(1, 2), values) / mass.unsqueeze(-1).clamp_min(1e-8)
        return mass, state

    def transition(self, mass, state, *, adaptive=True):
        scores = (-0.5 * self.distance).expand(len(mass), len(self.coordinates), -1)
        if adaptive:
            positions = self.coordinates.expand(len(state), -1, -1)
            query = F.normalize(self.query(state), dim=-1)
            key = F.normalize(self.key(torch.cat((state, positions), dim=-1)), dim=-1)
            scores = scores + 4 * (query.unsqueeze(2) * key[:, self.neighbors]).sum(-1)
        probabilities = scores.masked_fill(~self.valid, -torch.inf).softmax(dim=-1)
        rate = self.diffusion_logit.sigmoid()
        probabilities = rate * probabilities + (1 - rate) * self.identity_edge
        incoming_mass = (mass.unsqueeze(-1) * probabilities).flatten(1)[:, self.incoming]
        incoming_mass = incoming_mass.masked_fill(~self.valid, 0)
        next_mass = incoming_mass.sum(-1)
        content = (incoming_mass.unsqueeze(-1) * state[:, self.neighbors]).sum(2)
        next_state = content / next_mass.unsqueeze(-1).clamp_min(1e-8)
        return next_mass, next_state, probabilities

    def forward(self, inputs, positions=None, *, tasks=None, routing="adaptive", trace=False):
        if inputs.ndim != 3 or not inputs.shape[1] or inputs.shape[-1] != self.input_dim:
            raise ValueError("Inputs must have shape (batch, tokens, input_dim)")
        if routing not in ("adaptive", "fixed", "off"):
            raise ValueError("Routing must be adaptive, fixed or off")
        mass, state = self.inject(inputs, positions)
        history = [mass] if trace else []
        for _ in range(self.steps):
            state = state + 0.25 * self.update(state)
            if routing != "off":
                mass, state, _ = self.transition(mass, state, adaptive=routing == "adaptive")
            if trace:
                history.append(mass)
        features = (mass.unsqueeze(-1) * state).sum(1)
        tasks = self.heads.keys() if tasks is None else tasks
        outputs = {name: self.heads[name](features) for name in tasks}
        if trace:
            return outputs, torch.stack(history, dim=1)
        return outputs
