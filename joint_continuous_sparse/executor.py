"""Run Agent-1's shared diffusion with Agent-2's compact dispatch."""

import math
from collections import Counter

import torch

from diffusion import SharedDiffusion


ROUTES = {"once": "local_attention", "distance": "local_distance",
          "adaptive": "local_attention", "direct": "global_attention"}
BACKENDS = ("dense", "positions", "edges")


class JointDiffusion(SharedDiffusion):
    def __init__(self, route, width=32, radius=0.80, steps=8):
        super().__init__(ROUTES[route], width, radius, steps)
        self.route = route

    def step_update(self, state, mass, compact, trace):
        if not compact:
            if trace is not None:
                trace["reaction_rows"] += mass.numel()
            return self.update(state)
        flat = state.flatten(0, 1)
        active = mass.flatten().nonzero().flatten()
        updated = self.update(flat.index_select(0, active))
        if trace is not None:
            trace["reaction_rows"] += active.numel()
        return torch.zeros_like(flat).index_copy(0, active, updated).view_as(state)

    def local_graph(self, positions, trace):
        batch, size, _ = positions.shape
        relative = (positions[:, None, :, :] - positions[:, :, None, :]) / self.radius
        if self.mode == "global_attention":
            kernel = torch.ones_like(relative[..., 0])
        else:
            kernel = (1 - relative.square().sum(-1)).clamp_min(0).square()
        scene, source, target = kernel.nonzero(as_tuple=True)
        if trace is not None:
            trace["geometry_checks"] += batch * size * size
        return (scene * size + source, scene * size + target, kernel[scene, source, target],
                relative[scene, source, target].tanh())

    def edge_weights(self, state, graph, trace):
        source, target, support, relative = graph
        if self.mode != "local_distance":
            # A target with no activity holds state zero. Its bias-free
            # projected key is zero and may be computed as part of this gather.
            sources, qs = source.unique(return_inverse=True)
            targets, ks = target.unique(return_inverse=True)
            flat = state.flatten(0, 1)
            query = self.query(self.norm(flat.index_select(0, sources)))[qs]
            key = self.key(self.norm(flat.index_select(0, targets)))[ks]
            content = (query[:, :-2] * key).sum(1) / math.sqrt(key.size(1))
            direction = (query[:, -2:] * relative).sum(1)
            support = support * (2 * (content + direction).tanh()).exp()
            if trace is not None:
                trace["query_rows"] += sources.numel()
                trace["key_rows"] += targets.numel()
                trace["attention_scores"] += source.numel()
        totals = support.new_zeros(state.shape[0] * state.shape[1]).index_add_(0, source, support)
        return self.rate_logit.sigmoid() * support / totals[source]

    def move_edges(self, state, mass, graph, scores, trace):
        flat = state.flatten(0, 1)
        values = mass.flatten()
        source, target = graph[:2]
        carried = values[source] * scores
        stay = (1 - self.rate_logit.sigmoid()) * values
        received = stay.index_add(0, target, carried)
        mixed = (stay.unsqueeze(1) * flat).index_add_(0, target, carried.unsqueeze(1) * flat[source])
        if trace is not None:
            trace["message_edges"] += source.numel()
        updated = (mixed / received.unsqueeze(1).clamp_min(1e-8)).view_as(state)
        return updated, received.view_as(mass)

    def dense_weights(self, state, positions, trace):
        if trace is not None:
            n = positions.shape[0] * positions.shape[1] ** 2
            trace["geometry_checks"] += n
            if self.mode != "local_distance":
                trace["attention_scores"] += n
                trace["query_rows"] += state.shape[0] * state.shape[1]
                trace["key_rows"] += state.shape[0] * state.shape[1]
        return self.transport(state, positions)

    def forward(self, x, positions, *, steps=None, backend="dense", record=False):
        if backend not in BACKENDS:
            raise ValueError(f"Unknown backend {backend}")
        if self.route == "direct":
            positions = positions[:, :x.size(1)]
        rounds = self.steps if steps is None else steps
        batch, sources, _ = x.shape
        count = positions.size(1)
        state = self.embed(8 * x)
        state = torch.cat((state, state.new_zeros(batch, count - sources, state.size(-1))), 1)
        mass = state.new_zeros(batch, count)
        mass[:, :sources] = 1 / sources
        trace = Counter(encoder_rows=batch * sources) if record else None
        state = self.step_update(state, mass, backend != "dense", trace)
        parity = self.parity(state[:, :sources]).squeeze(-1)
        if rounds and backend == "edges":
            graph = self.local_graph(positions, trace)
            if self.route in ("once", "distance"):
                fixed = self.edge_weights(state, graph, trace)
        elif rounds and self.route in ("once", "distance"):
            fixed = self.dense_weights(state, positions, trace)
        for step in range(rounds):
            if self.route != "direct" or step == 0:
                if backend == "edges":
                    enabled = mass.flatten()[graph[0]] > 0
                    active_graph = tuple(value[enabled] for value in graph)
                    weight = fixed[enabled] if self.route in ("once", "distance") else self.edge_weights(
                        state, active_graph, trace)
                    state, mass = self.move_edges(state, mass, active_graph, weight, trace)
                else:
                    weights = fixed if self.route in ("once", "distance") else self.dense_weights(
                        state, positions, trace)
                    incoming = (mass.unsqueeze(-1) * weights).transpose(1, 2)
                    mass = incoming.sum(-1)
                    state = (incoming @ state) / mass.unsqueeze(-1).clamp_min(1e-8)
                    if trace is not None:
                        trace["message_edges"] += batch * count * count
                if trace is not None:
                    trace["transport_steps"] += 1
            state = self.step_update(state, mass, backend != "dense", trace)
        relation = self.relation((mass.unsqueeze(-1) * state).sum(1))
        out = torch.cat((parity, relation), dim=1)
        return (out, trace) if record else out

    def mac_estimate(self, trace):
        width = self.embed.out_features
        hidden = self.reaction[0].out_features
        return (trace["encoder_rows"] * 64 * width
                + trace["reaction_rows"] * 2 * width * hidden
                + trace["query_rows"] * width * (width + 2)
                + trace["key_rows"] * width * width
                + trace["attention_scores"] * (width + 2)
                + trace["message_edges"] * width)
