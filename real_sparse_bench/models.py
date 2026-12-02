"""Real-graph adapter for the shared diffusion and external PyG baselines."""

import math
from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv, GatedGraphConv, GINConv


WIDTH = 24
STEPS = 4
MODES = ("diffusion", "fixed", "gatv2", "ggnn", "gin")


def residual_mlp(d, hidden):
    return nn.Sequential(nn.Linear(d, hidden, bias=False), nn.GELU(),
                         nn.Linear(hidden, d, bias=False))


def reduce_sum(index, values, rows):
    return values.new_zeros((rows, *values.shape[1:])).index_add_(0, index, values)


class GraphModel(nn.Module):
    def __init__(self, mode, input_width):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode}")
        self.mode = mode
        self.width = d = WIDTH
        self.steps = STEPS
        self.encoder = nn.Linear(input_width+1, d)
        self.norm = nn.LayerNorm(d, elementwise_affine=False)
        self.head = nn.Sequential(nn.Linear(d+2, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, 2))
        if mode in ("diffusion", "fixed"):
            self.reaction = residual_mlp(d, 99)
            self.query = nn.Linear(d, d, bias=False)
            self.key = nn.Linear(d, d, bias=False)
            self.rate_logit = nn.Parameter(torch.tensor(1.4))
        elif mode == "gatv2":
            self.conv = GATv2Conv(d, d//2, heads=2, add_self_loops=False)
            self.reaction = residual_mlp(d, 97)
        elif mode == "ggnn":
            self.conv = GatedGraphConv(d, self.steps, aggr="add")
        else:
            self.conv = GINConv(residual_mlp(d, 123), train_eps=True)

    @property
    def uses_mass(self):
        return self.mode in ("diffusion", "fixed")

    def edge_weights(self, h, source, target, active, work):
        n = len(h)
        if active is None:
            state = self.norm(h)
            query, key = self.query(state), self.key(state)
            projected = n
        else:
            # All unobserved/inactive states are exactly zero under this model.
            state = self.norm(h[active])
            query = torch.zeros_like(h).index_copy(0, active, self.query(state))
            key = torch.zeros_like(h).index_copy(0, active, self.key(state))
            projected = active.numel()
        score = (query[source]*key[target]).sum(1)/math.sqrt(self.width)
        support = (2*score.tanh()).exp()
        denom = reduce_sum(source, support, n)
        if work is not None:
            work["attention_edges"] += source.numel()
            work["projected_nodes"] += projected
        return self.rate_logit.sigmoid()*support/denom[source]

    def update(self, h, mass, compact, work):
        if compact:
            active = mass.nonzero().flatten()
            updated = h[active] + 0.45*self.reaction(self.norm(h[active]))
            out = torch.zeros_like(h).index_copy(0, active, updated)
            n = active.numel()
        else:
            out = h+0.45*self.reaction(self.norm(h))
            n = len(h)
        if work is not None:
            work["updated_nodes"] += n
            work["positive_node_rows"] += int(mass.count_nonzero().item())
        return out

    def diffuse(self, h, edges, mass, compact, work):
        source, target = edges
        if self.mode == "fixed":
            # Frozen outgoing weights are defined for every potential sender.
            cached = self.edge_weights(h, source, target, None, work)
        for _ in range(self.steps):
            s, t = source, target
            if compact:
                active = mass.nonzero().flatten()
                keep = mass[s] > 0
                s, t = s[keep], t[keep]
            else:
                active = None
            if self.mode == "fixed":
                weights = cached[keep] if compact else cached
            else:
                weights = self.edge_weights(h, s, t, active, work)
            carried = mass[s]*weights
            stay = (1-self.rate_logit.sigmoid())*mass
            incoming = stay.index_add(0, t, carried)
            mixed = (stay.unsqueeze(1)*h).index_add(0, t, carried.unsqueeze(1)*h[s])
            h = mixed/incoming.unsqueeze(1).clamp_min(1e-8)
            if work is not None:
                work["message_edges"] += s.numel()
            mass = incoming
            h = self.update(h, mass, compact, work)
        return h, mass

    def forward(self, batch, compact=False, trace=False):
        x, mask, index = batch["x"], batch["mask"], batch["index"]
        graph_count = len(batch["sizes"])
        n = len(x)
        visible = mask.to(x.dtype).unsqueeze(1)
        h = self.encoder(torch.cat((x*visible, visible), 1))*visible
        edges = batch["edges"]
        work = Counter(encoder_nodes=n, nodes=n, original_directed_edges=edges.size(1),
                       initial_observed=int(mask.count_nonzero().item())) if trace else None
        if self.uses_mass or self.mode == "gatv2":
            nodes = torch.arange(n, device=x.device)
            edges = torch.cat((edges, nodes.expand(2, -1)), 1)
        if self.uses_mass:
            mass = visible.squeeze(1)
            mass = mass/reduce_sum(index, mass, graph_count)[index]
            h = self.update(h, mass, compact, work)
            h, mass = self.diffuse(h, edges, mass, compact, work)
        else:
            mass = 1.0/reduce_sum(index, torch.ones_like(visible.squeeze(1)), graph_count)[index]
            if self.mode == "ggnn":
                h = self.conv(h, edges)
            else:
                for _ in range(self.steps):
                    h = h + 0.45*self.conv(self.norm(h), edges)
                    if self.mode == "gatv2":
                        h = h + 0.45*self.reaction(self.norm(h))
            if work is not None:
                work["updated_nodes"] = n*self.steps
                work["message_edges"] = edges.size(1)*self.steps
                if self.mode == "gatv2":
                    work["projected_nodes"] = n*self.steps
                    work["attention_edges"] = edges.size(1)*self.steps
        pooled = reduce_sum(index, self.norm(h)*mass.unsqueeze(1), graph_count)
        degree = torch.bincount(batch["edges"][0], minlength=n).to(h.dtype)
        sizes = h.new_tensor(batch["sizes"])
        mean_degree = reduce_sum(index, degree, graph_count)/sizes
        topology = torch.stack((sizes.log1p()/8, mean_degree.log1p()/4), dim=1)
        logits = self.head(torch.cat((pooled, topology), 1))
        return (logits, dict(work)) if trace else logits

    def macs(self, work):
        d = self.width
        n = work["updated_nodes"]
        m = work["message_edges"]
        encoder = work["encoder_nodes"] * self.encoder.in_features*d
        if self.uses_mass or self.mode == "gatv2":
            reaction = n*2*d*self.reaction[0].out_features
            attention = 2*work.get("projected_nodes", 0)*d*d + work.get("attention_edges", 0)*d
        elif self.mode == "ggnn":
            reaction, attention = n*7*d*d, 0
        else:
            reaction, attention = n*2*d*self.conv.nn[0].out_features, 0
        return encoder + reaction + attention + m*d
