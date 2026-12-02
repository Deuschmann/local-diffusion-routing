import torch
from torch import nn
from torch.nn import functional as F


class Backbone(nn.Module):
    def __init__(self, side=8, hidden=512):
        super().__init__()
        self.side = side
        self.stem = nn.Sequential(nn.Linear(64, 32), nn.GELU())
        self.region = nn.Sequential(nn.Linear(32, hidden), nn.GELU(),
                                    nn.Linear(hidden, hidden), nn.GELU(),
                                    nn.Linear(hidden, 32))
        self.heads = nn.ModuleDict({"digit": nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 10))})
        axis = torch.linspace(0, 1, side)
        y, x = torch.cartesian_prod(axis, axis).unbind(dim=-1)
        pooling = torch.stack(((1-x)*(1-y), x*(1-y), (1-x)*y, x*y), dim=1)
        self.register_buffer("pooling", pooling / pooling.sum(dim=0))

    def encode(self, tiles):
        # Subtracting the response to a blank tile makes zero an interpretable
        # value for a skipped region, even when the shared MLP has biases.
        joined = torch.cat((self.stem(tiles.reshape(-1, 64)), self.stem(tiles.new_zeros(1, 64))))
        return joined[:-1].reshape(*tiles.shape[:-1], 32), joined[-1:]

    def features(self, cheap, blank):
        return self.region(cheap) - blank

    def readout(self, features, head="digit"):
        pooled = features.transpose(1, 2) @ self.pooling
        return self.heads[head](pooled.flatten(1))

    def forward(self, tiles):
        cheap, blank = self.encode(tiles)
        raw = self.region(torch.cat((cheap.flatten(0, 1), blank)))
        return self.readout((raw[:-1] - raw[-1:]).reshape_as(cheap))

    def dense_execute(self, tiles, blank_feature):
        cheap, _ = self.encode(tiles)
        return self.readout(self.features(cheap.flatten(0, 1), blank_feature).reshape_as(cheap))


class Router(nn.Module):
    def __init__(self, side, mode, rounds=3, ramp=0.35, seed_margin=0.20,
                 bounded=False, anchored=False):
        super().__init__()
        if mode not in ("one", "local", "adaptive"):
            raise ValueError(f"Unknown routing mode {mode}")
        self.side, self.mode, self.rounds = side, mode, rounds
        self.ramp, self.seed_margin = ramp, seed_margin
        self.bounded = bounded
        self.anchored = anchored
        self.scout = nn.Sequential(nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 1))
        self.context = nn.Linear(32, 8, bias=False)
        self.candidate = nn.Linear(32, 8, bias=False)
        self.context_score = nn.Linear(32, 1, bias=False)

    def window(self, values, pool):
        batch, sites, channels = values.shape
        image = values.transpose(1, 2).reshape(batch, channels, self.side, self.side)
        return pool(image, 3, stride=1, padding=1).reshape(batch, channels, sites).transpose(1, 2)

    def gate(self, score, threshold):
        return ((score - threshold) / self.ramp).clamp(0.0, 1.0)

    def conditioned_score(self, context, cheap):
        similarity = (self.context(context) * self.candidate(cheap)).sum(-1) / (8 ** 0.5)
        return self.context_score(context).squeeze(-1) + similarity

    def initial_scores(self, cheap):
        context = self.window(cheap, F.avg_pool2d)
        scores = self.scout(cheap).squeeze(-1) + self.conditioned_score(context, cheap)
        if self.bounded:
            scores = scores - scores.mean(dim=1, keepdim=True)
            scores = scores / (scores.square().mean(dim=1, keepdim=True) + 0.25).sqrt()
        if self.anchored:
            scores = scores - scores.amax(dim=1, keepdim=True)
        return scores

    def init_gates(self, scores, threshold):
        threshold = threshold + (0 if self.mode == "one" else self.seed_margin)
        if self.anchored:
            threshold = torch.as_tensor(threshold, dtype=scores.dtype, device=scores.device).clamp_max(-0.025)
        return self.gate(scores, threshold)

    def expand(self, scores, cheap, heavy, gates, threshold):
        frontier = self.window(gates.unsqueeze(-1), F.max_pool2d).squeeze(-1)
        if self.mode == "adaptive":
            incoming = self.window(heavy * gates.unsqueeze(-1), F.avg_pool2d)
            normalizer = self.window(gates.unsqueeze(-1), F.avg_pool2d)
            context = incoming / (normalizer + 0.1)
            adjustment = self.conditioned_score(context, cheap)
            if self.bounded:
                adjustment = 0.5 * adjustment.tanh()
            scores = scores + adjustment
        return torch.maximum(gates, frontier * self.gate(scores, threshold))

    def from_cache(self, backbone, cheap, heavy, threshold):
        scores = self.initial_scores(cheap)
        gates = self.init_gates(scores, threshold)
        if self.mode != "one":
            for _ in range(self.rounds - 1):
                gates = self.expand(scores, cheap, heavy, gates, threshold)
        return backbone.readout(heavy * gates.unsqueeze(-1)), gates

    def execute(self, backbone, tiles, threshold, trace=False, blank_feature=None):
        cheap, blank = backbone.encode(tiles)
        # This value is independent of the sample at inference. The benchmark
        # supplies the precomputed constant to all sparse variants.
        if blank_feature is None:
            blank_feature = backbone.region(blank)
        scores = self.initial_scores(cheap)
        gates = self.init_gates(scores, threshold)
        heavy = torch.zeros_like(cheap.flatten(0, 1))
        executed = torch.zeros_like(gates, dtype=torch.bool)
        history = []
        for round_id in range(1 if self.mode == "one" else self.rounds):
            if round_id:
                gates = self.expand(scores, cheap, heavy.reshape_as(cheap), gates, threshold)
            active = gates > 0
            indices = (active & ~executed).flatten().nonzero().flatten()
            if indices.numel():
                inputs = cheap.flatten(0, 1).index_select(0, indices)
                heavy.index_copy_(0, indices, backbone.features(inputs, blank_feature))
            executed |= active
            if trace:
                history.append(active.sum(dim=1))
        logits = backbone.readout(heavy.reshape_as(cheap) * gates.unsqueeze(-1))
        return (logits, torch.stack(history, dim=1)) if trace else logits
