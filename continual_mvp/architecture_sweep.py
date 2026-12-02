"""Compare expert blocks and message passing with frozen old blocks."""

import argparse
import copy
import json
from pathlib import Path
from statistics import mean, stdev
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

import continual_mvp as mvp
import prototype_controls as controls
import routing_guard_pilot as guard


POLICY = guard.POLICIES["center_stop_admission"]
BASE_MODES = ("grid_mlp", "grid_gated", "grid_conv", "grid_gru", "grid_gnn", "graph_gnn")
MEASURES = ("final_average", "old_average", "last_task", "forgetting", "mean_calls",
            "mean_candidate_scores", "final_parameters", "occupied")


class GatedMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gates = nn.Linear(mvp.DIM, 84)
        self.output = nn.Linear(42, mvp.DIM)

    def forward(self, state, anchor):
        value, gate = self.gates(state).chunk(2, dim=1)
        return self.output(value * F.silu(gate))


class SpatialConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 30, 3, padding=1), nn.GELU(),
            nn.Conv2d(30, 28, 3, padding=1), nn.GELU(),
            nn.Conv2d(28, 1, 3, padding=1),
        )

    def forward(self, state, anchor):
        return self.layers(state.reshape(-1, 1, 8, 8)).flatten(1)


class RecurrentUpdate(nn.Module):
    def __init__(self):
        super().__init__()
        self.project_state = nn.Linear(mvp.DIM, 21)
        self.cell = nn.GRUCell(mvp.DIM, 21)
        self.project_update = nn.Linear(21, mvp.DIM)

    def forward(self, state, anchor):
        hidden = self.project_state(state)
        return self.project_update(self.cell(anchor, hidden) - hidden)


class ResidualExpert(nn.Module):
    def __init__(self, operator, key, gamma):
        super().__init__()
        self.operator = operator()
        self.gamma = nn.Parameter(torch.tensor(gamma))
        self.register_buffer("key", F.normalize(key.detach().clone(), dim=0))

    def forward(self, state, anchor):
        return state + self.gamma * self.operator(state, anchor)


OPERATORS = {"grid_gated": GatedMLP, "grid_conv": SpatialConv, "grid_gru": RecurrentUpdate}


class SweepGrid(guard.GuardedGrid):
    def __init__(self, x, seed, threshold, mode):
        self.mode = mode
        self.graph_edges = None
        super().__init__(x, seed, threshold)
        if self.mode == "graph_gnn":
            self.graph_edges = {slot: set(self.slots) - {slot} for slot in self.slots}
            self.refresh()

    def make_block(self, key, gamma):
        operator = OPERATORS.get(self.mode)
        if operator is None:
            return super().make_block(key, gamma)
        return ResidualExpert(operator, key, gamma)

    def block_bank(self):
        if self.mode in OPERATORS:
            return list(self.blocks.values())
        return super().block_bank()

    def transform(self, state, anchor, positions, bank):
        if self.mode not in OPERATORS:
            return super().transform(state, anchor, positions, bank)
        output = torch.zeros_like(state)
        for position in positions.unique().tolist():
            rows = torch.where(positions == position)[0]
            values = bank[position](state[rows], anchor[rows])
            output.index_copy_(0, rows, values)
        return output

    def select_edges(self, table):
        if self.mode not in ("grid_gnn", "graph_gnn"):
            return super().select_edges(table)
        scores, slots = table.topk(2, dim=1)
        eligible = scores > self.threshold
        selected = (scores / 0.2).masked_fill(~eligible, torch.finfo(scores.dtype).min)
        weights = selected.softmax(dim=1)
        source, rank = eligible.nonzero(as_tuple=True)
        return source, slots[source, rank], weights[source, rank]

    def aggregate_messages(self, values, weights, inverse, size):
        if size == 0:
            return values.new_empty((0, mvp.DIM))
        pooled = super().aggregate_messages(values, weights, inverse, size)
        if self.mode not in ("grid_gnn", "graph_gnn"):
            return pooled
        incoming = weights.new_zeros(size).index_add(0, inverse, weights)
        return pooled / incoming[:, None].clamp_min(1e-12)

    def refresh(self):
        super().refresh()
        if self.graph_edges is None:
            return
        neighbors = [sorted(self.graph_edges.get(slot, ())) for slot in range(mvp.SLOTS)]
        self.candidates = torch.tensor([row + [-1] * (8 - len(row)) for row in neighbors])

    def add(self, event, seed, inherit):
        super().add(event, seed, inherit)
        if self.graph_edges is None:
            return
        available = [slot for slot, edges in self.graph_edges.items() if len(edges) < 8]
        if not available:
            raise RuntimeError("No available graph neighbor")
        # Match the spatial-GNN growth events, changing only the connectivity
        # rule. Connect the parent when possible, plus most similar older keys.
        key = self.blocks[str(event.slot)].key
        ranked = sorted(available, key=lambda slot: (
            slot != event.parent, -float(key @ self.blocks[str(slot)].key), slot
        ))
        neighbors = ranked[:3]
        self.graph_edges[event.slot] = set(neighbors)
        for neighbor in neighbors:
            self.graph_edges[neighbor].add(event.slot)
        self.refresh()


def run_grid(mode, seed, train, test, args, schedule=None):
    torch.manual_seed(seed)
    model = SweepGrid(train[0][0], seed, args.diffusion_threshold, mode)
    stages = []
    births = []
    for task, data in enumerate(train):
        if task == 0:
            new_slots = []
            trainable, _ = mvp.train(model, data, task, args.epochs, seed * 10)
        else:
            proposals = (guard.propose(model, data, task, seed, args)
                         if schedule is None else schedule[task - 1])
            births.append(proposals)
            events = guard.open_slots(model, proposals, POLICY)
            new_slots = [event.slot for event in events]
            trainable, _ = mvp.train(
                model, data, task, args.epochs, seed * 10 + task,
                block_lrs=dict.fromkeys(new_slots, mvp.LR), freeze_old_head=True,
            )
            if new_slots:
                guard.calibrate_admission(model, data[0], 2 * (task + 1), new_slots)
        guard.calibrate_stops(model, data[0], 2 * (task + 1))
        stage = mvp.evaluate(model, test, task, new_slots)
        stage.update(new_slots=new_slots, parameters=mvp.parameter_count(model), trainable=trainable)
        stages.append(stage)
        mvp.log_phase(seed, mode, task, stage)
    return stages, births, model


@torch.inference_mode()
def first_hop_probe(model, test):
    """Score one extra block against STOP with the final weights and head."""
    model.eval()
    bank = model.block_bank()
    keys = torch.stack([model.blocks[str(slot)].key for slot in model.slots])
    slots = torch.tensor(model.slots)
    possible = torch.arange(len(slots))
    results = []
    for x, y in test:
        totals = dict.fromkeys(("stop_correct", "selected_correct", "guarded_oracle_correct",
                                "neighbor_oracle_correct", "any_oracle_correct",
                                "guarded_confidence_correct", "local_confidence_correct",
                                "neighbor_helps", "guarded_neighbor_helps", "nonlocal_only_helps",
                                "selected_helps", "selected_hurts", "selected_continues",
                                "local_candidates", "guarded_candidates"), 0)
        for features, labels in zip(x.split(mvp.BATCH), y.split(mvp.BATCH)):
            entries = (features @ keys[:4].T).argmax(1)
            entry_slots = slots[entries]
            start = model.transform(features, features, entries, bank)
            before = model.head(start, 2 * mvp.TASKS)
            row = torch.arange(len(features))
            starting_cost = -before.log_softmax(1)[row, labels]
            # One forward through each alternate block for diagnostic purposes.
            state = start.repeat_interleave(len(slots), dim=0)
            anchors = features.repeat_interleave(len(slots), dim=0)
            output = model.transform(state, anchors, possible.repeat(len(features)), bank)
            downstream = model.head(output, 2 * mvp.TASKS).view(len(features), len(slots), -1)
            labels_on_edges = labels[:, None, None].expand(-1, len(slots), 1)
            cost = -downstream.log_softmax(2).gather(2, labels_on_edges).squeeze(2)
            correct = downstream.argmax(2) == labels[:, None]
            checked = possible[None, :] != entries[:, None]
            local = mvp.ADJACENCY[entry_slots[:, None], slots[None, :]]
            unseen_local_cost = cost.masked_fill(~local, torch.inf)
            local_cost, local_index = unseen_local_cost.min(dim=1)
            best_cost, best_index = cost.masked_fill(~checked, torch.inf).min(dim=1)

            query = F.normalize(start, dim=1)
            neighbors = model.candidates[entry_slots]
            valid = neighbors >= 0
            position = model.positions[neighbors.clamp_min(0)].clamp_min(0)
            scores = (query[:, None, :] * keys[position]).sum(2).masked_fill(~valid, -torch.inf)
            scores = model.filter_route_scores(entry_slots, neighbors, query, scores)
            selected_score, selected_slot = scores.max(1)
            selected = position[row, selected_slot]
            continues = selected_score > model.threshold
            all_scores = (query[:, None, :] * keys).sum(2)
            guarded = (all_scores > model.threshold) & local
            guarded &= all_scores >= model.admission[slots]
            stop_score = (query * model.stop_keys[entry_slots]).sum(1)
            guarded &= (~model.stop_present[entry_slots, None]) | (all_scores > stop_score[:, None])
            guarded_cost, guarded_index = cost.masked_fill(~guarded, torch.inf).min(1)
            stop_correct = before.argmax(1) == labels
            guarded_helps = guarded_cost < starting_cost - 0.01
            local_helps = local_cost < starting_cost - 0.01
            any_helps = best_cost < starting_cost - 0.01
            confidence = downstream.log_softmax(2).amax(2)
            stop_confidence = before.log_softmax(1).amax(1)
            guarded_confidence, guarded_confidence_index = confidence.masked_fill(~guarded, -torch.inf).max(1)
            local_confidence, local_confidence_index = confidence.masked_fill(~local, -torch.inf).max(1)
            values = {
                "stop_correct": stop_correct,
                "selected_correct": torch.where(continues, correct[row, selected], stop_correct),
                "guarded_oracle_correct": torch.where(guarded_helps, correct[row, guarded_index], stop_correct),
                "neighbor_oracle_correct": torch.where(local_helps, correct[row, local_index], stop_correct),
                "any_oracle_correct": torch.where(any_helps, correct[row, best_index], stop_correct),
                "guarded_confidence_correct": torch.where(guarded_confidence > stop_confidence,
                                                          correct[row, guarded_confidence_index], stop_correct),
                "local_confidence_correct": torch.where(local_confidence > stop_confidence,
                                                        correct[row, local_confidence_index], stop_correct),
                "neighbor_helps": local_helps,
                "guarded_neighbor_helps": guarded_helps,
                "nonlocal_only_helps": any_helps & ~local_helps,
                "selected_helps": continues & (cost[row, selected] < starting_cost - 0.01),
                "selected_hurts": continues & (cost[row, selected] > starting_cost + 0.01),
                "selected_continues": continues,
                "local_candidates": local.sum(1),
                "guarded_candidates": guarded.sum(1),
            }
            for name, value in values.items():
                totals[name] += int(value.sum())
        results.append({name: value / len(y) for name, value in totals.items()})
    return results


@torch.no_grad()
def run_input_lda(train, test):
    covariance = torch.zeros((mvp.DIM, mvp.DIM), dtype=torch.float64)
    identity = torch.eye(mvp.DIM, dtype=torch.float64)
    centers = []
    degrees = 0
    stages = []
    for task, (x, y) in enumerate(train):
        for label in y.unique():
            features = x[y == label].double()
            center = features.mean(dim=0)
            centered = features - center
            covariance += centered.T @ centered
            degrees += len(features) - 1
            centers.append(center)
        pooled = covariance / degrees
        shrinkage = 0.1
        scale = pooled.diagonal().mean().clamp_min(1e-12)
        pooled = (1 - shrinkage) * pooled + (shrinkage * scale) * identity
        centers_tensor = torch.stack(centers)
        weights = torch.linalg.solve(pooled, centers_tensor.T)
        offsets = (centers_tensor.T * weights).sum(dim=0) * -0.5
        accuracy = [((x_test.double() @ weights + offsets).argmax(1) == y_test).double().mean().item()
                    for x_test, y_test in test[:task + 1]]
        stages.append({"parameters": 0, "mean_calls": 0, "average_accuracy": mean(accuracy),
                       "accuracy_by_task": accuracy, "statistic_values": covariance.numel()
                       + centers_tensor.numel() + 1})
    return stages


def summarize(runs):
    result = {}
    for mode in dict.fromkeys(run["mode"] for run in runs):
        rows = [mvp.summary_row(run["stages"]) for run in runs if run["mode"] == mode]
        result[mode] = {}
        for key in MEASURES:
            values = [row[key] for row in rows if key in row]
            if values:
                result[mode][key] = {"mean": mean(values),
                                     "sd": stdev(values) if len(values) > 1 else None}
    return result


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--dataset", choices=("MNIST", "Fashion-MNIST"), required=True)
    parser.add_argument("--reference", type=Path, default=here / "continual_results.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--probe-only", action="store_true",
                        help="Reproduce the MLP grid and evaluate its first-hop choices")
    options = parser.parse_args()
    settings = json.loads(options.reference.read_text())["settings"]
    args = SimpleNamespace(**settings)
    torch.set_num_threads(2)
    train, test = mvp.load_tasks(options.data_dir, args.train_per_class, args.test_per_class,
                                 center=True)
    if options.probe_only:
        probes = []
        for seed in args.seeds:
            stages, _, model = run_grid("grid_mlp", seed, train, test, args)
            probes.append({"seed": seed, "normal_accuracy": stages[-1]["average_accuracy"],
                           "by_task": first_hop_probe(model, test)})
        rows = [row for probe in probes for row in probe["by_task"]]
        report = {"dataset": options.dataset, "runs": probes,
                  "summary": {key: mean(row[key] for row in rows) for key in rows[0]}}
        options.output.parent.mkdir(parents=True, exist_ok=True)
        mvp.save_report(options.output, report)
        print(json.dumps(report["summary"], indent=2), flush=True)
        return
    runs = [
        {"seed": None, "mode": "input_ncm", "stages": controls.run_input_ncm(train, test)},
        {"seed": None, "mode": "input_lda", "stages": run_input_lda(train, test)},
    ]
    for seed in args.seeds:
        graph_schedule = None
        for mode in BASE_MODES:
            stages, births, _ = run_grid(mode, seed, train, test, args,
                                         graph_schedule if mode == "graph_gnn" else None)
            if mode == "grid_gnn":
                graph_schedule = births
            runs.append({"seed": seed, "mode": mode, "stages": stages})
    report = {"dataset": options.dataset, "settings": {**settings, "center": True,
              "policy": "center_stop_admission", "task_protocol": "no replay; no test task ID",
              "lda_shrinkage": 0.1, "gnn_max_edges": 2, "gnn_attention_temperature": 0.2},
              "runs": runs, "summary": summarize(runs)}
    options.output.parent.mkdir(parents=True, exist_ok=True)
    mvp.save_report(options.output, report)
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
