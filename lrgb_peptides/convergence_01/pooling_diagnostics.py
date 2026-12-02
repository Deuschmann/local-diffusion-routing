"""Swap transported features and readout mass in locked 8-epoch checkpoints."""

import argparse
from collections import Counter, defaultdict
import json
from math import exp
from pathlib import Path

import torch

from train_convergence import ROOT
from ablation_models import AblationModel, VARIANTS
from peptide_data import Dataset, TASKS, sha256
from peptide_models import sum_at
from train_peptides import atomic_save, evaluate, make_model, report_metric


def verify_ablation(batch, train, task, steps):
    torch.manual_seed(0)
    for mode in ('dynamic', 'fixed'):
        original = make_model(mode, train, task, steps)
        reference = AblationModel(mode, train.node_width, train.bond_width, TASKS[task][1], steps, 'reference')
        reference.load_state_dict(original.state_dict())
        for freeze in (False, True):
            torch.testing.assert_close(original(batch, freeze_scores=freeze), reference(batch, freeze_scores=freeze),
                                       atol=0, rtol=0)
        original(batch).square().mean().backward()
        reference(batch).square().mean().backward()
        for left, right in zip(original.parameters(), reference.parameters()):
            torch.testing.assert_close(left.grad, right.grad, atol=2e-7, rtol=2e-5)
        original_count = sum(p.numel() for p in original.parameters())
        for variant in VARIANTS:
            model = AblationModel(mode, train.node_width, train.bond_width, TASKS[task][1], steps, variant)
            gate = variant in ('graph_gate', 'node_gate')
            assert sum(p.numel() for p in model.parameters()) == original_count + (24 if gate else 0)
            if gate:
                model.load_state_dict(original.state_dict(), strict=False)
                torch.testing.assert_close(original(batch), model(batch), atol=0, rtol=0)
                _, mass, _ = model.transport(batch)
                per_graph = sum_at(batch[3], mass, len(batch[4]))
                torch.testing.assert_close(per_graph, torch.ones_like(per_graph), atol=2e-6, rtol=0)


@torch.inference_mode()
def swap(model, batches, task, mode):
    predictions = defaultdict(list)
    targets = []
    mass_tv, feature_shift, mass_shift = [], [], []
    max_mass_error = 0.
    for batch in batches:
        dynamic_h, dynamic_mass, h0 = model.transport(batch)
        graph, counts = batch[3:5]
        uniform = counts[graph].reciprocal()
        features = {'learned': dynamic_h}
        masses = {'learned': dynamic_mass, 'uniform': uniform}
        if mode == 'dynamic':
            frozen_h, frozen_mass, _ = model.transport(batch, freeze_scores=True)
            features['frozen'] = frozen_h
            masses['frozen'] = frozen_mass
            mass_shift.append(sum_at(graph, (dynamic_mass - frozen_mass).abs(), len(counts)) * 0.5)
            node_shift = (model.norm(dynamic_h) - model.norm(frozen_h)).square().mean(dim=1)
            feature_shift.append((sum_at(graph, node_shift, len(counts)) / counts).sqrt())
        for tag, h in features.items():
            for pool, mass in masses.items():
                predictions[f'{tag}_h__{pool}_pool'].append(model.predict(batch, h, mass, h0))
        mass_tv.append(sum_at(graph, (dynamic_mass - uniform).abs(), len(counts)) * 0.5)
        max_mass_error = max(max_mass_error, float((sum_at(graph, dynamic_mass, len(counts)) - 1).abs().max()))
        targets.append(batch[-1])
    y = torch.cat(targets)
    detail = {'scores': {name: report_metric(task, y, torch.cat(items)) for name, items in predictions.items()},
              'learned_rate': float(model.rate_logit.sigmoid()),
              'mass_tv_from_uniform': float(torch.cat(mass_tv).mean()), 'max_mass_error': max_mass_error}
    if mass_shift:
        detail['mass_tv_after_freeze'] = float(torch.cat(mass_shift).mean())
        detail['normalized_features_rms_after_freeze'] = float(torch.cat(feature_shift).mean())
    return detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cache = ROOT / 'data' / 'packed_official'
    manifest = json.loads((cache / 'manifest.json').read_text())
    previous = ROOT / 'neural_01'
    ledger = json.loads((previous / 'training.json').read_text())
    if ledger['settings']['dataset'] != sha256(cache / 'manifest.json'):
        raise RuntimeError('Checkpoint data manifest differs')
    steps, budget = (ledger['settings'][key] for key in ('steps', 'node_batch_limit'))
    train = Dataset(cache, 'train', manifest)
    val = Dataset(cache, 'val', manifest)
    train_fps = set(manifest['splits']['train']['fingerprints'])
    selected = [i for i, fp in enumerate(manifest['splits']['val']['fingerprints']) if fp not in train_fps]
    degrees = val.data['edge'][0].long() + val.data['node_ptr'][:-1].repeat_interleave(torch.diff(val.data['edge_ptr']))
    degree_counts = Counter(torch.bincount(degrees, minlength=sum(val.sizes)).tolist())
    result = {'evaluation_split': 'validation excluding exact ordered train matches',
              'validation_graphs': len(selected), 'full_validation_out_degrees': degree_counts,
              'score_ratio_upper_bound': exp(4), 'runs': []}
    for task in TASKS:
        verify_ablation(train.batch(list(range(6)), task), train, task, steps)
        batches = list(val.batches(selected, task, budget))
        for row in ledger['runs']:
            if row['task'] != task:
                continue
            mode = row['mode']
            checkpoint = previous / row['checkpoint']
            if sha256(checkpoint) != row['sha256']:
                raise RuntimeError(f'Checkpoint changed: {checkpoint}')
            weights = torch.load(checkpoint, weights_only=True)
            if mode == 'gine':
                model = make_model(mode, train, task, steps)
                model.load_state_dict(weights)
                detail = {'scores': {'learned_h__uniform_pool': evaluate(model, batches, task)[0]}}
            else:
                model = AblationModel(mode, train.node_width, train.bond_width, TASKS[task][1], steps, 'reference')
                model.load_state_dict(weights)
                detail = swap(model, batches, task, mode)
            result['runs'].append({**{k: row[k] for k in ('task', 'mode', 'seed')}, **detail})
            print(task, mode, row['seed'], detail['scores'], flush=True)
    atomic_save(args.output, result)


if __name__ == '__main__':
    main()
