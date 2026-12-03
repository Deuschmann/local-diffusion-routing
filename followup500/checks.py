"""Read-only baseline audit and bounded-memory training-batch profiling."""
import argparse
import gc
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from scale500 import runner
from scale500.data import CACHE, Graphs
from scale500.models import Model as Original
from .models import Model
from .worker import sources


def reused_paths(previous):
    groups = {}
    for task in ('func', 'struct'):
        lr = '.001' if task == 'func' else '.0003'
        groups[f'mass/{task}/D'] = [previous/'final'/task/'sender'/f'lr_{float(lr):g}_seed_{s}' for s in range(3)]
    groups['shared_gine/func/sender_rwse'] = [previous/'final/func/sender_rwse'/f'lr_0.001_seed_{s}' for s in range(5)]
    groups['sensitivity/struct/drop0_lr0.001'] = [previous/'final/struct/sender_rwse'/f'lr_0.001_seed_{s}' for s in range(3)]
    return groups


def audit(previous, output):
    runner.initialize(0, 2)
    manifest = json.loads((CACHE/'manifest.json').read_text())
    data = Graphs(CACHE, 'train', manifest)
    combined = json.loads((previous/'test_seal.json').read_text())
    records = {}
    for paths in reused_paths(previous).values():
        for path in paths:
            if str(path) in records: continue
            job = json.loads((path/'job.json').read_text())
            runner.verify_job(job)
            complete = runner.verify_complete(path, job)
            expected = dict(epochs=250, warmup=5, batch_size=128, microbatch=64,
                            weight_decay=.0001, clip_grad=5., threads=2, phase='final')
            for key, value in expected.items():
                if job[key] != value: raise RuntimeError((path, key, job[key], value))
            if job['model']['steps'] != 8 or job['model']['dropout'] != .1:
                raise RuntimeError('Unexpected baseline configuration')
            if combined['runs'][str(path)] != runner.sha256(path/'complete.json'):
                raise RuntimeError('Baseline combined seal changed')
            result = json.loads((path/'test.json').read_text())
            group_seal = Path(combined['per_run_seal'][str(path)])
            if result['seal_sha256'] != runner.sha256(group_seal):
                raise RuntimeError('Baseline group seal changed')
            if result['predictions_sha256'] != runner.sha256(path/'predictions.pt'):
                raise RuntimeError('Baseline predictions changed')
            runner.initialize(job['seed'], 2)
            old = Original(**job['model'])
            runner.initialize(job['seed'], 2)
            new = Model(**job['model'])
            for name, value in old.state_dict().items():
                torch.testing.assert_close(value, new.state_dict()[name], rtol=0, atol=0)
            checkpoint = torch.load(path/'best.pt', map_location='cpu', weights_only=True)
            if checkpoint['job_sha256'] != runner.digest(job) or checkpoint['selection'] != complete['best']:
                raise RuntimeError('Baseline checkpoint metadata changed')
            old.load_state_dict(checkpoint['model']); new.load_state_dict(checkpoint['model'])
            old.eval(); new.eval()
            batch = data.batch([0, 1, 2, 3], job['task'])
            with torch.inference_mode():
                x, y = old(batch), new(batch)
                torch.testing.assert_close(x, y, rtol=0, atol=0)
            records[str(path)] = dict(job_sha256=runner.sha256(path/'job.json'),
                complete_sha256=runner.sha256(path/'complete.json'), best_sha256=complete['best_sha256'],
                test_sha256=runner.sha256(path/'test.json'), forward_max_error=float((x-y).abs().max()),
                identical_initial_parameters=True, effective_dropout=0.,
                declared_dropout=job['model']['dropout'], parameters=complete['parameters'])
    runner.json_save(output, dict(status='passed', reused_runs=records, source_sha256=sources(),
                                  data_manifest_sha256=runner.sha256(CACHE/'manifest.json')))
    print(f'PASS: {len(records)} reused runs, identical initialization and trained forward outputs', flush=True)


def profile(output, memory_fraction):
    runner.initialize(42, 2)
    device = torch.device('cuda:0')
    torch.cuda.set_per_process_memory_fraction(memory_fraction, device)
    manifest = json.loads((CACHE/'manifest.json').read_text())
    data = Graphs(CACHE, 'train', manifest)
    ids = sorted(range(len(data)), key=lambda i: data.sizes[i], reverse=True)[:64]
    records = []
    configs = [dict(mode='sender', width=235, fusion='uniform', pooling='mass'),
               dict(mode='sender_rwse', width=234, reaction_dropout=.1),
               dict(mode='shared_gine', width=234, shared_gine_hidden=540, dropout=0.)]
    for config in configs:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        model = Model(node_dim=data.node_width, edge_dim=data.bond_width, outputs=11,
                      readout='size_scaled', **config).to(device).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        batch = runner.move(data.batch(ids, 'struct'), device)
        torch.cuda.synchronize(); start = time.perf_counter()
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            loss = F.l1_loss(model(batch), batch[6]); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
        torch.cuda.synchronize()
        row = dict(config=config, nodes=len(batch[0]), edges=batch[2].size(1), graphs=64,
                   peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                   peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                   two_steps_seconds=time.perf_counter()-start, finite_loss=bool(torch.isfinite(loss)))
        records.append(row); print(json.dumps(row), flush=True)
        del model, optimizer, batch, loss
        gc.collect(); torch.cuda.empty_cache()
    runner.json_save(output, dict(status='passed', memory_fraction=memory_fraction,
                                  device=torch.cuda.get_device_name(), records=records))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['audit', 'profile'])
    parser.add_argument('--previous', type=Path, default=Path('runs_local/scale500_fast'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--memory-fraction', type=float, default=.2)
    args = parser.parse_args()
    if args.phase == 'audit': audit(args.previous.resolve(), args.output)
    else: profile(args.output, args.memory_fraction)
