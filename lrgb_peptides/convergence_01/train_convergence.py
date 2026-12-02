"""Run an isolated, resumable long-budget Peptides experiment."""

import argparse
import json
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from peptide_data import Dataset, SIZES, TASKS, sha256
from peptide_models import MODES
from train_peptides import atomic_save, evaluate, make_model, measure_step, report_metric, state_settings


def save_checkpoint(path, state):
    temp = path.with_suffix('.tmp')
    torch.save(state, temp)
    temp.replace(path)


def setup(args):
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    manifest = json.loads((args.cache / 'manifest.json').read_text())
    assert {name: info['graphs'] for name, info in manifest['splits'].items()} == SIZES
    train_fps = set(manifest['splits']['train']['fingerprints'])
    validation_ids = [i for i, fp in enumerate(manifest['splits']['val']['fingerprints'])
                      if fp not in train_fps]
    args.seeds = [args.seed]
    settings = state_settings(args, args.cache)
    if hasattr(args, 'device'):
        settings['device'] = str(args.device)
    settings.update(seed=args.seed, task=args.task, mode=args.mode, variant=args.variant,
                    scheduler={'name': 'cosine', 'end_lr': args.lr / 100},
                    validation_graphs=len(validation_ids), validation_filter='reject train tensor matches')
    settings['code'][Path(__file__).name] = sha256(Path(__file__))
    if args.variant != 'original':
        settings['code']['ablation_models.py'] = sha256(Path(__file__).with_name('ablation_models.py'))
    return manifest, validation_ids, settings


def build_model(args, data):
    if args.variant == 'original':
        return make_model(args.mode, data, args.task, args.steps)
    from ablation_models import AblationModel
    return AblationModel(args.mode, data.node_width, data.bond_width,
                         TASKS[args.task][1], args.steps, args.variant)


def train(args, manifest, validation_ids, settings):
    args.run.mkdir(parents=True, exist_ok=True)
    train_data = Dataset(args.cache, 'train', manifest)
    val = Dataset(args.cache, 'val', manifest)
    val_batches = list(val.batches(validation_ids, args.task, args.max_nodes))
    torch.manual_seed(args.seed)
    model = build_model(args, train_data).to(getattr(args, 'device', 'cpu'))
    count = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=args.lr / 100)
    rng = torch.Generator().manual_seed(args.seed + 87231)
    path = args.run / 'state.pt'
    if path.exists():
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['settings'] != settings or state['parameters'] != count:
            raise RuntimeError('Recorded settings changed')
        if len(state['history']) == args.epochs:
            return
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['schedule'])
        rng.set_state(state['rng'])
        torch.random.set_rng_state(state['torch_rng'])
    else:
        state = {'settings': settings, 'parameters': count, 'history': [], 'best': None}

    print(f"TRAIN {args.task}/{args.mode}/{args.variant} seed={args.seed} params={count} "
          f"val={len(validation_ids)} start={len(state['history']) + 1}", flush=True)
    for epoch in range(len(state['history']) + 1, args.epochs + 1):
        started = perf_counter()
        model.train()
        order = torch.randperm(len(train_data), generator=rng).tolist()
        losses, grads = [], []
        for batch in train_data.batches(order, args.task, args.max_nodes):
            loss, grad, _ = measure_step(args.task, model, batch, opt)
            losses.append(loss)
            grads.append(grad)
        score, _, _ = evaluate(model, val_batches, args.task)
        metric_key = score if args.task == 'func' else -score
        if state['best'] is None or metric_key > state['best']['key']:
            state['best'] = {'key': metric_key, 'validation': score, 'epoch': epoch,
                             'model': {name: value.clone() for name, value in model.state_dict().items()}}
        lr = opt.param_groups[0]['lr']
        schedule.step()
        state['history'].append({'epoch': epoch, 'validation': score, 'train_loss': mean(losses),
                                 'mean_grad_norm': mean(grads), 'lr': lr, 'batches': len(losses),
                                 'seconds': perf_counter() - started})
        state.update(model=model.state_dict(), optimizer=opt.state_dict(), schedule=schedule.state_dict(),
                     rng=rng.get_state(), torch_rng=torch.random.get_rng_state())
        save_checkpoint(path, state)
        print(f"e{epoch:03d} val={score:.5f} best={state['best']['epoch']:03d} "
              f"time={state['history'][-1]['seconds']:.1f}s", flush=True)


def locked_state(args, settings):
    path = args.run / 'state.pt'
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['settings'] != settings or len(state['history']) != args.epochs:
        raise RuntimeError(f'Incomplete or changed training configuration at {args.run}')
    return state


def lock(args, settings):
    state = locked_state(args, settings)
    best = {name: value for name, value in state['best'].items() if name != 'model'}
    atomic_save(args.run / 'lock.json', {'state_sha256': sha256(args.run / 'state.pt'),
                'settings': settings, 'parameters': state['parameters'], 'best': best,
                'history': state['history']})


def test(args, manifest, settings):
    state = locked_state(args, settings)
    selection = json.loads((args.run / 'lock.json').read_text())
    if selection['settings'] != settings or selection['state_sha256'] != sha256(args.run / 'state.pt'):
        raise RuntimeError('Selected checkpoint changed')
    data = Dataset(args.cache, 'test', manifest)
    model = build_model(args, data).to(getattr(args, 'device', 'cpu'))
    model.load_state_dict(state['best']['model'])
    fps = manifest['splits']
    seen = set(fps['train']['fingerprints']) | set(fps['val']['fingerprints'])
    disjoint = torch.tensor([fp not in seen for fp in fps['test']['fingerprints']])
    batch = list(data.batches(range(len(data)), args.task, args.max_nodes))
    score, target, pred = evaluate(model, batch, args.task)
    result = {'official_test': score, 'test_without_exact_seen': report_metric(args.task, target[disjoint], pred[disjoint]),
              'official_graphs': len(data), 'exact_disjoint_graphs': int(disjoint.sum()), 'selection': selection['best']}
    atomic_save(args.run / 'test.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('train', 'lock', 'test'))
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=ROOT / 'data' / 'packed_official')
    parser.add_argument('--task', required=True, choices=TASKS)
    parser.add_argument('--mode', required=True, choices=MODES)
    parser.add_argument('--variant', default='original')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--steps', type=int, default=8)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--max-nodes', type=int, default=24000)
    parser.add_argument('--lr', type=float, default=0.002)
    args = parser.parse_args()
    if min(args.epochs, args.steps, args.threads, args.max_nodes) < 1 or args.lr <= 0:
        parser.error('Training sizes and learning rate must be positive')
    manifest, validation_ids, settings = setup(args)
    if args.phase == 'train':
        train(args, manifest, validation_ids, settings)
    elif args.phase == 'lock':
        lock(args, settings)
    else:
        test(args, manifest, settings)


if __name__ == '__main__':
    main()
