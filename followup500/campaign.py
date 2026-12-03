"""Registered follow-up matrix, opportunistic GPU scheduling and sealed testing."""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from scale500 import runner
from scale500.suite import immutable
from .checks import reused_paths
from .worker import sources


def read(path):
    return json.loads(Path(path).read_text())


def register(root, previous):
    audit = read(root/'baseline_audit.json')
    profile = read(root/'memory_profile.json')
    if audit['status'] != 'passed' or audit['source_sha256'] != sources() or profile['status'] != 'passed':
        raise RuntimeError('Preflight missing or stale')
    for path, record in audit['reused_runs'].items():
        for name in ('job', 'complete', 'best', 'test'):
            suffix = '.pt' if name == 'best' else '.json'
            if runner.sha256(Path(path)/(name+suffix)) != record[name+'_sha256']:
                raise RuntimeError(f'Reused artifact changed: {path}/{name}')
    template = read(previous/'final/func/sender/lr_0.001_seed_0/job.json')
    template.update(source_sha256=sources(), memory_fraction=profile['memory_fraction'])
    protocol = dict(version=1, template=template, previous=str(previous),
        specification_sha256=runner.sha256(runner.ROOT/'paper_materials/FOLLOW_UP_EXPERIMENTS.md'),
        audit_sha256=runner.sha256(root/'baseline_audit.json'),
        profile_sha256=runner.sha256(root/'memory_profile.json'),
        mass=dict(seeds=[0,1,2], tasks=['func','struct'], cells=['A','B','C','D'],
                  learning_rates={'func':.001,'struct':.0003}),
        shared_gine=dict(seeds=list(range(5)), width=234, hidden=540, steps=8,
                         tuning_seed=42, tuning_epochs=80, learning_rates=[.0003,.001,.003],
                         shared='GINEConv including epsilon; separate per-step BatchNorm',
                         selection='maximum best validation AP, lower learning rate breaks ties'),
        sensitivity=dict(seeds=[0,1,2], reaction_dropout=[0.,.1], learning_rates=[.001,.0003],
                         declaration='Post-hoc sensitivity analysis; report all four cells'),
        test_policy='Each complete factorial group sealed before new test inference; GINE LR selection locked first',
        uncertainty='Paired Student t 95% intervals across seeds, fixed dataset split, no multiplicity adjustment')
    immutable(root/'protocol.json', protocol)
    return protocol


def matrices(root, previous, protocol):
    reused = reused_paths(previous)
    groups = {'mass_func': {}, 'mass_struct': {}, 'shared_gine_func': {}, 'sensitivity_struct': {}}
    mass, tune, sensitivity, gine = [], [], [], []

    def job(path, task, mode, seed, lr, phase='final', **model_options):
        value = copy.deepcopy(protocol['template'])
        value.update(task=task, seed=seed, lr=lr, phase=phase,
                     epochs=80 if phase == 'tune' else 250, protocol_sha256=runner.digest(protocol))
        value['model'].update(mode=mode, width=235 if mode=='sender' else 234,
                              outputs=10 if task=='func' else 11,
                              readout='mean' if task=='func' else 'size_scaled', **model_options)
        immutable(path/'job.json', value)
        return path

    for task in ('func','struct'):
        for cell in 'ABC':
            paths = [job(root/'mass'/task/cell/f'seed_{seed}', task, 'sender', seed,
                         protocol['mass']['learning_rates'][task],
                         fusion='actual' if cell=='C' else 'uniform',
                         pooling='mass' if cell=='B' else 'uniform') for seed in range(3)]
            groups['mass_'+task][cell] = paths
            mass.extend(paths)
        groups['mass_'+task]['D'] = reused[f'mass/{task}/D']
    for lr in (.0003,.001,.003):
        tune.append(job(root/'shared_gine/tune'/f'lr_{lr:g}', 'func', 'shared_gine', 42, lr,
                        phase='tune', dropout=0., shared_gine_hidden=540))
    groups['shared_gine_func']['sender_rwse'] = reused['shared_gine/func/sender_rwse']
    for dropout, lr in ((0.,.001),(0.,.0003),(.1,.001),(.1,.0003)):
        name = f'drop{dropout:g}_lr{lr:g}'
        if dropout==0 and lr==.001:
            paths = reused['sensitivity/struct/drop0_lr0.001']
        else:
            paths = [job(root/'sensitivity'/name/f'seed_{seed}', 'struct','sender_rwse',seed,lr,
                         reaction_dropout=dropout) for seed in range(3)]
            sensitivity.extend(paths)
        groups['sensitivity_struct'][name] = paths
    if all((p/'complete.json').exists() for p in tune):
        trials = [dict(lr=read(p/'job.json')['lr'], validation=runner.verify_complete(p,read(p/'job.json'))['best']['validation'],
                       complete_sha256=runner.sha256(p/'complete.json')) for p in tune]
        chosen = sorted(trials,key=lambda r:(-r['validation'],r['lr']))[0]['lr']
        immutable(root/'selection.json',dict(lr=chosen,trials=trials))
        gine = [job(root/'shared_gine/final'/f'seed_{seed}','func','shared_gine',seed,chosen,
                    dropout=0., shared_gine_hidden=540) for seed in range(5)]
        groups['shared_gine_func']['shared_gine'] = gine
    # Interleave validation-only tuning with the highest-priority factorial runs.
    queue = mass[:2]+tune[:1]+mass[2:4]+tune[1:2]+mass[4:6]+tune[2:]+mass[6:]+gine+sensitivity
    return groups, queue


def available_gpus(gpus, busy, min_free, max_util):
    output = subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.free',
                                      '--format=csv,noheader,nounits'],text=True)
    rows = [tuple(int(x.strip()) for x in line.split(',')) for line in output.splitlines()]
    return [i for i,u,m in sorted(rows,key=lambda r:(r[1],-r[2]))
            if i in gpus and i not in busy and m >= min_free and u <= max_util]


def execute(args, protocol):
    root, previous = args.output, args.previous
    running, failures, retries, cooldown = {}, {}, {}, {}
    try:
        while True:
            for gpu, (process, log, path, phase, seal) in list(running.items()):
                code = process.poll()
                if code is None: continue
                log.close(); del running[gpu]
                if code:
                    key = f'{phase}:{path}'
                    retries[key] = retries.get(key,0)+1
                    tail = (path/f'{phase}.log').read_text()[-5000:]
                    if 'out of memory' in tail.lower() and retries[key] <= 3:
                        cooldown[key] = time.time()+120
                        print(f'RETRY after CUDA OOM {key}',flush=True)
                    else:
                        failures[key] = dict(returncode=code, log=str(path/f'{phase}.log'))
                        print(f'FAILED {key}: {code}',flush=True)
                else:
                    print(f'DONE GPU {gpu} {phase} {path}',flush=True)
            groups, train_paths = matrices(root,previous,protocol)
            active = {(p,phase) for _,_,p,phase,_ in running.values()}
            pending = []
            # Seal all conditions and seeds together, including audited archived runs.
            if (root/'selection.json').exists():
                for group, conditions in groups.items():
                    if group=='shared_gine_func' and 'shared_gine' not in conditions: continue
                    paths = [p for ps in conditions.values() for p in ps]
                    if not all((p/'complete.json').exists() and (p,'train') not in active for p in paths): continue
                    seal = root/'seals'/f'{group}.json'
                    for p in paths: runner.verify_complete(p,read(p/'job.json'))
                    immutable(seal,dict(protocol_sha256=runner.digest(protocol),
                        selection_sha256=runner.sha256(root/'selection.json'),
                        runs={str(p):runner.sha256(p/'complete.json') for p in paths}))
                    for p in paths:
                        if p.is_relative_to(root) and not (p/'test.json').exists(): pending.append((p,'test',seal))
                    if all((p/'test.json').exists() for p in paths):
                        from .report import summarize
                        if not (root/'reports'/group/'summary.json').exists():
                            summarize(root,group,conditions,protocol)
            pending += [(p,'train',None) for p in train_paths if not (p/'complete.json').exists()]
            pending = [(p,phase,seal) for p,phase,seal in pending
                       if (p,phase) not in active and f'{phase}:{p}' not in failures
                       and cooldown.get(f'{phase}:{p}',0) < time.time()]
            for gpu in available_gpus(args.gpus,running,args.min_free_mib,args.max_util):
                if not pending or len(running)>=args.max_workers: break
                p,phase,seal = pending.pop(0)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1',
                           OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2', CUBLAS_WORKSPACE_CONFIG=':4096:8')
                command = [sys.executable,'-m','followup500.worker',phase,'--run',str(p),'--device','cuda:0']
                if seal: command += ['--seal',str(seal)]
                log = (p/f'{phase}.log').open('a')
                process = subprocess.Popen(command,cwd=runner.ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                running[gpu] = process,log,p,phase,seal
                print(f'START GPU {gpu} PID {process.pid} {phase} {p}',flush=True)
            complete_groups = [g for g in groups if (root/'reports'/g/'summary.json').exists()]
            status = 'complete' if len(complete_groups)==4 else ('failed' if failures and not running and not pending else 'running')
            runner.json_save(root/'progress.json',dict(status=status, updated_unix=time.time(),
                training_complete=sum((p/'complete.json').exists() for p in train_paths), training_total=35,
                registered_training=len(train_paths), complete_groups=complete_groups, failures=failures,
                running=[dict(gpu=gpu,pid=proc.pid,run=str(p),phase=phase,
                              progress=read(p/'progress.json') if (p/'progress.json').exists() else None)
                         for gpu,(proc,_,p,phase,_) in running.items()]))
            if status in ('complete','failed'):
                if status=='complete':
                    (root/'REPORT.md').write_text('# 补充实验结果\n\n32 次正式训练、3 次验证集筛选已完成，测试与配对分析见：\n\n'+
                        '\n'.join(f'- [{g}](reports/{g}/REPORT.md)' for g in complete_groups)+'\n')
                return
            time.sleep(5)
    finally:
        for proc,log,_,_,_ in running.values():
            proc.terminate(); proc.wait(); log.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=Path('runs_local/followup500_20261204'))
    parser.add_argument('--previous',type=Path,default=Path('runs_local/scale500_fast'))
    parser.add_argument('--gpus',type=int,nargs='+',default=list(range(8)))
    parser.add_argument('--max-workers',type=int,default=3)
    parser.add_argument('--min-free-mib',type=int,default=4096)
    parser.add_argument('--max-util',type=int,default=90)
    parser.add_argument('--register-only',action='store_true')
    args = parser.parse_args()
    args.output=args.output.resolve(); args.previous=args.previous.resolve()
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=register(args.output,args.previous)
        matrices(args.output,args.previous,protocol)
        if not args.register_only: execute(args,protocol)


if __name__=='__main__': main()
