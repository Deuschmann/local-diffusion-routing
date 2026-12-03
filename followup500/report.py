"""All prespecified cells and paired effects; positive differences favor improvement."""
import json
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t

from scale500 import runner


def stats(values):
    avg, sd = mean(values), stdev(values)
    half = float(t.ppf(.975,len(values)-1))*sd/len(values)**.5
    return dict(values=values,mean=avg,sample_std=sd,t95_interval=[avg-half,avg+half])


def summarize(root, group, conditions, protocol):
    task = 'struct' if group.endswith('struct') else 'func'
    rows, results = {}, {}
    for name, paths in conditions.items():
        rows[name]=[]
        for path in paths:
            job=json.loads((path/'job.json').read_text())
            result=json.loads((path/'test.json').read_text())
            lock=runner.verify_complete(path,job)
            if result['best_sha256'] != lock['best_sha256'] or result['predictions_sha256'] != runner.sha256(path/'predictions.pt'):
                raise RuntimeError(f'Test provenance mismatch: {path}')
            if path.is_relative_to(root) and result['seal_sha256'] != runner.sha256(root/'seals'/f'{group}.json'):
                raise RuntimeError(f'Test seal mismatch: {path}')
            rows[name].append(dict(seed=job['seed'], run=str(path), lr=job['lr'],
                parameters=lock['parameters'], effective_dropout=job['model'].get('reaction_dropout',0.),
                dropout_location='reaction MLP output before residual addition' if job['model'].get('reaction_dropout',0.) else 'none',
                best_epoch=lock['best']['epoch'], best_validation=lock['best']['validation'],
                official_test=result['official_test'], test_without_exact_seen=result['test_without_exact_seen'],
                seconds=sum(row['seconds'] for row in lock['history']), peak_memory_bytes=lock['peak_memory_bytes'],
                reused=not path.is_relative_to(root), job_sha256=runner.sha256(path/'job.json'),
                complete_sha256=runner.sha256(path/'complete.json'), test_sha256=runner.sha256(path/'test.json')))
        rows[name].sort(key=lambda row:row['seed'])
        expected=list(range(5 if group=='shared_gine_func' else 3))
        if [r['seed'] for r in rows[name]] != expected: raise RuntimeError('Seed set mismatch')
        results[name]={metric:stats([r[metric] for r in rows[name]])
                       for metric in ('official_test','test_without_exact_seen')}
    if group.startswith('mass'):
        contrasts={'C-A':{'C':1,'A':-1},'D-B':{'D':1,'B':-1},'B-A':{'B':1,'A':-1},
                   'D-C':{'D':1,'C':-1},'interaction D-B-C+A':{'D':1,'B':-1,'C':-1,'A':1}}
    elif group=='shared_gine_func':
        contrasts={'sender_rwse - shared_gine':{'sender_rwse':1,'shared_gine':-1}}
    else:
        a,b,c,d='drop0_lr0.001','drop0_lr0.0003','drop0.1_lr0.001','drop0.1_lr0.0003'
        contrasts={'dropout at LR .001':{c:1,a:-1},'dropout at LR .0003':{d:1,b:-1},
                   'lower LR at dropout 0':{b:1,a:-1},'lower LR at dropout .1':{d:1,c:-1},
                   'interaction':{d:1,b:-1,c:-1,a:1}}
    paired={}
    for name,coefficients in contrasts.items():
        paired[name]={metric:stats([(1 if task=='func' else -1)*sum(coeff*rows[cell][i][metric]
                          for cell,coeff in coefficients.items()) for i in range(len(next(iter(rows.values()))))])
                      for metric in ('official_test','test_without_exact_seen')}
    out=root/'reports'/group
    summary=dict(status='complete',task=task,results=results,paired=paired,runs=rows,
                 positive_difference_means='improvement; struct uses negative MAE',
                 uncertainty=protocol['uncertainty'],protocol_sha256=runner.digest(protocol))
    lines=[f'# {group}', '', '主指标：官方测试 '+('宏 AP（越高越好）。' if task=='func' else 'MAE（越低越好）。'),
           '', '| 条件 | 参数 | 有效 Dropout | 测试均值 ± 样本标准差 |', '|---|---:|---:|---:|']
    for name,result in results.items():
        s=result['official_test']; first=rows[name][0]
        lines.append(f"| {name} | {first['parameters']} | {first['effective_dropout']:g} | {s['mean']:.6f} ± {s['sample_std']:.6f} |")
    lines += ['', '## 配对效应', '', '正值表示改善；回归以负 MAE 计算。区间反映同一数据划分上的种子不确定性，未做多重比较校正。',
              '', '| 对比 | 逐种子差值 | 平均差值 | 95% t 区间 |', '|---|---|---:|---|']
    for name,result in paired.items():
        s=result['official_test']; lo,hi=s['t95_interval']
        lines.append(f"| {name} | {', '.join(f'{v:.6f}' for v in s['values'])} | {s['mean']:.6f} | [{lo:.6f}, {hi:.6f}] |")
    lines += ['', '## 逐种子结果', '', '| 条件 | 种子 | LR | 最佳轮次 | 验证 | 官方测试 | 去重测试 | 训练小时 | 峰值 MiB | 复用 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for name,values in rows.items():
        for r in values:
            mem=r['peak_memory_bytes']/2**20 if r['peak_memory_bytes'] else 0
            lines.append(f"| {name} | {r['seed']} | {r['lr']:g} | {r['best_epoch']} | {r['best_validation']:.6f} | {r['official_test']:.6f} | {r['test_without_exact_seen']:.6f} | {r['seconds']/3600:.3f} | {mem:.1f} | {r['reused']} |")
    if group=='sensitivity_struct':
        lines += ['', '本组为已知原结果后提出的事后敏感性分析；所有预定条件并列报告，不按测试结果重新选择配置。']
    if group=='shared_gine_func':
        lines += ['', 'GINEConv 与 ε 在 8 步间共享，BatchNorm 逐步独立；GINE 使用均值池化，sender_rwse 使用质量池化。差值属于完整模型对照，不能单独归因于传播算子。']
    lines += ['', '完整数据与去重测试的配对区间见 [summary.json](summary.json)。', '']
    out.mkdir(parents=True,exist_ok=True)
    (out/'REPORT.md').write_text('\n'.join(lines))
    runner.json_save(out/'summary.json',summary)
