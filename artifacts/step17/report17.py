"""Verify individual cells, align comparisons by seed and render the three HAR tables."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, stdev

from matrix import JOBS, METHODS, SEEDS, CORE, NEW, REUSE, SHA
from verify17 import (ROOT, DETECTORS, PROTOCOL, analyze, verify_inputs, read, check,
                      csv_out, digest, ENV)

FIELDS = {
    'static':['r40_all'],
    'abrupt':['r21_25_shift','r21_40_shift','r40_shift','r40_control','r40_all'],
    'gradual':['r16_25_all','r16_25_shift','r40_shift','r40_control','r40_all']
}
DISPLAY = dict(zip(METHODS,['HeteroFL','FedRolex','MSCFL','SubFLOT','Clustered-Prefix','ClusFLOT-Unified']))


def validate_matched(checks):
    """All checks limited to available pairs for partial progress."""
    matched={}
    for key,data in checks.items():
        scenario,seed,method=JOBS[key]
        for field,fingerprint in data.items():
            if fingerprint is None:continue
            group=''
            if field=='protocol':
                pass
            elif field in ('r1_15','r1_20'):
                if field=='r1_20' and scenario=='gradual':continue
                group=f'{seed}:{method}'
            elif field=='r1_post':
                group=f'{seed}:'+('sar' if method in (*CORE,'SubFLOT') else 'ce')
            else:
                group=str(seed)
            label=f'{field}/{group}'
            check(matched.setdefault(label,fingerprint)==fingerprint,
                  f'{key}: {label} mismatch vs a paired run')
    return matched


def replay_all(results,partial=False):
    audit=verify_inputs(results)
    stats={}
    curves=[]
    checks={}
    for key in JOBS:
        if partial and not (results/key/'summary.json').is_file():continue
        try:
            stats[key],series,checks[key]=analyze(key,results,audit)
        except Exception as e:
            raise RuntimeError(f'{key}: {e}') from e
        curves.extend(series)
    matched=validate_matched(checks)
    initials=set(v['initial'] for v in checks.values())
    if not partial:
        check(len(initials)==3,'three distinct seed initializations required')
        check(len(curves)==1680 and len(stats)==42,'unbalanced')
        check(sum(s['source']=='step16' for s in stats.values())==2,'reuse')
        check(len({v['prefix'] for v in checks.values() if v['prefix'] is not None})==3,'prefix check')
    config=read(results/'abrupt-42-Clustered-Prefix'/'config.json')
    proof=dict(arms=len(stats),client_rounds=len(curves)*30,rounds=len(curves),
               hardware=ENV,shared={k:config[k] for k in PROTOCOL},clean_split_sha256=SHA,
               pooled_checks=matched,cell_checks=checks,source_receipts={
                   f:digest(results/f) for f in ('worker_audit.json','step17_worker.json','reused_files.json')})
    return stats,curves,proof


def summarize(stats):
    rows={name:[] for name in SEEDS}
    for name,seeds in SEEDS.items():
        for method in METHODS:
            cells=[stats[f'{name}-{seed}-{method}'] for seed in seeds]
            values=dict(method=method)
            for field in FIELDS[name]+(['server_s','emd'] if name=='abrupt' else []):
                seq=[x[field] for x in cells]
                values[field+'_mean']=mean(seq)
                if len(seq)>1:values[field+'_sd']=stdev(seq)
            if name=='static':
                for seed,cell in zip(seeds,cells):
                    baseline=stats[f'static-{seed}-MSCFL']['r40_all']
                    values[f'vs_mscfl_{seed}_pp']=100*(cell['r40_all']-baseline)
            if name=='abrupt':
                values['emd_all_seeds']=sum(c['emd'] for c in cells)
                for seed,c in zip(seeds,cells):values[f'emd_{seed}']=c['emd']
            for span in {'static':['static'],'abrupt':['before','control'],'gradual':[]}[name]:
                for suffix in ('alarms','eligible','moves'):
                    field=span+'_'+suffix
                    values[field]=sum(c[field] for c in cells) if method in DETECTORS else None
                values[span+'_rate']=(values[span+'_alarms']/values[span+'_eligible']
                                      if values[span+'_eligible'] else None)
            rows[name].append(values)
    return rows


def table(names,body):
    def line(vals):return '| '+' | '.join(str(v) for v in vals)+' |'
    return '\n'.join([line(names),line([':---']+['---:']*(len(names)-1)),*map(line,body)])


def score(row,factor):
    value=row[factor+'_mean']
    sd=row.get(factor+'_sd')
    if sd is None:return f'{value:.2%}'
    return f'{100*value:.2f} ± {100*sd:.2f}'


def rate(row,span):
    if row[span+'_alarms'] is None:return '—'
    return f"{row[span+'_alarms']}/{row[span+'_eligible']} ({row[span+'_rate']:.2%})"


def render(rows, proof):
    static=table(['方法','R40 全体（%）','相对 MSCFL 配对差值，42 / 43 / 44（百分点）','全程报警 / 机会','实际改簇人次'],
        [[DISPLAY[r['method']],score(r,'r40_all'),
          ' / '.join(f"{r[f'vs_mscfl_{seed}_pp']:+.2f}" for seed in SEEDS['static']),
          rate(r,'static'),r['static_moves'] if r['static_moves'] is not None else '—']
         for r in rows['static']])
    abrupt=table(['方法','R21–25 漂移','R21–40 漂移','R40 漂移','R40 对照','R40 全体'],
        [[DISPLAY[r['method']],*[score(r,f) for f in FIELDS['abrupt']]] for r in rows['abrupt']])
    events=table(['方法','R1–20 全体报警 / 机会','R21–40 对照报警 / 机会',
                  '每次运行 EMD，42 / 43 / 44','三次合计 EMD','服务端秒/轮'],
        [[DISPLAY[r['method']],rate(r,'before'),rate(r,'control'),
          ' / '.join(str(r[f'emd_{seed}']) for seed in SEEDS['abrupt']),r['emd_all_seeds'],
          f"{r['server_s_mean']:.4f} ± {r['server_s_sd']:.4f}"] for r in rows['abrupt']])
    gradual=table(['方法','R16–25 全体均值','R16–25 漂移组均值','R40 漂移','R40 对照','R40 全体'],
        [[DISPLAY[r['method']],*[score(r,f) for f in FIELDS['gradual']]] for r in rows['gradual']])
    comparison=[]
    for sc,field,desc in [('static','r40_all','静态 R40 全体'),('abrupt','r21_25_shift','突变 R21–25 漂移组'),
                          ('abrupt','r21_40_shift','突变 R21–40 漂移组'),('abrupt','r40_shift','突变 R40 漂移组'),
                          ('abrupt','r40_all','突变 R40 全体'),('gradual','r16_25_all','渐变 R16–25 全体'),
                          ('gradual','r16_25_shift','渐变 R16–25 漂移组'),('gradual','r40_shift','渐变 R40 漂移组')]:
        d={r['method']:r[field+'_mean'] for r in rows[sc]}
        comparison.append([desc,*[f'{100*(d[a]-d[b]):+.2f}' for a,b in
            [(CORE[0],'MSCFL'),(CORE[1],'MSCFL'),(CORE[1],CORE[0])]]])
    diff=table(['指标','Prefix − MSCFL','Unified − MSCFL','Unified − Prefix'],comparison)
    top=[]
    for sc,key,desc in [('static','r40_all','静态 R40 全体'),('abrupt','r21_40_shift','突变 R21–40 漂移组'),
                        ('gradual','r16_25_shift','渐变 R16–25 漂移组')]:
        best=max(rows[sc],key=lambda r:r[key+'_mean'])
        top.append(f"- {desc}最高为 **{best['method']}**，Post {best[key+'_mean']:.2%}。")
    return f"""# Step 17 · UCI-HAR 干净划分六法基准

{chr(10).join(top)}

全部 42 组在同一台 RTX 5060 Ti、PyTorch 2.9.1+cu128 下完成。40 组新训练，2 组按原始文件复用 Step 16。核验了 {proof['rounds']:,} 轮、{proof['client_rounds']:,} 条客户端记录。

## 1　静态基准

{static}

对每个 seed 单独计算方法与 MSCFL 的 R40 全体差，先用未舍入数字相减，再转为百分点。报警、机会和改簇人次合计 3 次运行。初始分簇不计作迁移，重聚类使用最大重叠匹配保持簇编号，统计真正换簇的客户端人次。

## 2　突变漂移

R21 起，三个原始标签偏移域各有 3 人切换到下一域，合计 9 人。训练与测试同步切换。以下是 Post 准确率，单位为 %。

{abrupt}

### 同一批突变实验的报警与开销

{events}

报警数和符合检测条件的机会数分别跨种子求和。三次合计 EMD 覆盖 120 轮。服务端先对每组 40 轮 dispatch + receive 取平均，包含首轮，排除客户端计算，再跨三种子统计。Step 16 复用组保留实际计时。

## 3　渐进漂移 · seed 42

{gradual}

轮次区间包含首尾。R16、18、20、22、24 起分别改变漂移组每人训练和测试窗口中约 20%、40%、60%、80%、100% 的标签，窗口集合逐级嵌套，R26–40 保持最终状态。每一轮的全体均值覆盖 30 人，漂移组均值覆盖固定 9 人。分组依据预先指定的干预名单，与算法是否报警无关。

## 4　核心方案配对比较

下列差值单位为百分点。正数代表前一方法的 Post 准确率更高。

{diff}

Prefix 与 Unified 共享首轮聚类、监测与迁移框架，匹配、聚合和检测残差的定义不同。与 MSCFL 的对照涉及多项实现差异，不能把总差距单独归因于方向迁移。三种子离散度只反映初始化与训练顺序变化。渐进漂移为单种子结果。

## 5　可复核的统一协议

- [清单](har_split_clean.json) SHA-256 为 `{SHA}`。30 名受试者分别作为客户端，7,954 个训练窗、1,985 个测试窗、360 个间隔窗。双向共享半窗和整窗重复均为 0。按官方文件中每人的活动顺序切块，数据没有独立录制段编号。该检查不保证会话独立。
- 使用 HARCNN，Adam 学习率 0.002，batch 64，本地 3 个 epoch，每轮 30 人全参与。受试者划分、剪枝率、域与漂移名单固定。模型初始化和批次顺序随 seed 改变。剪枝率 0、0.25、0.50、0.75 分别分配 8、8、7、7 人。
- R1 六法共用相同模型的固定前缀。HeteroFL 保持固定切片，FedRolex 从下一轮开始滚动。二者按样本量对可用坐标聚合。MSCFL 在 R1 聚合固定前缀，R2 起完整下发，1 个 epoch 全宽预训练，L1 结构化剪枝后训练 2 个 epoch。R2 用第一批真实掩码做 HC，避免按初始化前缀分簇。R3 产生第一组汉明距离，R4 起在当前值超过前值的 1.1 倍时报警。
- SubFLOT 首轮省略下行 OT，保留首轮上行 OT，R2–40 每轮独立求解下行与上行。SubFLOT、Prefix、Unified 的代理融合 α 为 0.5、SAR λ 为 1.0。HeteroFL、FedRolex、MSCFL 沿用各自的更新规则，不附加 SAR 或代理融合。
- Prefix 和 Unified 沿用 Step 16 的 Embedding C、Ward、簇均值方向与三层余弦。Prefix 按固定前缀映射，Unified 使用 OT 单射和坐标稀疏聚合。历史满 5 轮且冷却年龄至少 3 时才计检测机会，触发后清空历史。只对具有检测器的算法统计报警和改簇。表中横线表示机制不适用。
- 准确率取每人本地训练后测试正确率的等权平均，再对区间轮次取平均。静态与突变表使用 42、43、44 的均值和样本标准差（分母为 2），单次运行的原始结果保留在 CSV。

[逐种子表](per_run.csv) · [逐轮表](rounds.csv) · [完整 JSON](summary.json) · [一致性核验](integrity.json) · [渐变各阶段样本量](gradual_counts.csv) · [复现说明](README.md)
"""


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=ROOT/'results')
    p.add_argument('--out',type=Path,default=ROOT)
    p.add_argument('--partial',action='store_true')
    args=p.parse_args()
    stats,curves,proof=replay_all(args.results,args.partial)
    print('Validated:',len(stats),'cells;',len(curves),'rounds;',len(curves)*30,'client records.')
    if args.partial:
        print(Counter(s['scenario'] for s in stats.values()))
        return
    rows=summarize(stats)
    args.out.mkdir(parents=True,exist_ok=True)
    for k,data in rows.items():csv_out(args.out/(k+'.csv'),data)
    csv_out(args.out/'per_run.csv',list(stats.values()))
    csv_out(args.out/'rounds.csv',curves)
    for name,data in [('summary',dict(tables=rows,by_key=stats)),('integrity',proof)]:
        (args.out/(name+'.json')).write_bytes((json.dumps(data,indent=2,allow_nan=False)+'\n').encode())
    (args.out/'report.md').write_bytes(render(rows,proof).encode())


if __name__=='__main__':
    main()
