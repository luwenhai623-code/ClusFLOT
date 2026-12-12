"""Step 24C. Count clusters, score outcomes, and audit exact Eq. (15) costs.

Majority purity is an offline label statistic. Unequal K does not require an
arbitrary one-to-one map onto domains. No labels affect the replayed decisions.
"""
from __future__ import annotations

import json
from math import ceil
from pathlib import Path
from statistics import mean

if __package__:
    from .table24b import (DS,METHODS,REPS,centre,check,counts,delta_key,diff,fmt,
                           rate,select,summaries,trajectory,triplet,write)
else:
    from table24b import (DS,METHODS,REPS,centre,check,counts,delta_key,diff,fmt,
                          rate,select,summaries,trajectory,triplet,write)

ARMS={2:'k2',3:'base',4:'k4'}


def shape(people,k):
    """All k labels retained, including empty clusters."""
    table=[[0,0,0] for _ in range(k)]
    for p in people.values():
        check(p['dst'] in range(k) and p['domain'] in range(3),'purity coordinate')
        table[p['dst']][p['domain']]+=1
    sizes=list(map(sum,table))
    majority=sum(max(row) for row in table)
    return dict(sizes=sizes,empty=sizes.count(0),majority=majority,
                purity_pct=rate(majority,len(people)),domains=table)


def solves(h,n_ot,k,a,b,rounds=40,period=5):
    """A = OT-active alerts. B = OT-active alerts coincident with a refresh."""
    check(0<=b<=a<=n_ot*rounds and b<=n_ot*ceil(rounds/period),'OT alarm counts')
    return h*(n_ot*ceil(rounds/period)+k*a-b)


def audit_schedule(series,metrics,ds,m,k):
    """Recount alarm and refresh overlap from observed logs at both timescales."""
    n=30 if m=='clusflot' else 0
    h=2 if ds=='har' else 4
    panel=[]
    for t in range(1,41):
        people=series[t]
        schedule=(t-1)%5==0
        ot=[p for p in people.values() if p['ot']]
        check(len(ot)==n and all(p['scheduled']==schedule for p in people.values()),'OT roster')
        a=sum(p['alarm'] for p in ot)
        b=sum(p['scheduled'] and p['alarm'] for p in ot)
        budget=h*(n*int(schedule)+k*a-b)
        measured=metrics[t]['emd']
        check(measured==budget==sum(p['emd'] for p in people.values()),f'Eq. (15) R{t}')
        state=shape(people,k)
        check(state['sizes']==metrics[t]['sizes'],f'occupancy R{t}')
        panel.append(dict(round=t,scheduled=schedule,H=h,N_OT=n,A=a,B=b,
                          actual_emd=measured,predicted_emd=budget,diff=measured-budget,
                          cluster_sizes=json.dumps(state['sizes'],separators=(',',':')),
                          empty_clusters=state['empty'],domain_purity_pct=state['purity_pct'],
                          server_s=metrics[t]['server_s']))
    a,b,measured=(counts(panel,key) for key in ('A','B','actual_emd'))
    expected=solves(h,n,k,a,b)
    check(expected==measured,'Eq. (15) whole trajectory')
    return dict(H=h,N_OT=n,T=40,P=5,A=a,B=b,actual_emd=measured,predicted_emd=expected,
                diff=measured-expected),panel


def _detector(series):
    out={}
    for title,rho in [('all',None),('rho0',False),('rho_gt0',True)]:
        group=[p for p in series[21].values() if p['shift'] and
               (rho is None or (p['rho']>0)==rho)]
        hits=sum(p['alarm'] for p in group)
        out.update({f'r21_{title}_hits':hits,f'r21_{title}_shift_n':len(group),
                    f'r21_{title}_eligible':sum(p['eligible'] for p in group),
                    f'r21_{title}_tpr_pct':rate(hits,len(group))})
    before=[p for t in range(1,21) for p in series[t].values()]
    controls=[p for t in range(21,41) for p in series[t].values() if not p['shift']]
    for name,group in [('r1_20',before),('r21_40_control',controls),('non_drift',before+controls)]:
        den=sum(p['eligible'] for p in group)
        alarms=sum(p['alarm'] for p in group)
        out.update({name+'_alarms':alarms,name+'_eligible':den,name+'_fpr_pct':rate(alarms,den)})
    tail=[p for t in range(22,41) for p in series[t].values() if not p['shift']]
    out.update(r22_control_alarms=sum(p['alarm'] for p in series[22].values() if not p['shift']),
               r22_40_control_alarms=sum(p['alarm'] for p in tail),
               r22_40_control_moves=sum(p['move'] for p in tail))
    return out


def measure(series,metrics,ds,m,k):
    receipt,panel=audit_schedule(series,metrics,ds,m,k)
    out={f'r40_{group}_{side}_pct':metrics[40][group+'_'+side]
         for group in ('all','shift','control') for side in ('pre','post')}
    out['r21_40_shift_post_pct']=mean(metrics[t]['shift_post'] for t in range(21,41))
    for side in ('pre','post'):
        out[f'r40_all_{side}_ce']=mean(p[side+'_ce'] for p in series[40].values())
    out.update(_detector(series))
    for t in (2,40):
        out[f'empty_clusters_r{t}']=panel[t-1]['empty_clusters']
    state=shape(series[40],k)
    out.update(r40_majority_n=state['majority'],r40_purity_pct=state['purity_pct'],
               empty_cluster_rounds=counts(panel,'empty_clusters'),
               empty_cluster_rate_pct=rate(counts(panel,'empty_clusters'),40*k),
               rounds_with_empty=sum(p['empty_clusters']>0 for p in panel))
    times=[q['server_s'] for q in panel[1:]]
    out.update(**receipt,r2_40_server_mean_s=mean(times),r2_40_server_peak_s=max(times))
    arrays=dict(cluster_sizes_r2=panel[1]['cluster_sizes'],cluster_sizes_r40=panel[-1]['cluster_sizes'],
                r40_domain_counts=json.dumps(state['domains'],separators=(',',':')))
    return out,arrays,panel,receipt


def _pooled(rows):
    out=[]
    names=[('r21_'+k,f'r21_{k}_hits',f'r21_{k}_shift_n') for k in ('all','rho0','rho_gt0')]
    names.extend((k,k+'_alarms',k+'_eligible') for k in ('r1_20','r21_40_control','non_drift'))
    for ds in DS.values():
        for m in METHODS.values():
            for k in ARMS:
                g=select(rows,dataset=ds,method=m,K=k)
                check(len(g)==3,'K panel')
                x=dict(dataset=ds,method=m,K=k)
                for field,num,den in names:
                    a,b=counts(g,num),counts(g,den)
                    x.update({num:a,den:b,field+'_pooled_pct':rate(a,b)})
                x.update(r22_control_alarms=counts(g,'r22_control_alarms'),
                         r22_40_control_moves=counts(g,'r22_40_control_moves'),
                         empty_cluster_rounds=counts(g,'empty_cluster_rounds'),
                         cluster_rounds=120*k,
                         empty_cluster_rate_pct=rate(counts(g,'empty_cluster_rounds'),120*k))
                out.append(x)
    return out


def _report(rows,paired,pooled):
    lines=['## 24C　簇数误设压力测试','',
           '先固定同一重复的权重、划分、剪枝率、漂移名单和 R1 上传，'
           '只在首轮前把簇数设为 2 或 4，K=3 复用原方向法。'
           '所有准确率按客户端宏平均，以百分比表示。交叉熵先在每个客户端测试集求均值，'
           '再对 30 人等权平均。表内 ± 为三个重复的样本标准差。','',
           '| 数据 | 映射 | K | R40 全体 Pre / Post | 漂移 Pre / Post | 对照 Pre / Post | R21–40 漂移 Post | R40 交叉熵 Pre / Post |',
           '|---|---|---:|---|---|---|---|---|']
    for x in pooled:
        ds,m,k=x['dataset'],x['method'],x['K']
        g=select(rows,dataset=ds,method=m,K=k)
        cols=[centre(g,f'r40_{sub}_pre_pct')+' / '+centre(g,f'r40_{sub}_post_pct')
              for sub in ('all','shift','control')]
        cols.extend([centre(g,'r21_40_shift_post_pct'),
                     centre(g,'r40_all_pre_ce',digits=4)+' / '+centre(g,'r40_all_post_ce',digits=4)])
        lines.append(f'| {ds} | {m} | {k} | '+' | '.join(cols)+' |')
    lines+=['','<details><summary>逐次 Post 准确率与重复间变异</summary>','',
            '每格先列 rep0、rep1、rep2 的百分比，再列三个重复等权的均值 ± 样本标准差。','',
            '| 数据 | 映射 | K | R40 全体 | R40 漂移 | R21–40 漂移 | R40 对照 |',
            '|---|---|---:|---|---|---|---|']
    cols=('r40_all_post_pct','r40_shift_post_pct','r21_40_shift_post_pct','r40_control_post_pct')
    for x in pooled:
        ds,m,k=x['dataset'],x['method'],x['K']
        g=select(rows,dataset=ds,method=m,K=k)
        lines.append(f'| {ds} | {m} | {k} | '+' | '.join(triplet(g,f) for f in cols)+' |')
    lines+=['','</details>','','### 配对变化','',
            '差值方向为指定 K 减 3。每格按 rep0、rep1、rep2 列出百分点差，下一行是配对均值 ± 标准差。','',
            '| 数据 | 映射 | K | R40 全体 Post | R40 漂移 Post | R21–40 漂移 Post | R40 对照 Post |',
            '|---|---|---:|---|---|---|---|']
    for x in pooled:
        ds,m,k=x['dataset'],x['method'],x['K']
        if k==3:continue
        g=select(paired,dataset=ds,method=m,K=k)
        lines.append(f'| {ds} | {m} | {k} | '+' | '.join(triplet(g,delta_key(f),True) for f in cols)+' |')
    lines+=['','### 检测与控制组','',
            '按三个重复的人次合计。首轮命中以该档全部漂移客户为分母，'
            '误报以达到窗口长度和冷却条件的非漂移观测为分母。'
            '漂移前统计 R1–20 全员，漂移后统计 R21–40 未漂移的 21 人。'
            '无分母时以 “—” 表示。','',
            '| 数据 | 映射 | K | R21 命中 ρ=0 | R21 命中 ρ>0 | 漂移前误报 | 漂移后对照误报 | R22 对照报警 | R22–40 对照迁出 |',
            '|---|---|---:|---|---|---|---|---:|---:|']
    for x in pooled:
        def cell(num,den):
            frac=rate(x[num],x[den])
            return f"{x[num]}/{x[den]}（{fmt(frac)}%）" if frac is not None else '—'
        columns=[cell('r21_'+field+'_hits','r21_'+field+'_shift_n') for field in ('rho0','rho_gt0')]
        columns.extend(cell(field+'_alarms',field+'_eligible') for field in ('r1_20','r21_40_control'))
        lines.append(f"| {x['dataset']} | {x['method']} | {x['K']} | "+' | '.join(columns)+
                     f" | {x['r22_control_alarms']} | {x['r22_40_control_moves']} |")
    lines+=['','### 簇规模、空簇与服务器成本','',
            '簇规模在当轮聚合后按簇编号记录，空簇计为零。每格从上到下依次为 rep0、rep1、rep2。'
            '空簇率以三次重复的 120K 个簇轮为分母。R40 纯度为各簇当前主域人数之和除以 30，'
            '无需强制簇和域一一对应。较多的簇也可能机械性提高纯度。','',
            '| 数据 | 映射 | K | R2 各簇人数 | R40 各簇人数 | 空簇轮 / 总簇轮 | R40 纯度 % |',
            '|---|---|---:|---|---|---|---|']
    for x in pooled:
        ds,m,k=x['dataset'],x['method'],x['K']
        g=select(rows,dataset=ds,method=m,K=k)
        sizes=['<br>'.join(q['cluster_sizes_r'+t] for q in g) for t in ('2','40')]
        lines.append(f"| {ds} | {m} | {k} | {sizes[0]} | {sizes[1]} | "
                     f"{x['empty_cluster_rounds']}/{x['cluster_rounds']}（{fmt(x['empty_cluster_rate_pct'])}%） | "
                     f"{centre(g,'r40_purity_pct')} |")
    lines+=['','式 (15) 用 H × (N_OT × ⌈40/5⌉ + K × A − B) 计算总 EMD。'
            'H 为隐藏层数，A 计启用 OT 的客户报警次数，B 计其中与缓存刷新重合的次数。'
            'Prefix 的 N_OT、A、B 均为 0，方向检测和迁移仍正常运行。'
            '36 条轨迹、1,440 轮均已按逐次 POT 调用数核对，差值均为零。'
            '服务器时间为 dispatch 与 receive 之和，列出每次重复取 R2–40 均值或峰值后的三次汇总。','',
            '| 数据 | 映射 | K | 实测总 EMD（逐次） | 理论总 EMD（逐次） | 实测均值 ± 标准差 | R2–40 秒/轮 | 峰值秒 |',
            '|---|---|---:|---|---|---:|---:|---:|']
    for x in pooled:
        ds,m,k=x['dataset'],x['method'],x['K']
        g=select(rows,dataset=ds,method=m,K=k)
        vals=[' / '.join(str(q[field]) for q in g) for field in ('actual_emd','predicted_emd')]
        lines.append(f"| {ds} | {m} | {k} | {vals[0]} | {vals[1]} | {centre(g,'actual_emd')} | "
                     f"{centre(g,'r2_40_server_mean_s',digits=4)} | {centre(g,'r2_40_server_peak_s',digits=4)} |")
    lines+=['','[逐次结果](tables/k_misspec.csv) · [汇总统计](tables/k_misspec_summary.csv) · '
            '[配对差值](tables/k_misspec_paired.csv) · [配对汇总](tables/k_misspec_paired_summary.csv) · '
            '[逐轮计数](tables/k_misspec_rounds.csv) · '
            '[报警与空簇分母](tables/k_misspec_pooled.csv)']
    return '\n'.join(lines)


def analyze(root:Path,out:Path):
    root,out=Path(root),Path(out)
    rows,pairs,rounds=[],[],[]
    audit,checks={},{}
    for ds in DS:
        for m in METHODS:
            for r in REPS:
                info=dict(dataset=DS[ds],method=METHODS[m],rep=r,seed=r+42)
                observations,inputs={},{}
                for k,rule in ARMS.items():
                    key=f'{ds}-r{r}-{m}-{rule}'
                    series,metrics,record=trajectory(root,ds,m,r,rule,k)
                    fp=record['fingerprints']
                    for field in ('lock_sha256','initial_model_sha256','r1_uploads_sha256','r1_embedding_inputs_sha256'):
                        check(inputs.setdefault(field,fp[field])==fp[field],key+' common '+field)
                    data,arrays,per_round,receipt=measure(series,metrics,ds,m,k)
                    observations[k]=data
                    rows.append(dict(**info,K=k,run=key,**arrays,**data))
                    rounds.extend(dict(**info,K=k,**item) for item in per_round)
                    checks[key]=dict(K=k,**receipt)
                    audit[key]=record
                keys=tuple(observations[3])
                for k in (2,4):
                    pairs.append(dict(**info,K=k,reference_K=3,contrast=f'K={k} - K=3',
                                      **diff(observations[k],observations[3],keys)))
    check((len(rows),len(pairs),len(rounds))==(36,24,1440),'24C coverage')
    summary=summaries(rows,['dataset','method','K'],keys)
    deltas=summaries(pairs,['dataset','method','K','contrast'],[delta_key(k) for k in keys])
    pooled=_pooled(rows)
    for suffix,items in [('',rows),('_summary',summary),('_paired',pairs),('_paired_summary',deltas),
                         ('_pooled',pooled),('_rounds',rounds)]:
        write(out/f'k_misspec{suffix}.csv',items)
    return _report(rows,pairs,pooled),dict(passed=True,trajectories=36,new=24,paired_rows=24,
             participant_rounds=36*40*30,common_initial_weights_uploads_and_embeddings=True,
             emd_checks=checks,all_emd_diffs_zero=True,checked_rounds=1440,runs=audit)
