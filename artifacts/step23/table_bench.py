"""Audit the receive-only paired snapshot trials and compute timing statistics."""
from pathlib import Path
import csv
import json
from statistics import mean, median
from reference23 import sha, extract


def ensure(condition, what):
    if not condition:
        raise ValueError(what)


def dump(path, rows):
    with path.open('w', encoding='utf8', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def check_trials(trials,ds,r,alarms,r21_hash):
    ensure(len(trials)==22,'22 trial rows required')
    seen=set()
    hashes={True:set(),False:set()}
    for item in trials:
        idx,arm=item['trial'],item['scheduled']
        ensure(type(arm) is bool and 0<=idx<=10 and (idx,arm) not in seen,'trial IDs')
        seen.add((idx,arm))
        ensure(item['order']==int(arm==bool((r+idx)%2)), 'counterbalance')
        ensure(item['warmup']==(idx==0) and item['alarms']==alarms,'alarm or warmup')
        ensure(item['elapsed_ns']>0,'wall time')
        target=(4 if ds=='cifar' else 2)*(30+2*len(alarms) if arm else 3*len(alarms))
        ensure(item['actual_emd']==target,'refresh EMD')
        hashes[arm].add(item['terminal_sha256'])
    ensure(hashes[True]=={r21_hash} and len(hashes[False])==1,'snapshot output equality')


def summarize(ds,r,rows):
    arms={s:[t for t in rows if t['scheduled']==s and not t['warmup']] for s in [True,False]}
    d=dict(dataset=ds,rep=r,n_per_arm=len(arms[True]))
    for s,label in ((True,'on'),(False,'off')):
        secs=[t['elapsed_ns']*1.e-9 for t in arms[s]]
        d.update({label+'_median_s':median(secs),label+'_mean_s':mean(secs),
                  label+'_max_s':max(secs),label+'_emd':mean(t['actual_emd'] for t in arms[s])})
    d['on_minus_off_emd']=d['on_emd']-d['off_emd']
    d['on_minus_off_mean_s']=d['on_mean_s']-d['off_mean_s']
    return d


def analyze(root:Path,out:Path):
    frozen=root/'frozen'
    ref=extract(frozen)
    ensure(ref==json.loads((root/'reference23.json').read_bytes()),'reference receipt')
    table,summary,blocks=[],[],[]
    for ds in ['har','cifar']:
        raw=[]
        for r in range(3):
            key=f'{ds}-r{r}-clusflot-base'
            folder=root/f'results/bench-{ds}-r{r}'
            obj=json.loads((folder/'trials.json').read_bytes())
            cfg=obj['config']
            for field in ('environment','initial_model_sha256','lock_sha256','r20_state_sha256',
                          'r21_inputs_sha256','shared_clients_sha256','r21_clients_sha256'):
                ensure(cfg[field]==ref[key][field],key+' '+field)
            ensure(cfg['r22_witness_sha256']==ref[key]['r22_row_sha256'],'R22 witness')
            ensure(cfg['r21_state_sha256']==cfg['r21_replay_sha256'],'R21 replay')
            ensure(cfg['runner_sha256']==sha((root/'run23.py').read_bytes()),'worker source')
            people=json.loads((frozen/'results'/key/'clients.jsonl').read_bytes().splitlines()[20])['clients']
            ensure(obj['uploads']=={i:p['r21_upload_sha256'] for i,p in people.items()},key+' upload hashes')
            alarms=sorted(int(i) for i,p in people.items() if p['triggered'])
            check_trials(obj['trials'],ds,r,alarms,cfg['r21_state_sha256'])
            for t in obj['trials']:
                table.append(dict(dataset=ds,rep=r,**{**t,'alarms':'|'.join(map(str,alarms))},
                               elapsed_s=t['elapsed_ns']/1e9,packet_sha256=obj['packet_sha256'],
                               before_sha256=cfg['r20_state_sha256']))
            raw.extend(obj['trials'])
            summary.append(summarize(ds,r,obj['trials']))
        block=summary[-3:]
        blocks.append(dict(dataset=ds,n_replicates=3,n_per_arm_per_rep=10,
                           **{k:mean(b[k] for b in block) for k in block[0] if k not in ('dataset','rep','n_per_arm')}))
        summary.append(summarize(ds,'pooled',raw))
    dump(out/'snapshot_refresh_bench.csv',table)
    dump(out/'snapshot_refresh_bench_summary.csv',summary)
    dump(out/'snapshot_refresh_rep_means.csv',blocks)
    md=['### 固定 R21 快照的周期刷新开销','',
        '在同一台机器上交替切换刷新开关，固定 R20 终态、30 份 R21 上传、下发包、报警名单及迁移目的地。只计时 `finish_round`，复制、编译和哈希核对均在计时区间外。各开关预热一次，保留 10 次。表内耗时按中位数 / 均值 / 最大值列出，单位为毫秒。','',
        '|数据|重复|每臂 n|刷新开|刷新关|EMD 开 / 关|多求解次数|',
        '|---|---|---:|---:|---:|---:|---:|']
    for item in summary:
        def triplet(x):return ' / '.join(f'{1000*item[x+"_"+k+"_s"]:.2f}' for k in ('median','mean','max'))
        label='合并' if item['rep']=='pooled' else 'rep'+str(item['rep'])
        md.append(f"|{item['dataset'].upper()}|{label}|{item['n_per_arm']}|{triplet('on')}|{triplet('off')}|"
                  f"{item['on_emd']:.2f} / {item['off_emd']:.2f}|{item['on_minus_off_emd']:.2f}|")
    md+=['','若本轮 A 人报警，H 为隐藏层数，开启刷新求解 H(30 + 2A) 次，关闭求解 3HA 次，差值 H(30 − A)。'
         '合并行按 30 个计时值汇总，EMD 按次取均值。独立样本仍只有三个快照。'
         '另附[按快照等权平均](tables/snapshot_refresh_rep_means.csv)和[逐次纳秒记录](tables/snapshot_refresh_bench.csv)。']
    return '\n'.join(md),dict(passed=True,matched_snapshots=6,total_trials=132,retained=120,
                                identical_uploads_per_snapshot=30,block_means=blocks)
