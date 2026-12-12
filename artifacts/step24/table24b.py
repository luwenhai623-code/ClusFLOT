"""Step 24B. Offline fork audit, dual-denominator effects and paired comparisons.

The shared reader also audits Step 24C. Uses only the standard library.
Rules are replayed from observed scores, without access to domain labels.
Evaluation labels enter only the retrospective mapping and outcome statistics.
"""
from __future__ import annotations

import csv
from hashlib import sha256
from itertools import permutations
import json
import math
from pathlib import Path
from statistics import mean, pstdev, stdev


DS = {'har': 'HAR', 'cifar': 'CIFAR-10'}
METHODS = {'clusflot': 'Unified', 'prefix': 'Prefix'}
REPS = (0, 1, 2)
IDS = tuple(map(str, range(1, 31)))
MATCH = 'min_nonsrc_matched'
LABELS = {'base': 'Directional', 'swap': 'R21-Swap', MATCH: 'NonSrc-Matched'}
CONTRASTS = [('base', 'swap'), ('base', MATCH), ('swap', MATCH)]
INPUTS = ('r21_upload_sha256', 'triggered', 'threshold', 'cost', 'direction_cosine',
          'source_cluster', 'candidate_similarities', 'candidate_residuals')
TRAIN = ('pre','post','training')
HASHFIELDS = ('r20_state_sha256', 'r21_uploads_sha256', 'r21_movers_sha256', 'r21_alarms_sha256',
              'shared_clients_sha256', 'r21_inputs_sha256')
KERNEL = '36684fa68cbaefc7d4dbce3620c42db6493d1c35470fdd01a952ac39666f063f'
CLEAN = '634a02ad6637be1aa72c0980a21512c2099b9b92a85da31c5576791096656e46'


def check(ok, reason):
    if not ok:
        raise ValueError('24B/C '+reason)


def close(x, y, reason):
    check(math.isclose(float(x), float(y), rel_tol=1e-10, abs_tol=1e-11), reason)


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def fingerprint(obj):
    """Frozen run19.enc convention. Object keys for client IDs are JSON strings."""
    return sha256((json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()).hexdigest()


def write(p, rows):
    check(len(rows)>0, 'empty table '+p.name)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def rate(n, d):
    return 100*n/d if d else None


def delta_key(k):
    return k[:-4]+'_pp' if k.endswith('_pct') else k+'_diff'


def diff(a,b,keys):
    return {delta_key(k): a[k]-b[k] if a[k] is not None and b[k] is not None else None
            for k in keys}


def select(rows, **wanted):
    return [x for x in rows if all(x[k]==v for k,v in wanted.items())]


def stat(xs):
    vals=[v for v in xs if v is not None]
    return dict(n=len(vals), mean=mean(vals) if vals else None,
                std=stdev(vals) if len(vals)>1 else None,
                min=min(vals) if vals else None, max=max(vals) if vals else None)


def summaries(rows,group_fields,metrics):
    """One observation per replicate. Leave an undefined subgroup blank."""
    groups={}
    for row in rows:
        key=tuple(row[k] for k in group_fields)
        g=groups.setdefault(key,{})
        check(row['rep'] not in g,'duplicate replicate')
        g[row['rep']]=row
    out=[]
    for key,group in groups.items():
        check(set(group)==set(REPS),'missing paired run')
        for k in metrics:
            vals={'rep'+str(r):group[r][k] for r in REPS}
            entry=dict(zip(group_fields,key))
            entry.update(metric=k,**vals,**stat(vals.values()))
            out.append(entry)
    return out


def fmt(x, signed=False, digits=2):
    if x is None:return '—'
    return (f'{x:+.{digits}f}' if signed else f'{x:.{digits}f}')


def centre(xs,k,signed=False,digits=2):
    z=stat(x[k] for x in xs)
    if not z['n']:return '—'
    return fmt(z['mean'],signed,digits)+' ± '+fmt(z['std'],False,digits)


def triplet(xs,k,signed=False,digits=2):
    """Replicate values plus their sample mean and SD, in a single Markdown cell."""
    check([x['rep'] for x in xs]==list(REPS),'unexpected replicate order')
    values=' / '.join(fmt(x[k],signed,digits) for x in xs)
    return values+'<br>'+centre(xs,k,signed,digits)


def counts(xs, field):
    return sum(row[field] for row in xs)


def decision(rule,t,source,sims,residuals,k):
    # The true insertion order in the kernel is source then ascending alternatives.
    # JSON key sorting would otherwise silently change directional tie-breaking.
    candidates=set(map(str, range(k)))
    check(source in range(k) and set(sims)==set(residuals)==candidates and
          all(math.isfinite(x) for x in (*sims.values(),*residuals.values())), 'candidate panel')
    others=[j for j in range(k) if j!=source]
    direction=max([source,*others],key=lambda j:sims[str(j)])
    if rule in ('swap',MATCH) and t==21:
        if direction==source:return source
    elif not (rule==MATCH and t>21):
        return direction
    return min(others,key=lambda j:residuals[str(j)])


def _transition(p,t,rule,k,history,last,cluster,cfg,tag):
    src,dst=p['source_cluster'],p['cluster']
    check(src==cluster==p['score_cluster'] and dst in range(k),tag+' continuity')
    check(p['clock']=='participation' and p['clock_value']==t==p['participation'] and
          p['first_seen']==(t==1) and not p['late_join'],tag+' clock')
    check(p['score_kind']=='composite',tag+' score')
    close(p['cost'],.5*(p['transport_cost']+1.-p['direction_cosine']),tag+' detector')
    age=3 if not last else t-last-1
    check(p['migration_age']==age and p['reset_applied'] is (age==0),tag+' cooldown')
    close(p['dispatch_alpha'],.9 if age==0 else cfg['alpha'],tag+' alpha')
    if len(history)<5:
        check(p['threshold'] is None,tag+' premature detection')
    else:
        mu=mean(history)
        close(p['threshold'],mu+2*max(pstdev(history),.08*mu,1.e-6),tag+' threshold')
    eligible=len(history)==5 and age>=3
    alarm=eligible and p['cost']>p['threshold']
    check(p['eligible'] is eligible and p['triggered'] is alarm and p['proxy_reset_queued'] is alarm,
          tag+' alarm')
    check(p['migrated'] is (t>1 and src!=dst),tag+' migration')
    swap=(rule in ('swap',MATCH) and t==21) or (rule==MATCH and t>21)
    check(p['rule']==(MATCH if swap else 'direction'),tag+' rule')
    sims,res=p['candidate_similarities'],p['candidate_residuals']
    if alarm:
        check(dst==decision(rule,t,src,sims,res,k),tag+' routing')
    else:
        check(not sims and not res and (t==1 or dst==src),tag+' action without alarm')
    ot=cfg['arm']=='clusflot'
    refresh=(t-1)%5==0
    h=2 if cfg['dataset']=='har' else 4
    solves=h*(k if alarm else int(refresh)) if ot else 0
    check(p['ot_active'] is ot and p['scheduled'] is refresh and p['emd_solves']==solves,tag+' solves')
    return ([],t,dst) if alarm else ((history+[p['cost']])[-5:],last,dst)


def _client(p,i,t,cfg,size,tag):
    shifted=int(i) in cfg['shifted_subjects']
    domain=cfg['initial_label_offsets' if t<=20 else 'post_shift_label_offsets'][i]
    check(p['rho']==cfg['pruning_rates'][i] and p['label_offset']==domain and
          p['in_shift_group'] is shifted and p['shifted'] is (t>20 and shifted),tag+' assignment')
    train=p['training']
    n,m=size
    check(train['samples']==n and train['examples_seen']==3*n and
          train['steps']==3*math.ceil(n/cfg['batch_size']) and train['rho']==p['rho'] and
          train['migration_age']==p['migration_age'],tag+' client budget')
    gamma=min(1.,p['migration_age']/3)
    close(train['gamma_mig'],gamma,tag+' gate')
    close(train['sar_weight'],gamma*p['rho']*cfg['sar_lambda'],tag+' SAR')
    result=dict(src=p['source_cluster'],dst=p['cluster'],domain=domain,shift=shifted,
                alarm=p['triggered'],move=p['migrated'],eligible=p['eligible'],rho=p['rho'],
                ot=p['ot_active'],scheduled=p['scheduled'],emd=p['emd_solves'])
    for side in ('pre','post'):
        y=p[side]
        check(y['samples']==m and type(y['correct']) is int and 0<=y['correct']<=m and
              math.isfinite(y['loss']) and y['loss']>=0,tag+' test counts')
        close(y['accuracy'],y['correct']/m,tag+' test accuracy')
        result[side]=100*y['correct']/m
        result[side+'_ce']=y['loss']
    return result


def _protocol(root,cfg,ds,m,r,rule,tag):
    old=root/'frozen'
    f=old/'locks'/ds/f'rep{r}.json'
    lock=read(f)
    hw=read(old/'locks/cifar/worker.json')
    machine=dict(**hw['environment'],gpu_uuid_sha256=hw['gpu_uuid_sha256'])
    check(digest(old/'mechanism.py')==KERNEL,tag+' frozen source')
    vision=ds=='cifar'
    values=dict(dataset=ds,arm=m,method='clusflot',seed=42+r,rep=r,variant=rule,
                alpha=.7 if vision else .5,rounds=40,local_epochs=3,
                evaluation='test',scenario='feature-drift' if vision else 'drift',
                optimizer='sgd' if vision else 'adam',lr=.01 if vision else .002,
                batch_size=128 if vision else 64,drift_after=20,sar_lambda=.01 if vision else 0.,
                score='composite',center=True,q=1.,lock_sha256=digest(f),device='cuda')
    for key in ('pruning_rates','initial_label_offsets','post_shift_label_offsets','shifted_subjects'):
        values[key]=lock[key]
    check(set(lock['pruning_rates'])==set(IDS) and len(set(lock['shifted_subjects']))==9,tag+' cohort')
    check(all(cfg['environment'][field]==v for field,v in machine.items()),tag+' device')
    if vision:
        values.update(initial_model_sha256=lock['initial_model_sha256'])
        raw=f.with_suffix('.u8').read_bytes()
        check(len(raw)==60000 and sha256(raw).hexdigest()==lock['index_sha256'],tag+' ownership')
        sizes={i:(raw[:50000].count(int(i)),raw[50000:].count(int(i))) for i in IDS}
    else:
        manifest=old/'har_split_clean.json'
        check(digest(manifest)==CLEAN,tag+' split')
        values.update(manifest_sha256=CLEAN,validation_sha256=digest(old/'locks/har/validation.json'))
        sizes={i:(len(v['train_indices']),len(v['test_indices'])) for i,v in read(manifest)['clients'].items()}
    for field,v in values.items():
        check(cfg[field]==v,tag+' '+field)
    return sizes


def r21_proof(people):
    ids=lambda flag: sorted(int(i) for i,p in people.items() if p[flag])
    uploads={i:p['r21_upload_sha256'] for i,p in people.items()}
    check(all(len(v)==64 for v in uploads.values()),'R21 upload digest')
    return dict(r21_uploads_sha256=fingerprint(uploads),
                r21_movers_sha256=fingerprint(ids('migrated')),
                r21_alarms_sha256=fingerprint(ids('triggered')),
                r21_inputs_sha256=fingerprint({i:[p[k] for k in INPUTS] for i,p in people.items()}))


def _round_metrics(data):
    ans={}
    for group,flag in [('all',None),('shift',True),('control',False)]:
        vals=[p for p in data.values() if flag is None or p['shift']==flag]
        check(len(vals)==(30 if flag is None else 9 if flag else 21),'group denominator')
        for side in ('pre','post'):
            ans[group+'_'+side]=mean(p[side] for p in vals)
    return ans


def trajectory(root,ds,m,r,rule,k=3):
    """Read one strict run, recompute the event log and reconstruct evaluation from counts."""
    key=f'{ds}-r{r}-{m}-{rule}'
    old=rule in ('base',MATCH)
    folder=root/('reference' if old else 'results')/key
    cfg=read(folder/'config.json')
    summary=read(folder/'summary.json')
    files={name:digest(folder/name) for name in ('clients.jsonl','config.json','rounds.csv')}
    check(files==summary['files'],key+' summary hashes')
    files['summary.json']=digest(folder/'summary.json')
    if old:
        receipt=read(root/'source24.json')['files']
        check(all(receipt[f'reference/{key}/{f}']['sha256']==h for f,h in files.items()),key+' parent')
    else:
        expected=dict(cluster_count=k,step='24B' if rule=='swap' else '24C',
                      mode='strict-hw',policy='r21_nonsrc_then_dir' if rule=='swap' else 'base',
                      runner_sha256=digest(root/'run24.py'),intervention_sha256=digest(root/'mech24.py'),
                      policy_start=21 if rule=='swap' else 1)
        if rule=='swap':expected.update(shared_through_round=20,directional_from=22)
        for field,value in expected.items():check(cfg[field]==value,key+' '+field)
        for filename,h in cfg['code24'].items():check(digest(root/filename)==h,key+' code '+filename)
    sizes=_protocol(root,cfg,ds,m,r,rule,key)
    lines=(folder/'clients.jsonl').read_bytes().splitlines(keepends=True)
    with (folder/'rounds.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    check(len(lines)==len(rows)==40,key+' rounds')
    status={i:([],0,0) for i in IDS}
    series,metrics={},{}
    proof=dict(lock_sha256=cfg['lock_sha256'],initial_model_sha256=cfg['initial_model_sha256'])
    for t,(line,row) in enumerate(zip(lines,rows),1):
        record=json.loads(line)
        people=record['clients']
        tag=f'{key} R{t}'
        check(t==record['round']==int(row['round']) and int(row['clients'])==30 and
              set(people)==set(IDS) and row['after_shift']==str(t>20),tag+' roster')
        if t==1:
            check(set(p['cluster'] for p in people.values())==set(range(k)),tag+' Ward cluster count')
            for p in people.values():
                emb=p['embedding_diagnostic']
                check(emb['embedding']=='C' and emb['applied'] and emb['cluster']==p['cluster'] and
                      emb['conv_center']=='width',tag+' Ward input')
            proof['r1_uploads_sha256']=fingerprint({i:p['r1_upload_sha256'] for i,p in people.items()})
            proof['r1_embedding_inputs_sha256']=fingerprint({
                i:p['embedding_diagnostic']['input_sha256'] for i,p in people.items()})
        if t==21 and rule in LABELS:
            proof.update(r21_proof(people),r20_state_sha256=cfg['r20_state_sha256'],
                         shared_clients_sha256=sha256(b''.join(lines[:20])).hexdigest())
            check(len(proof['r20_state_sha256'])==64,tag+' checkpoint')
            for h in (HASHFIELDS if rule=='swap' else ('r21_inputs_sha256','shared_clients_sha256')):
                check(proof[h]==cfg[h],tag+' '+h)
        if t in (21,22) and rule in LABELS:
            proof[f'r{t}_train_eval_sha256']=fingerprint({i:[p[k] for k in TRAIN] for i,p in people.items()})
            if t==21:
                proof['r21_log_sha256']=sha256(line).hexdigest()
                if rule=='swap':
                    check(cfg['r21_matched_log_sha256']==proof['r21_log_sha256'],tag+' matched action')
        data={}
        for i,p in people.items():
            location=tag+' #'+i
            data[i]=_client(p,i,t,cfg,sizes[i],location)
            status[i]=_transition(p,t,rule,k,*status[i],cfg,location)
        series[t]=data
        zs=_round_metrics(data)
        for stat,col in [('all_pre','macro_accuracy_pre'),('all_post','macro_accuracy'),
                         ('shift_pre','shift_group_accuracy_pre'),('shift_post','shift_group_accuracy'),
                         ('control_post','control_accuracy')]:
            close(zs[stat]/100,row[col],tag+' '+col)
        for field in ('triggered','migrated'):
            check(sum(p[field] for p in people.values())==int(row[field]) and
                  sum(p[field] for p in people.values() if p['in_shift_group'])==int(row['shift_group_'+field]),
                  tag+' '+field)
        tally=[sum(p['dst']==j for p in data.values()) for j in range(k)]
        check(json.loads(row['cluster_sizes'])=={str(j):n for j,n in enumerate(tally)},tag+' sizes')
        solves=sum(p['emd'] for p in data.values())
        check(solves==int(row['actual_emd'])==int(row['emd_solves']),tag+' OT calls')
        sec=float(row['dispatch_s'])+float(row['receive_s'])
        close(sec,row['server_s'],tag+' clock')
        check(math.isfinite(sec) and sec>0,tag+' wall time')
        metrics[t]=dict(**zs,server_s=sec,emd=solves,sizes=tally)
    close(summary['accuracy'],metrics[40]['all_post']/100,key+' accuracy')
    close(summary['mean_post_21_40'],mean(metrics[t]['all_post'] for t in range(21,41))/100,key+' post')
    close(summary['server_mean_s'],mean(p['server_s'] for p in metrics.values()),key+' time')
    check(summary['actual_emd']==sum(p['emd'] for p in metrics.values()),key+' EMD')
    return series,metrics,dict(files=files,fingerprints=proof,origin='reference' if old else 'new')


def mapping(people):
    """R20 cluster-to-domain permutation. Lexicographic tie break, labels used only post hoc."""
    counts=[[sum(p['dst']==j and p['domain']==d for p in people.values())
             for d in range(3)] for j in range(3)]
    scores={perm:sum(counts[j][perm[j]] for j in range(3)) for perm in permutations(range(3))}
    best=max(scores.values())
    optima=[perm for perm,value in scores.items() if value==best]
    return dict(counts=counts,matched=best,n_optima=len(optima),target_by_domain=[optima[0].index(d) for d in range(3)])


def digest_fields(cells):
    baseline=cells['base']
    for key in (*HASHFIELDS,'r21_train_eval_sha256','initial_model_sha256',
                'lock_sha256','r1_uploads_sha256','r1_embedding_inputs_sha256'):
        check(all(record[key]==baseline[key] for record in cells.values()),'fork '+key)
    for key in ('r21_log_sha256','r22_train_eval_sha256'):
        check(cells['swap'][key]==cells[MATCH][key],'R21 matched branch agreement '+key)
    return {k:baseline[k] for k in HASHFIELDS}


def measure(series,metrics,targets):
    """Accuracies in percentage units at client level, before any averaging."""
    need=arrived=wrong_exit=alarms=moves=0
    clients=[]
    for i in IDS:
        p=series[21][i]
        target=targets[p['domain']]
        required=p['src']!=target
        if p['shift']:
            need+=required
            arrived+=required and p['dst']==target
            wrong_exit+=not required and p['move']
        alarms_i,moves_i=(sum(series[t][i][flag] for t in range(22,41)) for flag in ['alarm','move'])
        if not p['shift']:
            alarms+=alarms_i
            moves+=moves_i
        clients.append(dict(client=int(i),shift=p['shift'],rho=p['rho'],domain_after=p['domain'],
                            source=p['src'],destination=p['dst'],target=target,need_move=required,
                            arrived=required and p['dst']==target,r21_alarm=p['alarm'],r21_move=p['move'],
                            r22_pre_pct=series[22][i]['pre'],r22_40_alarms=alarms_i,r22_40_moves=moves_i))
    shifted=[x for x in clients if x['shift']]
    movers=[x for x in shifted if x['r21_move']]
    check(len(shifted)==9,'shift denominator')
    out=dict(r22_shift_n=len(shifted),r22_shift_pre_pct=mean(x['r22_pre_pct'] for x in shifted),
             r22_movers_n=len(movers),
             r22_movers_pre_pct=mean(x['r22_pre_pct'] for x in movers) if movers else None,
             r21_shift_alarms=sum(p['r21_alarm'] for p in shifted),
             r21_shift_need=need,r21_shift_arrived=arrived,r21_shift_wrong_exit=wrong_exit,
             r21_shift_at_target=arrived+9-need-wrong_exit,r22_40_control_alarms=alarms,
             r22_40_control_moves=moves,r22_40_control_stays=alarms-moves)
    for label,window in [('r22_40',range(22,41)),('r40',(40,))]:
        for group in ('shift','control','all'):
            for side in ('pre','post'):
                out[f'{label}_{group}_{side}_pct']=mean(metrics[t][f'{group}_{side}'] for t in window)
    return out,clients


def pooled(rows,k):
    """Client-repeat weighted mean for the mover subgroup, independent of window length."""
    nkey='r22_movers_n' if k=='r22_movers_pre_pct' else 'r22_shift_n'
    denominator=sum(x[nkey] for x in rows)
    return (sum(x[k]*x[nkey] for x in rows if x[nkey])/denominator if denominator else None)


def direction_wins(vals):
    vals=[x for x in vals if x is not None]
    return dict(comparisons=len(vals),wins=sum(x>0 for x in vals),
                ties=sum(x==0 for x in vals),losses=sum(x<0 for x in vals))


def _summaries(rows,pairs,keys):
    obs=summaries(rows,['dataset','method','policy'],keys)
    fields=[delta_key(k) for k in keys]
    paired=summaries(pairs,['dataset','method','contrast'],fields)
    for row in paired:
        if row['metric'].endswith('_pp'):
            row.update(direction_wins([row['rep'+str(i)] for i in REPS]))
        else:
            row.update(dict(comparisons=None,wins=None,ties=None,losses=None))
    wins=[]
    for a,b in CONTRASTS:
        contrast=LABELS[a]+' - '+LABELS[b]
        g=select(pairs,contrast=contrast)
        check(len(g)==12,'all-pair coverage')
        for field in fields:
            if field.endswith('_pp'):
                wins.append(dict(contrast=contrast,metric=field,**direction_wins([x[field] for x in g])))
    totals=[]
    for ds in DS.values():
        for method in METHODS.values():
            for v in LABELS.values():
                group=select(rows,dataset=ds,method=method,policy=v)
                entry=dict(dataset=ds,method=method,policy=v)
                for key in ('r22_shift','r22_movers'):
                    col=key+'_pre_pct'
                    entry[key+'_n']=counts(group,key+'_n')
                    entry[key+'_pooled_pre_pct']=pooled(group,col)
                    entry[key+'_rep_mean_pre_pct']=stat(x[col] for x in group)['mean']
                    entry[key+'_rep_std_pre_pct']=stat(x[col] for x in group)['std']
                totals.append(entry)
    return obs,paired,wins,totals


def _report(rows,pairs,totals,wins):
    lines=['## 24B　只替换 R21 的目标簇选择器','',
           '两个数据集、两种映射各三次重复。12 个 R20 终态哈希均与父记录一致。'
           '前 20 轮客户端日志、R21 上传、决策输入、报警名单和迁出名单逐组相同。'
           'R21-Swap 与 NonSrc-Matched 的 R21 客户端日志逐字节一致，R22 本地训练和评估记录也一致。'
           'R22 聚合起，Swap 回到方向法，可留原簇。Matched 后续每次报警都选非源簇。','',
           '### 首次下发与后续迁移','',
           'R22 Pre 先按客户算准确率，再按客户次等权汇总。全部漂移客户每组 27 人次，'
           '实迁子集仅含 R21 确实换簇的漂移客户。两列都不按样本窗数加权。'
           '到达数按 R20 的 3! 最优域匹配，分母为漂移后需要换簇的人次。'
           '对照组的报警与迁出均为 R22–40 三次重复的合计人次。','',
           '| 数据 | 映射 | 规则 | R22 漂移 Pre %（人次） | R22 实迁 Pre %（人次） | R21 到达 / 需迁 | R22–40 对照报警 / 迁出 |',
           '|---|---|---|---:|---:|---:|---:|']
    for z in totals:
        ds,m,v=z['dataset'],z['method'],z['policy']
        xs=select(rows,dataset=ds,method=m,policy=v)
        lines.append(f"| {ds} | {m} | {v} | {fmt(z['r22_shift_pooled_pre_pct'])}（{z['r22_shift_n']}） | "
                     f"{fmt(z['r22_movers_pooled_pre_pct'])}（{z['r22_movers_n']}） | "
                     f"{counts(xs,'r21_shift_arrived')} / {counts(xs,'r21_shift_need')} | "
                     f"{counts(xs,'r22_40_control_alarms')} / {counts(xs,'r22_40_control_moves')} |")
    lines+=['','<details><summary>逐次准确率与重复间变异</summary>','',
            '每格先列 rep0、rep1、rep2 的百分比，再列三个重复等权的均值 ± 样本标准差。','',
            '| 数据 | 映射 | 规则 | R22 漂移 Pre | R22 实迁 Pre | R22–40 漂移 Post | R40 全体 Post |',
            '|---|---|---|---|---|---|---|']
    keycols=('r22_shift_pre_pct','r22_movers_pre_pct','r22_40_shift_post_pct','r40_all_post_pct')
    for z in totals:
        ds,m,v=z['dataset'],z['method'],z['policy']
        xs=select(rows,dataset=ds,method=m,policy=v)
        lines.append(f'| {ds} | {m} | {v} | '+' | '.join(triplet(xs,k) for k in keycols)+' |')
    lines+=['','</details>','','### 按重复配对的方向法差值','',
            '以 Directional 为左项，差值单位为百分点。每次重复各占 1/3，故实迁人数不同时，'
            '均值与上表客户次加权结果可不同。标准差采用样本分母 n−1。'
            '每个格依次给出三次配对差、均值 ± 标准差和正差次数。','',
            '| 数据 | 映射 | 右项 | R22 漂移 Pre | R22 实迁 Pre | R22–40 漂移 Post | R40 全体 Post |',
            '|---|---|---|---|---|---|---|']
    keycols=tuple(delta_key(k) for k in keycols)
    for ds in DS.values():
        for m in METHODS.values():
            for right in (LABELS['swap'],LABELS[MATCH]):
                xs=select(pairs,dataset=ds,method=m,contrast='Directional - '+right)
                cells=[]
                for k in keycols:
                    values=[x[k] for x in xs]
                    win=direction_wins(values)
                    cells.append(triplet(xs,k,True)+f"（{win['wins']}/{win['comparisons']}）")
                lines.append(f"| {ds} | {m} | {right} | "+' | '.join(cells)+' |')
    lines+=['','| 四组合计 | R22 漂移 Pre 胜 / 平 / 负 | R22 实迁 Pre | R22–40 漂移 Post | R40 全体 Post |',
            '|---|---:|---:|---:|---:|']
    for right in (LABELS['swap'],LABELS[MATCH]):
        cells=[]
        for k in keycols:
            x,=select(wins,contrast='Directional - '+right,metric=k)
            cells.append(f"{x['wins']} / {x['ties']} / {x['losses']}（共 {x['comparisons']}）")
        lines.append(f'| Directional − {right} | '+' | '.join(cells)+' |')
    lines+=['','胜场是四个设置的描述性计数，同一次重复内两种映射共用数据划分。'
            '后续的报警与簇归属允许自然分化，因此 Swap 衡量的是一次决策替换后整个训练过程的结果。','',
            '### 恢复窗口与终点','',
            '各列为 Pre / Post，单位为 %。先取每轮组内宏平均，再按轮和重复等权平均。','',
            '| 数据 | 映射 | 规则 | R22–40 漂移 | 对照 | 全体 | R40 漂移 | 对照 | 全体 |',
            '|---|---|---|---|---|---|---|---|---|']
    for z in totals:
        ds,m,v=z['dataset'],z['method'],z['policy']
        xs=select(rows,dataset=ds,method=m,policy=v)
        cols=[centre(xs,f'{when}_{group}_pre_pct')+' / '+centre(xs,f'{when}_{group}_post_pct')
              for when in ('r22_40','r40') for group in ('shift','control','all')]
        lines.append(f'| {ds} | {m} | {v} | '+' | '.join(cols)+' |')
    lines+=['','[逐次结果](tables/r21_swap_per_replicate.csv) · [分组汇总](tables/r21_swap_summary.csv) · '
            '[三方配对差](tables/r21_swap_paired.csv) · [配对汇总](tables/r21_swap_paired_summary.csv) · '
            '[逐指标胜场](tables/r21_swap_wins.csv) · [分母与加权](tables/r21_swap_pooled.csv) · '
            '[逐人去向](tables/r21_swap_clients.csv) · [原始与复算哈希](tables/r21_swap_r21_hashes.csv)']
    return '\n'.join(lines)


def analyze(root:Path,out:Path):
    root,out=Path(root),Path(out)
    rows,pairs,proofs,clients=[],[],[],[]
    audit,domains={},{}
    for ds in DS:
        for m in METHODS:
            for r in REPS:
                who=dict(dataset=DS[ds],method=METHODS[m],rep=r,seed=r+42)
                stem=f'{ds}-r{r}-{m}-'
                cells,fp,departures,alarms={}, {}, {}, {}
                for v,label in LABELS.items():
                    series,metrics,meta=trajectory(root,ds,m,r,v)
                    audit[stem+v]=meta
                    fp[v]=meta['fingerprints']
                    assignment=mapping(series[20])
                    check(domains.setdefault(stem[:-1],assignment)==assignment,stem+' R20 mapping')
                    stats,individual=measure(series,metrics,assignment['target_by_domain'])
                    departures[v]=[x['client'] for x in individual if x['r21_move']]
                    alarms[v]=[x['client'] for x in individual if x['r21_alarm']]
                    cells[v]=stats
                    rows.append(dict(**who,policy=label,run=stem+v,**stats))
                    clients.extend(dict(**who,policy=label,**x) for x in individual)
                keys=tuple(cells['base'])
                matched=digest_fields(fp)
                check(len({tuple(x) for x in departures.values()})==len({tuple(x) for x in alarms.values()})==1,
                      stem+' identical mover and alarm IDs')
                common=dict(**who,**matched,r21_alarm_ids='|'.join(map(str,alarms['base'])),
                            r21_mover_ids='|'.join(map(str,departures['base'])),three_way_equal=True,
                            swap_matches_matched_r21=True,swap_matches_matched_r22_training=True)
                for v,prefix in zip(LABELS,('directional','swap','matched')):
                    common.update({prefix+'_'+h:fp[v][h] for h in (*HASHFIELDS,'r21_log_sha256')})
                proofs.append(common)
                for a,b in CONTRASTS:
                    pairs.append(dict(**who,contrast=LABELS[a]+' - '+LABELS[b],left=LABELS[a],right=LABELS[b],
                                      **diff(cells[a],cells[b],keys)))
    obs,paired,wins,totals=_summaries(rows,pairs,keys)
    check((len(proofs),len(rows),len(pairs),len(clients))==(12,36,36,1080),'24B coverage')
    for name,data in [('per_replicate',rows),('paired',pairs),('summary',obs),('paired_summary',paired),
                      ('r21_hashes',proofs),('wins',wins),('pooled',totals),('clients',clients)]:
        write(out/f'r21_swap_{name}.csv',data)
    ledger=dict(passed=True,trajectories=36,new=12,branches=12,paired_rows=len(pairs),
                participant_rounds=36*30*40,hashes=proofs,matching=domains,
                movers_and_alarms_identical=True,shared_r21_matched_destinations=True,
                shared_r22_matched_training=True,r22_denominators=totals,wins=wins,runs=audit)
    return _report(rows,pairs,totals,wins),ledger
