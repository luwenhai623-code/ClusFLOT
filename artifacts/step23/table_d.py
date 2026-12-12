"""Step 23D. Pure-stdlib replay of staggered arrival and independent holdout runs."""
from collections import defaultdict
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from statistics import mean, pstdev, stdev
import csv
import json
import math

CORE = ('clusflot','hybrid','prefix')
METHODS = (*CORE, 'heterofl')
NAMES = dict(zip(METHODS, ('Unified','Hybrid','Prefix','HeteroFL')))
SCORES = ('composite','direction','residual')
ROSTERS = ('2cf7f07daaa9fb210a69388890c588eb67ba4d5d4502f3767f14fffa5891a598',
           'fa5e4287a7de0c42ccdd1c2cd8be9f86fc8f414fc0e977a59bd320e4cfa72ae2',
           '10043c91ad83964c3f73ece31d1504c1ecd5f08a1a14c8e85e7fd9ca46ef067f')
DESIGN = '229b320ca9dc8fb54a9f2f358aeff4fae10ccdb743658cb962158ad741e1fdf6'
IDS = set(map(str,range(1,31)))


def check(ok, msg):
    if not ok:
        raise ValueError('23D '+msg)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, rows):
    with path.open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def close(x,y,where):
    check(x == y if None in (x,y) else math.isclose(float(x),float(y),abs_tol=1e-10,rel_tol=1e-10), where)


def roster(schedule):
    return sha256((json.dumps(schedule, indent=2,sort_keys=True,allow_nan=False)+'\n').encode()).hexdigest()


def audit_clock(p, cfg, prior, where):
    """Rebuild eligibility, alarm, cooldown, SAR and EMD budget from actual visits."""
    if cfg['arm'] == 'heterofl':
        check(not p['eligible'] and not p['triggered'] and not p.get('emd_solves'), where+' HeteroFL')
        return 0
    score = cfg['score']
    d, c = p['transport_cost'], p['direction_cosine']
    value = {'composite':.5*(d+1.-c),'direction':1.-c,'residual':d}[score]
    close(p['cost'],value,where+' score')
    tick = len(prior)+1
    previous = next((i for i,s in reversed(list(enumerate(prior,1))) if s['triggered']), 0)
    age = tick-previous-1 if previous else 3
    recent = [s['cost'] for s in prior[previous:][-5:]]
    threshold = None
    if len(recent) == 5:
        mu = mean(recent)
        threshold = mu+cfg.get('kappa',2.)*max(pstdev(recent), .08*mu, 1.e-6)
    close(p['threshold'], threshold, where+' threshold')
    eligible = threshold is not None and age>=3
    alarm = eligible and p['cost']>p['threshold']
    ot = cfg['arm']=='clusflot' or (cfg['arm']=='hybrid' and p['rho']==.75)
    scheduled = (tick-1)%5==0
    for key,expected in dict(eligible=eligible,triggered=alarm,reset_applied=age==0,
                             proxy_reset_queued=alarm,migration_age=age,participation=tick,
                             score_kind=score,rule='direction',clock='participation',
                             clock_value=tick,ot_active=ot,scheduled=scheduled).items():
        check(p[key]==expected,where+' '+key)
    close(p['dispatch_alpha'], .9 if age==0 else cfg['alpha'], where+' proxy reset')
    close(p['training']['sar_weight'], cfg['sar_lambda']*p['rho']*min(1.,age/3), where+' SAR')
    layers = 4 if cfg['dataset']=='cifar' else 2
    emd = layers*(3 if alarm else int(scheduled)) if ot else 0
    check(p['emd_solves']==emd, where+' EMD')
    return emd


def trajectory(root,folder,ds,r,m,v):
    cfg, receipt = read(folder/'config.json'),read(folder/'summary.json')
    key = folder.name
    for f in ('clients.jsonl','rounds.csv','config.json'):
        check(receipt['files'][f]==sha(folder/f),key+' '+f)
    lockpath = (root/'frozen' if r<3 else root)/f'locks/{ds}/rep{r}.json'
    lock = read(lockpath)
    hw = read(root/'frozen/locks/cifar/worker.json')
    vision = ds=='cifar'
    part = v in ('partial','warm')
    score = v[2:] if v.startswith('eq') else 'composite'
    kappa = read(root/'locks/operating.json')[ds]['choice'][score]['kappa'] if v.startswith('eq') else 2.
    expected = dict(dataset=ds,seed=42+r,arm=m,rep=r,variant=v,device='cuda',
                    q=.6 if part else 1.,evaluation='test',rounds=40,drift_after=20,
                    local_epochs=3,batch_size=128 if vision else 64,optimizer='sgd' if vision else 'adam',
                    lr=.01 if vision else .002,scenario='feature-drift' if vision else 'drift',
                    lock_sha256=sha(lockpath),environment=dict(**hw['environment'],gpu_uuid_sha256=hw['gpu_uuid_sha256']))
    if m in CORE:
        expected.update(score=score,clock='participation',center=True,alpha=.7 if vision else .5,
                        sar_lambda=.01 if vision else 0.)
        if v.startswith('eq') or 'kappa' in cfg:
            expected.update(kappa=kappa)
    if v=='warm' or r>=3:
        expected.update(step='23D', holdout_runner_sha256=sha(root/'locks23.py'))
        if v=='warm':
            expected.update(r1_full=True,q_r1=1.)
        if r>=3:
            expected.update(holdout=True)
        if v.startswith('eq'):
            expected.update(operating_sha256=sha(root/'locks/operating.json'))
    if vision:
        expected['initial_model_sha256']=lock['initial_model_sha256']
    else:
        expected['manifest_sha256']=lock['manifest_sha256']
        har = read(root/'frozen/har_split_clean.json')['clients']
    for field in ('pruning_rates','initial_label_offsets','post_shift_label_offsets','shifted_subjects'):
        expected[field]=lock[field]
    for field, value in expected.items():
        check(cfg[field]==value,key+' '+field)
    with (folder/'rounds.csv').open(newline='',encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    raw = (folder/'clients.jsonl').read_bytes().splitlines(keepends=True)
    if r>=3:
        check(sha256(b''.join(raw[:20])).hexdigest()==cfg['shared_clients_sha256'], key+' R20 log hash')
    records = [json.loads(line) for line in raw]
    check(len(records)==len(rows)==40,key+' rounds')
    shift = set(map(str,lock['shifted_subjects']))
    schedule, history, series = [],defaultdict(list),[]
    for t,(record,row) in enumerate(zip(records,rows),1):
        active = record['clients']
        where = f'{key} R{t}'
        want = 18 if part and (t>1 or v=='partial') else 30
        check(record['round']==int(row['round'])==t and int(row['clients'])==len(active)==want, where+' roster')
        schedule.append(sorted(map(int,active)))
        emd = 0
        for i,p in active.items():
            tag = where+' subject '+i
            sub = history[i]
            domain = lock['post_shift_label_offsets' if t>20 else 'initial_label_offsets'][i]
            check((p['first_seen'],p['rho'],p['in_shift_group'],p['shifted'],p['label_offset'])==
                  (not sub,lock['pruning_rates'][i],i in shift,t>20 and i in shift,domain),tag+' assignment')
            if vision:
                train,test = 1666+int(int(i)<=20),333+int(int(i)<=10)
            else:
                train,test = len(har[i]['train_indices']),len(har[i]['test_indices'])
            check(p['training']['examples_seen']==3*train,tag+' training budget')
            for side in ('pre','post'):
                item = p[side]
                check(0<=item['correct']<=item['samples']==test, tag+' sample size')
                close(item['correct']/test,item['accuracy'],tag+' accuracy')
            emd += audit_clock(p,cfg,sub,tag)
            sub.append(p)
        check(emd==int(row['emd_solves'])==int(row['actual_emd']),where+' EMD count')
        sec = float(row['dispatch_s'])+float(row['receive_s'])
        check(math.isfinite(sec) and sec>0, where+' time')
        close(sec,row['server_s'],where+' timing components')
        for side,col in (('pre','macro_accuracy_pre'),('post','macro_accuracy')):
            close(mean(p[side]['accuracy'] for p in active.values()),row[col],where+' '+col)
        series.append(active)
    check(set(history)==IDS,key+' population')
    if v=='partial':
        check(cfg['cohort_sha256']==roster(schedule)==ROSTERS[r], key+' Step 22 roster')
    if v=='warm':
        check(cfg['cohort_sha256']==roster(schedule), key+' Step 23 roster')
    if m in CORE:
        check({p['cluster'] for p in series[0].values()}=={0,1,2}, key+' Ward clusters')
    seconds = [float(x['server_s']) for x in rows]
    check(sum(int(x['actual_emd']) for x in rows)==receipt['actual_emd'], key+' solver receipt')
    close(rows[-1]['macro_accuracy'], receipt['accuracy'],key+' final receipt')
    close(mean(seconds),receipt['server_mean_s'],key+' timing receipt')
    sysinfo = dict(total_emd=receipt['actual_emd'],server_r1_s=seconds[0],server_mean_s=mean(seconds),server_mean_excl_r1_s=mean(seconds[1:]),
                   server_r2_40_total_s=sum(seconds[1:]),server_r2_40_peak_s=max(seconds[1:]))
    return cfg, series, sysinfo


def acc(series,side):
    """Unweighted client macro, then unweighted round mean. Never pool examples."""
    return 100*mean(mean(p[side]['accuracy'] for p in active.values()) for active in series)


def match(first,ids):
    return max(sum(pi[first[i]['cluster']]==first[i]['label_offset'] for i in ids)
               for pi in permutations(range(3)))


def partial_series(series,common,clustered):
    first = series[0]
    latest = {i:(t,p) for t,a in enumerate(series,1) for i,p in a.items()}
    check(set(latest)==IDS,'latest roster')
    metrics = dict(r1_n=len(first),r1_correct=None,r1_match_pct=None,r1_common18_correct=None,
                   r1_common18_match_pct=None)
    if clustered:
        n, k = match(first,first),match(first,common)
        metrics.update(r1_correct=n,r1_match_pct=100*n/len(first),r1_common18_correct=k,
                       r1_common18_match_pct=100*k/len(common))
    for side in ('pre','post'):
        metrics['r40_active_'+side+'_pct'] = acc(series[-1:],side)
        metrics['r21_40_active_'+side+'_pct'] = acc(series[20:],side)
    for name,ids in (('all',IDS), ('initial18',common), ('late12',IDS-common)):
        metrics[f'latest_{name}_post_pct'] = 100*mean(latest[i][1]['post']['accuracy'] for i in sorted(ids))
    metrics['latest_mean_age_rounds']=mean(40-t for t,p in latest.values())
    metrics['latest_max_age_rounds']=max(40-t for t,p in latest.values())
    return metrics


def full_series(series):
    metrics = {}
    for group,include in (('all',lambda p:True), ('shift',lambda p:p['in_shift_group']),
                          ('control',lambda p:not p['in_shift_group']),('narrow',lambda p:p['rho']==.75)):
        sub = [{i:p for i,p in a.items() if include(p)} for a in series[20:]]
        for side in ('pre','post'):
            metrics['r40_'+group+'_'+side+'_pct'] = acc(sub[-1:],side)
            metrics['r21_40_'+group+'_'+side+'_pct'] = acc(sub,side)
    return metrics


def rate(n,d):
    return 100*n/d if d else None


def detect(series,pruned):
    subset = [dict((i,p) for i,p in a.items() if not pruned or p['rho']>0) for a in series]
    targets = [p for p in subset[20].values() if p['shifted']]
    hits = sum(p['triggered'] for p in targets)
    metrics = dict(width='rho>0' if pruned else 'all',r21_shift=len(targets),
                   r21_eligible=sum(p['eligible'] for p in targets),r21_hits=hits,
                   r21_tpr_pct=rate(hits,len(targets)))
    for phase,window in [('before',subset[:20]),('control',subset[20:]),('combined',subset)]:
        clean = [p for a in window for p in a.values() if p['eligible'] and not p['shifted']]
        fp = sum(p['triggered'] for p in clean)
        metrics[phase+'_false'] = fp
        metrics[phase+'_eligible'] = len(clean)
        metrics[phase+'_fpr_pct'] = rate(fp,len(clean))
    return metrics


def common_positive(rows):
    nums = {x['r21_hits'] for x in rows}
    check(len({x['r21_shift'] for x in rows})==1,'different detection denominators')
    return len(nums)==1 and min(nums)>0


def score_on_schedule(series,schedule):
    """Apply the active observation mask only. Full updates are left intact."""
    check(len(series)==len(schedule),'active observation schedule')
    return [{i:a[i] for i in sorted(s,key=int)} for a,s in zip(series,schedule)]


def fingerprint(first):
    return {i:(p['r1_upload_sha256'],p['cluster']) for i,p in first.items()}


def diff(a,b):
    return {k[:-4]+'_pp':a[k]-b[k] if a[k] is not None and b[k] is not None else None
            for k in a if k.endswith('_pct')}


def record(root,ledger,ds,r,m,v,old=False):
    folder = (root/'frozen' if old else root)/f'results/{ds}-r{r}-{m}-{v}'
    cfg, series, sysinfo = trajectory(root,folder,ds,r,m,v)
    ledger[folder.relative_to(root).as_posix()] = dict(summary_sha256=sha(folder/'summary.json'),
              observations=sum(map(len,series)), initial_model_sha256=cfg['initial_model_sha256'],
              lock_sha256=cfg['lock_sha256'],r1_coverage=len(series[0]),total_emd=sysinfo['total_emd'])
    return cfg,series,sysinfo


def arrival(root,ledger):
    rows,pairs = [],[]
    for r in range(3):
        ref = {}
        for m in METHODS:
            key = dict(dataset='cifar',rep=r,seed=42+r,method=m)
            obs = {}
            for v in (('partial','warm','base') if m in CORE else ('partial','warm')):
                cfg,a,sysinfo = record(root,ledger,'cifar',r,m,v,old=v!='warm')
                if v=='partial':
                    schedule = [set(x) for x in a]
                    common = schedule[0]
                if v=='warm':
                    check([set(x) for x in a[1:]]==schedule[1:],f'R2-40 roster mismatch rep{r} {m}')
                if m in CORE:
                    fp = fingerprint(a[0])
                    refkey = 'partial' if v=='partial' else 'all'
                    check(fp==ref.setdefault(refkey,fp),f'R1 pairing rep{r} {m} {v}')
                    check(all(fp[i][0]==ref['partial'][i][0] for i in common),f'shared R1 uploads rep{r} {m} {v}')
                variant = v if v!='base' else 'full_same_observation'
                seen = score_on_schedule(a, [IDS]+schedule[1:]) if v=='base' else a
                row = dict(**key, variant=variant,train_visits=sum(map(len,a)),
                           **partial_series(seen,common,m in CORE),**sysinfo)
                rows.append(row)
                obs[v] = row
            contrasts = [('warm','partial')]
            if m in CORE:
                contrasts += [('base','warm'), ('base','partial')]
            for plus,minus in contrasts:
                left,right = obs[plus],obs[minus]
                pairs.append(dict(**key,contrast=left['variant']+' - '+right['variant'],**diff(left,right)))
    # Decompose the same-observation gap for the three clustered methods.
    for r in range(3):
        for m in CORE:
            x,y,z = (p for p in pairs if p['rep']==r and p['method']==m)
            for k in x:
                if k.endswith('_pp'):
                    close(x[k]+y[k],z[k],f'decomposition {r} {m} {k}')
    return rows,pairs


def holdout(root,ledger):
    rows,pairs,detectors = [],[],[]
    for ds in ('har','cifar'):
        for r in (3,4):
            obs,ref = {},{}
            key = dict(dataset=ds,rep=r,seed=42+r)
            runs = [(m,'base') for m in CORE]+[('clusflot','eq'+s) for s in SCORES]
            for m,v in runs:
                cfg,a,sysinfo = record(root,ledger,ds,r,m,v)
                for field,value in [('model',cfg['initial_model_sha256']),('uploads_and_clusters',fingerprint(a[0]))]:
                    check(ref.setdefault(field,value)==value,f'{ds} rep{r} {m} {v} R1 {field}')
                if v=='base':
                    row = dict(**key,method=m,sar_lambda=cfg['sar_lambda'],**full_series(a),**sysinfo)
                    rows.append(row)
                    obs[m]=row
                else:
                    for pruned in (False,True):
                        detectors.append(dict(**key,score=cfg['score'],kappa=cfg['kappa'],**detect(a,pruned)))
            for pruned in ('all','rho>0'):
                group = [x for x in detectors if x['dataset']==ds and x['rep']==r and x['width']==pruned]
                check(len(group)==3, 'fixed threshold triplet')
                same = common_positive(group)
                for x in group:
                    x['common_nonzero_at_fixed_kappas']=same
            for m1,m2 in [('hybrid','clusflot'),('prefix','clusflot'),('hybrid','prefix')]:
                left,right = obs[m1],obs[m2]
                emd = left['total_emd']-right['total_emd']
                pairs.append(dict(**key,contrast=m1+' - '+m2,**diff(left,right),emd_delta=emd,
                                  emd_saved_pct=rate(-emd,right['total_emd']),
                                  server_mean_excl_r1_delta_s=left['server_mean_excl_r1_s']-right['server_mean_excl_r1_s']))
    return rows,pairs,detectors


def summarise(rows,by,n):
    groups = defaultdict(list)
    for x in rows:
        groups[tuple(x[k] for k in by)].append(x)
    result=[]
    for keys, group in groups.items():
        check(len(group)==n and len({x['rep'] for x in group})==n, 'pairing mismatch')
        for col in group[0]:
            if col in ('rep','seed','sar_lambda',*by):
                continue
            vals=[x[col] for x in group if x[col] is not None]
            if vals:
                check(len(vals)==n,'missing point '+col)
                result.append(dict(zip(by,keys),metric=col,n=n,mean=mean(vals),sd=stdev(vals),
                                   minimum=min(vals),maximum=max(vals)))
    return result


def select(rows,**kwargs):
    return [x for x in rows if all(x[k]==v for k,v in kwargs.items())]


def avg(rows,col):
    vals=[x[col] for x in rows]
    return '—' if vals[0] is None else f'{mean(vals):.2f}'


def side(rows,key):
    return avg(rows,key+'_pre_pct')+' / '+avg(rows,key+'_post_pct')


def markdown(part,pdelta,main,delta,alerts):
    lines = [
        '## 23D　部分参与与独立重复','',
        '### 相同采样名单下的首轮全员训练','',
        'CIFAR-10 的 rep0–2 各自配对。R1 原方案训练 18 人，全员预热训练 30 人。R2–40 两者每轮的 18 人完全相同。'
        '下表取 3 次重复的等权均值，准确率为百分比，成对数字按 Pre / Post 排列。'
        'R1 域匹配在 3 个簇与 3 个域之间寻找一一对应。括号内只对两种方案在 R1 共同训练的 18 人重新匹配。'
        'Latest 取 30 人各自最近一次参与的 Post，包含较早轮次的结果。','',
        '| 方法 | R1 人数 | R1 匹配 %（共同 18 人） | R40 活跃 | Latest 30 人 | R21–40 活跃 |',
        '|---|---:|---:|---:|---:|---:|']
    for m in METHODS:
        for v in ('partial','warm'):
            g = select(part,method=m,variant=v)
            matched = avg(g,'r1_match_pct')+'（'+avg(g,'r1_common18_match_pct')+'）' if m in CORE else '—'
            lines.append(f"| {NAMES[m]} | {g[0]['r1_n']} | {matched} | {side(g,'r40_active')} | "
                         f"{avg(g,'latest_all_post_pct')} | {side(g,'r21_40_active')} |")
    lines += ['', '再将原全参与轨迹的评估范围限制到同一批每轮 18 人，按同一时点读取每人的最近一次结果。'
              '下表单位为百分点。首轮差同时包含额外 12 人次训练、分簇样本和参与时钟变化。全参与与预热之差衡量后续参与减少的综合影响。'
              'HeteroFL 不分簇，仅比较首轮人数。','',
              '| 方法 | 配对差值 | R40 活跃 Post | Latest 30 人 | Latest 原先迟到的 12 人 | R21–40 活跃 Post |',
              '|---|---|---:|---:|---:|---:|']
    for m in METHODS:
        for contrast,label in [('warm - partial','预热 − 原方案'),('full_same_observation - warm','全参与 − 预热')]:
            g=select(pdelta,method=m,contrast=contrast)
            if g:
                vals=' | '.join(avg(g,k+'_pp') for k in ('r40_active_post','latest_all_post','latest_late12_post','r21_40_active_post'))
                lines.append(f"| {NAMES[m]} | {label} | {vals} |")
    lines += ['', '### 独立样本外验证','',
              '仅使用 rep3、rep4（训练种子 45、46）。HAR 保留清洁划分，CIFAR-10 重划客户端数据。'
              '两者均重新抽取宽度、初始域与漂移名单。HAR λ=0，CIFAR-10 λ=0.01。'
              '下表为两次重复等权均值，Pre / Post 以百分比表示。EMD 计全部 40 轮，服务器均时取 R2–40 的下发与接收之和。'
              '逐次明细见 `holdout_rep34.csv`。','',
              '| 数据 | 方法 | 时段 | 全体 | 漂移 | 对照 | ρ=0.75 | EMD | 服务端秒/轮 |',
              '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for ds in ('har','cifar'):
        for m in CORE:
            g=select(main,dataset=ds,method=m)
            for stage,label in [('r40','R40'),('r21_40','R21–40')]:
                vals=' | '.join(side(g,stage+'_'+k) for k in ('all','shift','control','narrow'))
                extras=f"{mean(x['total_emd'] for x in g):g} | {mean(x['server_mean_excl_r1_s'] for x in g):.4f}" if stage=='r40' else '— | —'
                lines.append(f"| {ds.upper()} | {NAMES[m]} | {label} | {vals} | {extras} |")
    lines += ['', 'Hybrid 减 Unified 的逐次配对差，Post 单位为百分点。两次重复仅作描述性比较。','',
              '| 数据 | rep | R40 全体 | R40 漂移 | R40 最窄档 | R21–40 最窄档 | EMD 节省 % | 秒/轮差 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for x in select(delta,contrast='hybrid - clusflot'):
        vals=' | '.join(f'{x[k]:+.2f}' for k in ('r40_all_post_pp','r40_shift_post_pp','r40_narrow_post_pp','r21_40_narrow_post_pp'))
        lines.append(f"| {x['dataset'].upper()} | {x['rep']} | {vals} | {x['emd_saved_pct']:.2f} | {x['server_mean_excl_r1_delta_s']:+.4f} |")
    lines += ['','### 固定检测阈值跨重复迁移','',
              '直接采用 rep0 的 κ，各分数均从 R1 在线运行。R21 检出以该档全部漂移客户为分母。'
              '非漂移误报分母为 R1–20 全体与 R21–40 对照组中的合格人次。受限设备为 ρ>0。'
              '仅当同一数据与重复下的 3 个固定阈值得到相同且非零的检出人数，才标记共同工作点。'
              '未达到时保留实际检出数与误报数，不再调整阈值。','',
              '| 数据 | rep | 分数 | κ | 全体 R21 | 全体误报 | 受限 R21 | 受限误报 | 受限共同非零 |',
              '|---|---:|---|---:|---:|---:|---:|---:|---|']
    def frac(x,n,d,pct):
        pctval = f"{x[pct]:.2f}%" if x[d] else '—'
        return f"{x[n]}/{x[d]} ({pctval})"
    for x in select(alerts,width='all'):
        z, = select(alerts,dataset=x['dataset'],score=x['score'],rep=x['rep'],width='rho>0')
        cells=[]
        for y in (x,z):
            cells += [frac(y,'r21_hits','r21_shift','r21_tpr_pct'),
                      frac(y,'combined_false','combined_eligible','combined_fpr_pct')]
        label='有' if z['common_nonzero_at_fixed_kappas'] else '无'
        lines.append(f"| {x['dataset'].upper()} | {x['rep']} | {x['score']} | {x['kappa']:.6g} | "+' | '.join(cells)+f" | {label} |")
    return '\n'.join(lines)


def analyze(root:Path,out:Path):
    root,out=Path(root),Path(out)
    check(sha(root/'locks/holdout.json')==DESIGN,'holdout design')
    manifest = read(root/'locks/holdout.json')
    for name,h in manifest['files'].items():
        check(sha(root/'locks'/name)==h, name+' checksum')
    ledger={}
    part,pdelta=arrival(root,ledger)
    main,delta,alerts=holdout(root,ledger)
    check((len(ledger),len(part),len(pdelta),len(main),len(delta),len(alerts))==(57,33,30,12,12,24),'panel sizes')
    exports={
        'partial_full_warmup.csv':part,
        'partial_full_warmup_paired.csv':pdelta,
        'partial_full_warmup_summary.csv':summarise(part,('dataset','method','variant'),3),
        'partial_full_warmup_paired_summary.csv':summarise(pdelta,('dataset','method','contrast'),3),
        'holdout_rep34.csv':main,
        'holdout_rep34_paired.csv':delta,
        'holdout_rep34_summary.csv':summarise(main,('dataset','method'),2),
        'holdout_rep34_paired_summary.csv':summarise(delta,('dataset','contrast'),2),
        'holdout_rep34_detectors.csv':alerts}
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in exports.items():
        save(out/name,rows)
    audit=dict(passed=True,design_sha256=DESIGN,cohorts=manifest['cohorts'],operating_sha256=manifest['files']['operating.json'],
               same_r1_initialization=True,same_r1_uploads_in_common=True,
               paired_r2_40_rosters=True,holdout_reps=[3,4],partial_reps=[0,1,2],
               raw_runs=len(ledger),new_runs=sum(x.startswith('results/') for x in ledger),
               observations=sum(x['observations'] for x in ledger.values()),
               csv_rows={k:len(v) for k,v in exports.items()},ledger=ledger,
               positive_joint_at_frozen_kappa={x['dataset']+'-r'+str(x['rep'])+'-'+x['width']:x['common_nonzero_at_fixed_kappas']
                                               for x in alerts if x['score']=='composite'})
    return markdown(part,pdelta,main,delta,alerts), audit
