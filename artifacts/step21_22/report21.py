"""Build the paired tables and run-level receipts without importing any trainer."""
from pathlib import Path
from statistics import mean,stdev
from math import isfinite,isclose
from itertools import permutations
from collections import Counter,defaultdict
import json, csv, hashlib, sys, re
ROOT=Path(__file__).resolve().parent
RES=ROOT/'results'
OUT=ROOT/'tables'
CORE=('clusflot','prefix','hybrid')
NAMES=dict(clusflot='Unified',prefix='Prefix',hybrid='Hybrid',mscfl='MSCFL',heterofl='HeteroFL',subflot='SubFLOT',fedrolex='FedRolex')
V=dict(base='Directional',min='Min-Residual',stay='Stay',**{'global':'全局中心化'})
REPS=range(3)
GRID={'val00':0.,'val01':.01,'val10':.1,'val100':1.}
def check(ok,where):
    if not ok:raise ValueError(where)
def read(p):return json.loads(p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,d):p.write_text(json.dumps(d,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
def write(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def readcsv(p):
    with p.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def fmt(v):return f'{v:.2f}' if v is not None else '—'
def key(ds,r,m,v):return f'{ds}-r{r}-{m}-{v}'
def avg(v):
    data=[x for x in v if x is not None]
    return mean(data) if data else None
def diff(x,y):return x-y if x is not None and y is not None else None
def table(head,rows):
    return '\n'.join('| '+' | '.join(map(str,line))+' |' for line in [head,['---']*len(head),*rows])
def matrix():
    for ds in ('har','cifar'):
        for r in REPS:
            for m in CORE[:2]:
                for v in ('base','min','stay'):yield ds,r,m,v
                if ds=='har':
                    for v in (*GRID,'static'):yield ds,r,m,v
                    if r==0:
                        for v in ('sgd01','sgd100'):yield ds,r,m,v
            yield ds,r,'hybrid','base'
            yield ds,r,'clusflot','global'
            if r==0:
                for v in ('direction','residual','eqcomposite','eqdirection','eqresidual'):yield ds,r,'clusflot',v
            if ds=='har':
                for m in ('mscfl','fedrolex','heterofl','subflot'):
                    for v in ('base','static'):yield ds,r,m,v
            else:
                yield ds,r,'clusflot','late'
                for m in (*CORE,'mscfl','heterofl'):yield ds,r,m,'partial'
                yield ds,r,'clusflot','wall'
                if r==0:yield ds,r,'clusflot','two'

def eval_cell(ds,r,m,v,selection,environment):
    run=key(ds,r,m,v)
    d=RES/run
    c=read(d/'config.json')
    s=read(d/'summary.json')
    is_val=v in GRID or v.startswith('sgd')
    partial=v in ('partial','wall')
    lock=ROOT/'locks'/ds/f'rep{r}.json'
    plan=read(lock)
    test=c['evaluation']=='test'
    check(test!=is_val and c['environment']==environment and c['device']=='cuda',run+' environment')
    check(c['lock_sha256']==digest(lock) and (c['dataset'],c['rep'],c['arm'],c['variant'])==(ds,r,m,v),run+' id')
    check((c['local_epochs'],c['rounds'],c['q'])==(3,40,.6 if partial else 1.),run+' config')
    check(c['drift_after']==(21 if v=='late' else 15 if v=='two' else 20),run+' drift time')
    check(all(plan[k]==c[k] for k in ('seed','pruning_rates','initial_label_offsets','post_shift_label_offsets','shifted_subjects')),run+' lock')
    check(all(digest(ROOT/f)==h for f,h in c['files'].items()),run+' code')
    check(all(digest(d/f)==h for f,h in s['files'].items()) and len(s['files'])==3,run+' ledger')
    if v not in GRID:check(c['runner_sha256']==digest(ROOT/('matched21.py' if v.startswith('eq') else 'extra21.py' if v.startswith('sgd') or v=='two' else 'run21.py')),run+' runner')
    if ds=='har':
        check(c['manifest_sha256']==digest(ROOT/'har_split_clean.json'),run+' clean split')
        check((c['optimizer'],c['lr'],c['batch_size'])==('sgd' if v.startswith('sgd') else 'adam',.002,64),run+' optimizer')
        if not is_val:
            check(c['selection_sha256']==digest(RES/'selection'/'selection.json'),run+' lock selection')
            if m in CORE:check(c['sar_lambda']==selection['prefix' if m=='prefix' else 'clusflot'],run+' lambda')
        else:check(c['sar_lambda']==GRID[v.replace('sgd','val')],run+' val lambda')
    else:
        check((c['optimizer'],c['lr'],c['batch_size'])==('sgd',.01,128) and c['initial_model_sha256']==plan['initial_model_sha256'],run+' CIFAR protocol')
        if m in CORE:check(c['sar_lambda']==.01 and c['alpha']==.7,run+' CIFAR lambda')
    if m in CORE:
        check(c['center']==(v!='global') and c['score']==(v[2:] if v.startswith('eq') else v if v in ('direction','residual') else 'composite'),run+' detector')
    rowkeys=dict(run=run,dataset=ds,rep=r,seed=42+r,method=m,variant=v,evaluation=c['evaluation'],q=c['q'],sar_lambda=c['sar_lambda'])
    wide=[];sig={};r1=None
    counts=Counter()
    sched=overlap=alerts=total=0
    if partial:
        import numpy as np
        rng=np.random.default_rng(np.random.SeedSequence([0x51504152,42+r]))
    raw=(d/'clients.jsonl').read_bytes().splitlines(keepends=True)
    if v=='two':
        check(set(c['shifts'])=={'16','26'} and len(c['shifts']['16'])==4 and
              sorted(sum(c['shifts'].values(),[]))==sorted(c['shifted_subjects']),'staged drift lock')
    elif not is_val:check(hashlib.sha256(b''.join(raw[:20])).hexdigest()==c['shared_clients_sha256'],run+' shared')
    for t,(line,x) in enumerate(zip(raw,readcsv(d/'rounds.csv'),strict=True),1):
        entry=json.loads(line);people=entry['clients'];ppl=list(people.values())
        ids=sorted(rng.choice(np.arange(1,31),18,replace=False).tolist()) if partial else list(range(1,31))
        check(entry['round']==t==int(x['round']) and set(people)==set(map(str,ids)),run+' roster')
        n=len(ids);total+=n
        if t==1 and m in CORE:
            sig={i:p['r1_upload_sha256'] for i,p in people.items()}
            r1=people
        for i,p in people.items():
            k=int(i)
            expected=k in c['shifted_subjects']
            moved=expected and v!='static' and t>c['drift_after']
            if v=='two':moved=any(t>=int(a) and k in l for a,l in c['shifts'].items())
            check(p['in_shift_group']==expected and p['shifted']==moved and p['rho']==c['pruning_rates'][i] and
                  p['label_offset']==c['post_shift_label_offsets' if moved else 'initial_label_offsets'][i],run+' assignment')
            for stage in ('pre','post'):
                a=p[stage]
                check(0<=a['correct']<=a['samples'] and a['accuracy']==a['correct']/a['samples'] and isfinite(a['loss']),run+' counts')
            check(p['post']['samples']==p['pre']['samples'],run+' evaluation size')
            if m in CORE:
                check(p['ot_active']==(m=='clusflot' or (m=='hybrid' and p['rho']==.75)),run+' mapping')
                if p['ot_active']:
                    due=(p['scheduled'] or p['first_seen'])
                    sched+=int(due);alerts+=int(p['triggered']);overlap+=int(due and p['triggered'])
                    check(p['emd_solves']==(2 if ds=='har' else 4)*(3 if p['triggered'] else int(due)),run+' person EMD')
            eligible=p.get('eligible',p.get('threshold') is not None)
            alarm=bool(p.get('triggered'))
            check(not alarm or eligible,run+' alarm')
            if eligible and not moved:
                for group in ('all','pruned' if p['rho'] else 'full'):
                    counts[group+'_opportunities']+=1;counts[group+'_false']+=int(alarm)
            counts['alarms']+=int(alarm);counts['moves']+=int(bool(p.get('migrated')))
        actual=int(x['actual_emd'])
        check(actual==int(x['emd_solves']) and (m not in CORE or actual==sum(p['emd_solves'] for p in ppl)),run+' EMD')
        info=dict(**rowkeys,round=t,participants=n,shift_active=sum(p['shifted'] for p in ppl),alarms=int(x['triggered']),
                  moves=int(x['migrated']),emd=actual,dispatch_s=float(x['dispatch_s']),receive_s=float(x['receive_s']),
                  server_s=float(x['server_s']),client_s=float(x['client_s']),strategy=x['strategy'])
        check(info['server_s']==info['dispatch_s']+info['receive_s']>0,run+' timer')
        for name,sub in [('all',ppl),('shift',[p for p in ppl if p['in_shift_group']]),
                         ('control',[p for p in ppl if not p['in_shift_group']]),('narrow',[p for p in ppl if p['rho']==.75]),
                         ('other',[p for p in ppl if p['rho']<.75]),('active_shift',[p for p in ppl if p['shifted']])]:
            for stage in ('pre','post'):
                a=avg(p[stage]['accuracy'] for p in sub)
                info[name+'_'+stage+'_pct']=100*a if a is not None else None
                if name=='all':check(isclose(a,float(x['macro_accuracy_pre' if stage=='pre' else 'macro_accuracy']),abs_tol=1e-13),run+' macro')
        wide.append(info)
    check(len(wide)==40 and sum(x['emd'] for x in wide)==s['actual_emd'] and isclose(mean(x['server_s'] for x in wide),s['server_mean_s']),run+' counts')
    if m in CORE:check(s['actual_emd']==(2 if ds=='har' else 4)*(sched+3*alerts-overlap),run+' formula')
    result=dict(**rowkeys,emd=s['actual_emd'],server_s=s['server_mean_s'],max_s=max(x['server_s'] for x in wide),
                alarms=counts['alarms'],moves=counts['moves'])
    for name in ('all','shift','control','narrow','other'):
        for segment,a,b in [('r21',21,21),('r22',22,22),('r21_25',21,25),('r21_40',21,40),('r22_40',22,40),('r40',40,40)]:
            for stage in ('pre','post'):
                result[f'{segment}_{name}_{stage}_pct']=avg(x[f'{name}_{stage}_pct'] for x in wide[a-1:b])
    for k in ('all','pruned','full'):
        num,den=counts[k+'_false'],counts[k+'_opportunities']
        result[k+'_false'],result[k+'_opportunities'],result[k+'_fpr_pct']=num,den,100*num/den if den else None
    receipt=dict(sha256_summary=digest(d/'summary.json'),samples=total,manifest=c['lock_sha256'],initial=c['initial_model_sha256'],
                 r20=c.get('r20_state_sha256'),emd=s['actual_emd'],emd_accounting=(dict(H=2 if ds=='har' else 4,S=sched,A=alerts,B=overlap) if m in CORE else None))
    return result,wide,receipt,sig,r1

def width_entry(ds,r,v,people,result):
    def by(m,ids):
        return sum(m[people[i]['cluster']]==people[i]['label_offset'] for i in ids)
    narrow=[i for i,p in people.items() if p['rho']==.75]
    other=[i for i in people if i not in narrow]
    maps=list(permutations(range(3)))
    best=max(by(l,people) for l in maps)
    wins=[x for x in maps if by(x,people)==best]
    w=wins[0]
    return dict(dataset=ds,rep=r,variant=v,r1_matched=best,narrow_matched=by(w,narrow),
                other_matched=by(w,other),optima=len(wins),narrow_min=min(by(x,narrow) for x in wins),
                narrow_max=max(by(x,narrow) for x in wins),assignment=','.join(map(str,w)),
                **{k:x for k,x in result.items() if k.startswith('r40_')})

def aggregate(rows,group,metrics):
    blocks=defaultdict(list)
    for row in rows:blocks[tuple(row[g] for g in group)].append(row)
    out=[]
    for tags,block in blocks.items():
        for met in metrics:
            x=[p[met] for p in block if p[met] is not None]
            if not x:continue
            out.append(dict(zip(group,tags))|dict(metric=met,n=len(x),mean=mean(x),sd=stdev(x) if len(x)>1 else None,
                      minimum=min(x),maximum=max(x)))
    return out

def pairs(cells,metrics):
    pairs=[]
    for ds in ('har','cifar'):
        for r in REPS:
            def add(area,m,v,other,w):
                k,j=key(ds,r,m,v),key(ds,r,other,w)
                a,b=cells[k],cells[j]
                pairs.append(dict(dataset=ds,rep=r,topic=area,left=m+'-'+v,right=other+'-'+w,left_run=k,right_run=j,
                      **{f.replace('_pct','_pp'):diff(a[f],b[f]) for f in metrics}))
            for m in CORE[:2]:
                for v in ('min','stay'):add('routing',m,'base',m,v)
            for m,v in [('hybrid','clusflot'),('hybrid','prefix'),('clusflot','prefix')]:
                add('mapping',m,'base',v,'base')
            add('width','clusflot','base','clusflot','global')
            if r==0:
                for v in ('direction','residual'):
                    add('score','clusflot','base','clusflot',v)
                    add('matched_online','clusflot','eqcomposite','clusflot','eq'+v)
            if ds=='har':
                for v in ('base','static'):
                    for m in CORE[:2]:
                        for o in ('heterofl','fedrolex','mscfl','subflot'):add('benchmark',m,v,o,v)
                add('benchmark','clusflot','static','prefix','static')
                if r==0:
                    for m in CORE[:2]:
                        for l in ('01','100'):add('optimizer',m,'val'+l,m,'sgd'+l)
            else:
                for m in CORE:
                    for o in ('mscfl','heterofl'):add('participation',m,'partial',o,'partial')
                    add('participation',m,'partial',m,'base')
                add('timing','clusflot','late','clusflot','base')
                add('clock','clusflot','partial','clusflot','wall')
                for a,b in [('clusflot','prefix'),('hybrid','clusflot'),('hybrid','prefix')]:add('participation',a,'partial',b,'partial')
    return pairs

def assemble(selection,emis):
    cells={};byrun={};wide=[];sig={};width=[];receipt={};rep_checks={};timestamps=set()
    for ds,r,m,v in matrix():
        k=key(ds,r,m,v)
        cell,rows,proof,uploads,people=eval_cell(ds,r,m,v,selection,emis)
        cells[k]=cell;receipt[k]=proof
        split=(ds,r)
        check(rep_checks.setdefault(split,proof['initial'])==proof['initial'],k+' initialization')
        if m=='clusflot' and (v in ('base','global','direction','residual') or v.startswith('eq')):
            check(sig.setdefault(split,uploads)==uploads,k+' paired upload')
            if v in ('base','global'):width.append(width_entry(ds,r,v,people,cell))
        cfg=read(RES/k/'config.json')
        for row in rows:
            shared=len(cfg.get('group_variants',[]))>1 and row['round']<=20
            source=key(ds,r,m,cfg['group_variants'][0]) if shared else k
            row.update(source_run=source,reused=source!=k)
            if source!=k:
                check(source in receipt and receipt[source]['r20']==proof['r20'],k+' fork')
                check(source in byrun and all(byrun[source][row['round']-1][x]==row[x] for x in
                  ('dispatch_s','receive_s','emd','alarms','all_post_pct','all_pre_pct')),k+' timing prefix')
            timestamps.add((source,row['round']))
        byrun[k]=rows
        wide.extend(rows)
    metrics=list(next(iter(cells.values())))
    metrics=metrics[metrics.index('emd'):]
    delta=pairs(cells,metrics)
    write('per_replicate',cells.values())
    write('per_round',wide)
    write('paired_differences',delta)
    write('summary',aggregate(cells.values(),['dataset','method','variant'],metrics))
    write('paired_summary',aggregate(delta,['dataset','topic','left','right'],[f.replace('_pct','_pp') for f in metrics]))
    write('width',width)
    write('width_paired',[dict(dataset=d,rep=r,**{k.replace('_pct','_pp'):diff(a[k],b[k]) for k in ['r1_matched','narrow_matched','other_matched','r40_all_post_pct','r40_shift_post_pct','r40_all_pre_pct']})
          for d in ('har','cifar') for r in REPS
          for a,b in [[next(x for x in width if (x['dataset'],x['rep'],x['variant'])==(d,r,v)) for v in ('base','global')]]])
    return cells,byrun,width,dict(cells=receipt,trajectories=len(cells),paired_comparisons=len(delta),
        logical_rounds=len(wide),logical_client_records=sum(x['participants'] for x in wide),
        executed_rounds=len(timestamps),executed_client_rounds=sum(x['participants'] for x in wide if not x['reused']),
        width_pairs_sha256={f'{ds}-r{r}':hashlib.sha256(json.dumps(h,sort_keys=True).encode()).hexdigest() for (ds,r),h in sig.items()})

def width_report(rows):
    lines=[]
    for ds in ('har','cifar'):
        for v in ('base','global'):
            data=[x for x in rows if x['dataset']==ds and x['variant']==v]
            seq=lambda k:' / '.join(str(a[k]) for a in data)
            lines.append([ds.upper(),'档内中心化' if v=='base' else '全局中心化',seq('r1_matched'),seq('narrow_matched'),
                         seq('other_matched'),fmt(mean(a['r40_all_pre_pct'] for a in data)),fmt(mean(a['r40_all_post_pct'] for a in data)),
                         fmt(mean(a['r40_shift_post_pct'] for a in data))])
    return '\n\n'.join(['## Step 21B　首轮宽度去偏',
      '两个分支均使用 Unified，R1 每名客户端上传权重哈希逐一相等。仅改变 conv1 的中心化范围，分类头都做全局中心化。每次用全部 30 人求一次最优域匹配，窄档与其余档沿用该映射。多解取字典序第一项，可能范围见 width.csv。计数依次是 rep0、rep1、rep2，准确率是三次均值。',
      table(['数据','conv1','匹配 /30','ρ=0.75 /7','其他 /23','R40 全体 Pre %','全体 Post %','漂移 Post %'],lines)])

def routing_report(cells):
    dest=[a for a in readcsv(OUT/'route_summary.csv') if a['cohort']=='shift' and a['scope']=='all' and a['width']=='all']
    records=[];lines=[]
    for ds in ('har','cifar'):
        for m in CORE[:2]:
            for v in ('base','min','stay'):
                group=[]
                for r in REPS:
                    cell=cells[key(ds,r,m,v)]
                    track=next(x for x in dest if (x['dataset'],int(x['rep']),x['method'],x['variant'])==(ds,r,m,v))
                    row={k:x for k,x in cell.items() if k in ('run','dataset','method','rep','variant') or
                         (k.startswith(('r22_','r40_')) and any(g in k for g in ('all','shift','control')))}
                    row.update({k:int(track[k]) for k in ('arrived','need','already','departed','alarms','wrong_move','wrong_stay','missed')})
                    records.append(row);group.append(row)
                def duo(seg,cohort):
                    return ' / '.join(fmt(mean(a[f'{seg}_{cohort}_{s}_pct'] for a in group)) for s in ('pre','post'))
                def event(n,d):return str(sum(a[n] for a in group))+'/'+str(sum(a[d] for a in group))
                lines.append([ds.upper(),NAMES[m],V[v],fmt(mean(a['r22_shift_pre_pct'] for a in group)),duo('r22_40','shift'),
                              duo('r22_40','control'),duo('r40','shift'),duo('r40','control'),duo('r40','all'),event('arrived','need'),event('departed','already')])
    write('routing_accuracy',records)
    return '\n\n'.join(['## Step 21B　同一 R20 状态下的选簇对照',
     '每对三条轨迹共享前 20 轮。复制模型、个人代理、缓存、历史、冷却状态及随机数状态后，逐人核对 R21 上传、告警、候选余弦和残差。R21 起每次告警按所属规则选择目标，三种规则都计算全部候选、执行相同重置。后续告警允许自然分化。平局保留原簇。',
     '准确率单位为 %，双值按 Pre / Post 排列。各次等权平均。末两列是三次漂移组中的正确到达 / 需迁移人数与错误迁出 / 原在目标簇人数，包含所有告警机会。目标簇按各自 R20 的域匹配固定。分母为零表示该事件没有风险人群。',
     table(['数据','映射','选簇','R22 漂移 Pre','R22–40 漂移','R22–40 对照','R40 漂移','R40 对照','R40 全体','到达','误出'],lines)])

def supplemental(cells,byrun):
    opt=[];lines=[]
    for m in CORE[:2]:
        for v in ('val','sgd'):
            x,y=[cells[key('har',0,m,v+l)] for l in ['01','100']]
            opt.extend([x,y])
            a,b=x['r21_40_all_post_pct'],y['r21_40_all_post_pct']
            lines.append([NAMES[m],'Adam' if v=='val' else 'SGD',fmt(a),fmt(b),fmt(a-b)])
    write('optimizer',opt)
    d=RES/'cifar-r0-clusflot-two'
    cfg=read(d/'config.json');cohorts=cfg['shifts']
    log=[json.loads(s)['clients'] for s in (d/'clients.jsonl').read_bytes().splitlines()]
    details=[];stages=[]
    for onset,ids in cohorts.items():
        t=int(onset)
        for j,people in enumerate(log,1):
            members=[people[str(i)] for i in ids]
            details.append(dict(cohort_start=t,round=j,n=len(ids),in_new_domain=sum(p['shifted'] for p in members),
                      alarms=sum(p['triggered'] for p in members),moves=sum(p['migrated'] for p in members),
                      pre_pct=mean(p['pre']['accuracy'] for p in members)*100,post_pct=mean(p['post']['accuracy'] for p in members)*100))
        a=details[-41+t]
        stages.append([f'R{t}',', '.join(map(str,ids)),str(a['alarms'])+'/'+str(len(ids)),a['moves'],fmt(a['pre_pct']),fmt(a['post_pct']),fmt(details[-1]['post_pct'])])
    write('staggered',details)
    return '\n\n'.join(['## 补充诊断',
    'HAR rep0 仅用训练内验证集，表中是 R21–40 全体 Post 均值。两种优化器学习率均为 0.002。SGD 沿用运行库的动量 0.9 和权重衰减 0.0005，Adam 使用原默认值。Adam 两格复用网格。该对照比较两套优化器配置，无法单独归因给某一项，未参与选参。',
    table(['方法','优化器','λ=0.01 %','λ=1 %','前者减后者 pp'],lines),
    'CIFAR-10 rep0 的 Unified 沿用九人名单，分 4 人与 5 人两批永久切换。按各批实际开始轮统计。两次时点恰逢周期刷新，不用于估计漂移独立开销。',
    table(['开始轮','客户端','当轮检出','当轮迁移','当轮 Pre %','当轮 Post %','本批 R40 Post %'],stages)])
def check_environment():
    expected=read(ROOT/'locks/cifar/worker.json')
    for name,h in expected['runtime'].items():check(digest(ROOT/'runtime'/name)==h,name)
    for name,h in read(ROOT/'locks/cifar/batch.json').items():check(digest(ROOT/'locks/cifar'/name)==h,name)
    check(digest(ROOT/'run19.py')==expected['worker_sha256'],'allocator')
    check(digest(ROOT/'har_split_clean.json')=='634a02ad6637be1aa72c0980a21512c2099b9b92a85da31c5576791096656e46','HAR split')
    return dict(**expected['environment'],gpu_uuid_sha256=expected['gpu_uuid_sha256'])

def skim():
    env=check_environment()
    p=RES/'selection'/'selection.json'
    selection=read(p)['selected'] if p.exists() else None
    counts=Counter()
    for ds,r,m,v in matrix():
        d=RES/key(ds,r,m,v)
        if not (d/'summary.json').exists() or (ds=='har' and not selection and v not in GRID):continue
        eval_cell(ds,r,m,v,selection,env)
        counts[(ds,r)]+=1
    print('Validated cell receipts',counts)
def replay():
    original=ROOT/'reference19'
    checks=read(original/'checksums.json')
    rows=[]
    for r in REPS:
        for m in CORE[:2]:
            src=original/f'rep{r}-{m}.csv'
            check(digest(src)==checks[src.stem],'Step19 reference')
            old=readcsv(src)
            new=readcsv(RES/key('cifar',r,m,'base')/'rounds.csv')
            cols=['macro_accuracy_pre','macro_accuracy','shift_group_accuracy_pre','shift_group_accuracy','control_accuracy','triggered','migrated','emd_solves']
            eq={k:sum(float(a[k])==float(b[k]) for a,b in zip(old,new,strict=True)) for k in cols}
            rows.append(dict(rep=r,method=m,rounds=len(old),**eq))
    write('step19_replay',rows)
    return rows

def synopsis(cells,chosen):
    data=[]
    for ds in ('har','cifar'):
        for m in ('prefix','hybrid','clusflot'):
            a=[cells[key(ds,r,m,'base')] for r in REPS]
            def val(metric):
                x=[p[metric] for p in a]
                return f'{mean(x):.2f} ± {stdev(x):.2f}'
            data.append([ds.upper(),NAMES[m],chosen['prefix' if m=='prefix' else 'clusflot'] if ds=='har' else .01,
                       val('r22_shift_pre_pct'),val('r22_40_shift_post_pct'),val('r40_shift_post_pct'),
                       val('r40_control_post_pct'),val('r40_all_post_pct'),f"{mean(x['emd'] for x in a):.0f}",
                       f"{mean(x['server_s'] for x in a):.3f}"])
    return table(['数据','方法','λ','R22 漂移 Pre','R22–40 漂移 Post','R40 漂移 Post','R40 对照 Post','R40 全体 Post','EMD / 次实验','秒 / 轮'],data)

def main():
    import matched_report,routes,har_tables,trace_report,partial_report,server_report
    OUT.mkdir(exist_ok=True)
    env=check_environment()
    t,ta=trace_report.analyze(RES,OUT)
    h,ha=har_tables.analyze(RES,OUT)
    ref=replay()
    sel=read(RES/'selection'/'selection.json')['selected']
    cells,byrun,width,proof=assemble(sel,env)
    b,ba=routes.analyze(RES,OUT)
    online,eq=matched_report.analyze(RES,OUT)
    probes={}
    for directory in sorted(RES.glob('probe*')):
        f=directory/'signals.jsonl'
        lines=f.read_bytes().splitlines()
        conf=read(directory/'config.json')
        check(len(lines)==21 and conf['environment']==env and conf['evaluation']=='disabled' and
              conf['runner_sha256']==digest(ROOT/'matched21.py'),'training-only trace')
        e=0
        for j,line in enumerate(lines,1):
            rec=json.loads(line)
            check(rec['round']==j and len(rec['clients'])==30 and
                  all(not set(p).intersection(('pre','post','accuracy','loss')) for p in rec['clients'].values()),'calibration isolation')
            e+=sum(p['emd_solves'] for p in rec['clients'].values())
        probes[directory.name]=dict(rounds=21,client_rounds=630,signals_sha256=digest(f),emd=e)
    w=width_report(width)
    rr=routing_report(cells)
    s,sa=server_report.analyze(RES,OUT)
    p,pa=partial_report.analyze(RES,OUT)
    x=supplemental(cells,byrun)
    logs={}
    for f in sorted(RES.glob('*.log')):
        text=f.read_text(encoding='utf8',errors='replace')
        for a,bsha in re.findall(r'^DONE ([a-z0-9-]+) ([a-f0-9]{64})$',text,re.M):
            check(logs.setdefault(a,bsha)==bsha,'conflicting worker receipts')
    expected=set(cells)|{'trace','selection','operating'}|set(probes)
    check(expected<=logs.keys(),'worker receipts missing '+str(expected-logs.keys()))
    sections={'trace_report':t,'har_report':h,'routing_report':rr,'detector_report':b,'matched_report':online,
              'width_report':w,'server_report':s,'partial_report':p,'supplemental':x}
    for name,content in sections.items():(OUT/(name+'.md')).write_text(content.strip()+'\n',encoding='utf8')
    check(all(z['rounds']==40 and all(z[k]==40 for k in z if k not in ('rep','method','rounds')) for z in ref),'Step 19 replay')
    check(len(cells)==138 and len(eq)==6 and len(probes)>=1 and len(ba['common_hits'])==2,'incomplete')
    audit=dict(passed=True,step19_replay=ref,online_matched=eq,training_only_probes=probes,environment=env,selection=sel,trace=ta,har=ha,branches=ba,
               servers=sa,participation=pa,**proof,outer_split_sha256=digest(ROOT/'har_split_clean.json'),
               program_hashes={p.name:digest(p) for p in ROOT.glob('*.py')},
               worker_zip_receipts=logs,locks={p.relative_to(ROOT).as_posix():digest(p) for p in (ROOT/'locks').rglob('*') if p.is_file()},
               tables={f.name:digest(f) for f in OUT.iterdir() if f.is_file() and not f.name.startswith('.')})
    dump(ROOT/'integrity.json',audit)
    head=f"""# ClusFLOT · Step 21 与 Step 22 外审复验

## 主要结果

下表给出正常 R21 突变、全参与的三次配对均值与样本标准差，准确率单位为 %。EMD 和服务端耗时为三次运行的均值。Full 表示 ClusFLOT-Unified，Prefix 表示 Clustered-Prefix，Hybrid 仅给最窄档使用 OT。

{synopsis(cells,sel)}

## 口径与复核

- 同一台 NVIDIA GeForce RTX 5060 Ti，PyTorch 2.9.1+cu128，POT 0.9.7.post1，沿用 Step 19 的环境和物理设备标识哈希。POT 是 0.9.7 的 post1 补丁版。HAR 用 Adam 0.002、batch 64，CIFAR-10 用 GroupNorm、SGD 0.01、动量 0.9、权重衰减 0.0005、batch 128。常规实验均为每轮 3 个本地 epoch。
- HAR 从 7,954 个训练窗内部划出 1,430 个验证窗，保留 6,164 个拟合窗，隔离 360 个边界窗。每人 6 类齐全，双向半窗及整窗匹配均为零。用三次验证轨迹的 R21–40 全体 Post 宏平均选 λ，完全相同时取较小值。选参文件冻结后才进入 HAR 测试阶段。测试协议用全量 7,954 个训练窗与 1,985 个测试窗。CIFAR-10 直接复用 Step 19 配对锁。
- 常规三次重复按 rep0、rep1、rep2 排列。客户端内正确数除以评估窗数，轮内对参与者等权，多轮再对轮等权。样本标准差以配对重复为单位，单次诊断只报观测值。静态表中的漂移组指配对突变场景预先指定的九人，在静态轨迹中没有切换。没有合格机会的指标留空。
- 正常突变发生在 R21。R21 Post 是当轮本地训练后、服务端作出响应前的结果，R22 Pre 才能反映上一轮选簇后的直接下发效果。服务端计时为 dispatch 加 receive，不含客户端训练、日志、快照和实际网络传输。
- 共 {proof['trajectories']} 条 40 轮轨迹、{proof['logical_client_records']:,} 条逻辑客户端记录。前 20 轮有共享，去重后实际执行 {proof['executed_rounds']:,} 个联邦轮次、{proof['executed_client_rounds']:,} 个客户端轮次。另有 6 条 6 轮数值追踪，共 1,080 条客户端记录。另有 {len(probes)} 条 21 轮训练侧门限校准轨迹，不进入准确率或计时均值。单次、重复观测和共用前缀均不充当额外独立样本。
- [逐次汇总](tables/per_replicate.csv) · [配对差](tables/paired_differences.csv) · [配对统计](tables/paired_summary.csv) · [逐轮耗时](tables/per_round.csv) · [审计](integrity.json)。总表中 pct 为百分数，pp 为相减后的百分点差。分表的比例列以各表说明为准。
"""
    note=ROOT/'findings.md'
    if note.exists():head=head.replace('## 口径与复核',note.read_text(encoding='utf8')+'\n\n## 口径与复核')
    def rebase(text):
        return re.sub(r'\]\(([A-Za-z0-9_.-]+\.(?:md|csv|json|svg))\)',r'](tables/\1)',text.strip())
    doc='\n\n'.join([head,*[rebase(z) for z in [t,rr,b,online,w,h,s,p,x]]])+'\n'
    for relative in re.findall(r'\]\(([^)]+)\)',doc):
        if relative.endswith(('.svg','.csv','.json','.md')):check((ROOT/relative).is_file(),relative)
    (ROOT/'report.md').write_text(doc,encoding='utf8')
    print('OK',len(cells),'cells',proof['executed_rounds'],'rounds',len(audit['tables']),'tables')
if __name__=='__main__':
    if '--partial' in sys.argv:skim()
    else:main()
