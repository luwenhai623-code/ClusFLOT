"""Offline Step 24A analysis. Replay policies before attaching evaluation domains.

The unit of replication is a complete draw. All accuracy values start from
integer client test counts. No report computation is imported by a trainer.
"""
from collections import Counter
import csv
from hashlib import sha256
from itertools import permutations
import json
import math
from pathlib import Path
from statistics import mean, pstdev, stdev

IDS = tuple(str(i) for i in range(1, 31))
BASE = 'direction'
CROSS = 'confirm2_cross'
FROZEN = 'confirm2_frozen_tau'
RULES = dict(base=BASE, single_tau=FROZEN, wave=BASE, wave_cross=CROSS, wave_tau=FROZEN)
LABELS = {BASE:'Base', CROSS:'Cross', FROZEN:'Frozen-τ'}
FILES = ('config.json', 'rounds.csv', 'clients.jsonl')
CLEAN = '634a02ad6637be1aa72c0980a21512c2099b9b92a85da31c5576791096656e46'
KERNEL = '36684fa68cbaefc7d4dbce3620c42db6493d1c35470fdd01a952ac39666f063f'
KEYS = ('dataset','scope','rep','seed','onset','rule','run')


def check(ok, what):
    if not ok:
        raise ValueError('24A '+what)


def close(a,b,what):
    check(a==b if a is None or b is None else math.isclose(float(a),float(b),abs_tol=1e-11,rel_tol=1e-11),what)


def read(path):
    return json.loads(path.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def signature(obj):
    return sha256((json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()).hexdigest()


def write(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def ratio(a,b):
    return 100*a/b if b else None


def standard(history):
    if len(history)<5:
        return None
    mu=mean(history[-5:])
    return mu+2*max(pstdev(history[-5:]),.08*mu,1.e-6)


def replay(p, t, prior, policy, vision, tag):
    """Replay one server decision without true classes, offsets or test scores.

    The kernel uses a constant cold-start age of three until the first reset.
    Pending status itself supplies eligibility in the frozen-threshold arm.
    """
    src,history,last,pending=prior
    check(p['source_cluster']==p['score_cluster']==src and p['cluster'] in range(3),tag+' cluster')
    check(p['rule']==policy and p['score_kind']=='composite',tag+' policy')
    age=3 if last is None else t-last-1
    check(p['migration_age']==age and p['reset_applied'] is (age==0),tag+' reset')
    close(p['dispatch_alpha'],.9 if age==0 else (.7 if vision else .5),tag+' dispatch')
    score=.5*(p['transport_cost']+1.-p['direction_cosine'])
    close(p['cost'],score,tag+' score')
    frozen=policy==FROZEN and pending is not None
    normal=standard(history)
    tau=pending[0] if frozen else normal
    close(p['threshold'],tau,tag+' threshold')
    if frozen:
        check(p['threshold']==pending[0],tag+' exact threshold')
    eligible=frozen or (tau is not None and age>=3)
    alarm=eligible and score>p['threshold']
    check(p['eligible'] is eligible and p['triggered'] is alarm,tag+' alarm')
    sims={int(k):v for k,v in p['candidate_similarities'].items()}
    distances={int(k):v for k,v in p['candidate_residuals'].items()}
    check(set(sims)==set(distances)==(set(range(3)) if alarm else set()),tag+' candidates')
    check(all(math.isfinite(v) for v in (*sims.values(),*distances.values())),tag+' candidate score')
    order=[src]+[k for k in range(3) if k!=src]
    proposal=max(order,key=sims.__getitem__) if alarm else None
    cross=alarm and proposal!=src
    deferred=policy!=BASE and cross and pending is None
    confirmed=cross and pending is not None
    reset=alarm and not deferred
    previous=pending[1] if pending is not None else None
    same=(proposal==previous) if confirmed else None
    if policy!=BASE:
        check((p['proposal'],p['previous_target'],p['pending_target'])==
              (proposal,previous,proposal if deferred else None),tag+' targets')
        check(p['deferred'] is deferred and p['confirmed'] is confirmed,tag+' confirmation')
    if policy==FROZEN:
        check(p['frozen_threshold_used'] is frozen and p['expired'] is (frozen and not alarm)
              and p['same_target'] is same,tag+' expiry / same target')
        close(p['standard_threshold'],normal,tag+' standard threshold')
    check(p['proxy_reset_queued'] is reset,tag+' queued')
    dst=p['cluster']
    if t>1:
        check(dst==(proposal if reset else src),tag+' destination')
    check(p['migrated'] is (t>1 and src!=dst),tag+' move')
    scheduled=(t-1)%5==0
    check(p['ot_active'] and p['scheduled'] is scheduled and
          p['emd_solves']==(4 if vision else 2)*(3 if alarm else int(scheduled)),tag+' EMD')
    # Expose the same observables for older records that did not log proposals.
    p['_proposal']=proposal
    p['_standard']=p['standard_threshold'] if policy==FROZEN else p['threshold']
    p['_cross']=cross
    p['_same']=same
    p['_deferred']=deferred
    p['_confirmed']=confirmed
    p['_frozen']=frozen
    # Pending confirmation cannot last more than one observation, even on a miss.
    return dst,([] if reset else (history+[score])[-5:]),(t if reset else last),(
        (p['threshold'],proposal) if deferred else None)


def cohorts(cfg,wave):
    changed=set(map(str,cfg['shifted_subjects']))
    check(len(changed)==9 and changed<=set(IDS),'cohort')
    if wave:
        groups={int(k):tuple(sorted(map(str,f),key=int)) for k,f in cfg['shifts'].items()}
        check(set(groups)=={16,26} and len(groups[16])==4 and len(groups[26])==5 and
              changed==set(groups[16]+groups[26]),'wave roster')
    else:
        groups={21:tuple(sorted(changed,key=int))}
    return groups,tuple(i for i in IDS if i not in changed)


def macro(log,people,side,lo,hi=None):
    return 100*mean(log[t][i][side]['correct']/log[t][i][side]['samples']
                    for t in range(lo,(hi if hi is not None else lo)+1) for i in people)


def inspect(root,ds,r,variant):
    """Verify a raw trajectory and derive policy-only events for subsequent scoring."""
    name=f'{ds}-r{r}-clusflot-{variant}'
    wave=variant.startswith('wave')
    policy=RULES[variant]
    archive=variant=='base' or (variant in ('wave','wave_cross') and (ds=='har' or r==0))
    path=root/('reference' if archive else 'results')/name
    vision=ds=='cifar'
    meta=read(path/'summary.json')
    check(set(meta['files'])==set(FILES),name+' manifests')
    for f,h in meta['files'].items():
        check(digest(path/f)==h,name+' raw file '+f)
    if archive:
        receipt=read(root/'source24.json')['files']
        for f in (*FILES,'summary.json'):
            check(receipt[f'reference/{name}/{f}']['sha256']==digest(path/f),name+' frozen log')
    c=read(path/'config.json')
    p=(root/'frozen' if r<3 else root)/'locks'/ds/f'rep{r}.json'
    lock=read(p)
    hw=read(root/'frozen/locks/cifar/worker.json')
    env=dict(**hw['environment'],gpu_uuid_sha256=hw['gpu_uuid_sha256'])
    check(all(c['environment'][k]==v for k,v in env.items()),name+' environment')
    check(c['lock_sha256']==digest(p) and c['files']['mechanism.py']==KERNEL,name+' lock')
    for k in ('pruning_rates','initial_label_offsets','post_shift_label_offsets','shifted_subjects'):
        check(c[k]==lock[k],name+' '+k)
    if vision:
        check(c['initial_model_sha256']==lock['initial_model_sha256'],name+' init')
    else:
        check(c['manifest_sha256']==CLEAN and c['validation_sha256']==lock['validation_manifest_sha256'],
              name+' HAR split')
    fixed=dict(rep=r,dataset=ds,seed=r+42,rounds=40,local_epochs=3,method='clusflot',arm='clusflot',
               batch_size=128 if vision else 64,drift_after=15 if wave else 20,variant=variant,
               score='composite',center=True,q=1.,evaluation='test',alpha=.7 if vision else .5,
               sar_lambda=.01 if vision else 0.,lr=.01 if vision else .002,optimizer='sgd' if vision else 'adam',
               scenario='feature-drift' if vision else 'drift')
    if not archive:
        code={f:digest(root/f) for f in ('mech24.py','mech23.py','locks23.py','run24.py','source24.json')}
        fixed.update(step='24A',cluster_count=3,policy_start=1,mode='strict-hw',
                     runner_sha256=code['run24.py'],intervention_sha256=code['mech24.py'],code24=code,
                     policy='base' if policy==BASE else policy)
    for field,value in fixed.items():
        check(c[field]==value,name+' '+field)
    groups,controls=cohorts(c,wave)
    changed={i:t for t,f in groups.items() for i in f}
    with (path/'rounds.csv').open(encoding='utf-8-sig',newline='') as fh:
        rows=list(csv.DictReader(fh))
    lines=(path/'clients.jsonl').read_bytes().splitlines()
    check(len(lines)==len(rows)==40,name+' length')
    state={i:(0,[],None,None) for i in IDS}
    log,sizes,times={},{},[]
    for t,(raw,row) in enumerate(zip(lines,rows),1):
        tag=f'{name} R{t}'
        entry=json.loads(raw)
        log[t]=people=entry['clients']
        check(entry['round']==int(row['round'])==t and set(people)==set(IDS) and int(row['clients'])==30,
              tag+' coverage')
        for i,p in people.items():
            key=tag+' #'+i
            state[i]=replay(p,t,state[i],policy,vision,key)
            is_shifted=t>=changed.get(i,41)
            domain=lock['post_shift_label_offsets' if is_shifted else 'initial_label_offsets'][i]
            check((p['shifted'],p['label_offset'],p['rho'],p['in_shift_group'])==
                  (is_shifted,domain,lock['pruning_rates'][i],i in changed),key+' roster')
            n=p['pre']['samples']
            check(n>0 and sizes.setdefault(i,n)==n,key+' samples')
            for side in ('pre','post'):
                obs=p[side]
                check(obs['samples']==n and 0<=obs['correct']<=n,key+' correct count')
                close(obs['accuracy'],obs['correct']/n,key+' accuracy')
            tr=p['training']
            check(tr['examples_seen']==3*tr['samples'] and tr['migration_age']==p['migration_age'],key+' training')
            close(tr['sar_weight'],c['sar_lambda']*p['rho']*min(1,p['migration_age']/3),key+' SAR')
        for field,ids,side in [('macro_accuracy',IDS,'post'),('macro_accuracy_pre',IDS,'pre'),
                               ('shift_group_accuracy',changed,'post'),('shift_group_accuracy_pre',changed,'pre'),
                               ('control_accuracy',controls,'post')]:
            close(row[field],macro(log,ids,side,t)/100,tag+' '+field)
        for k in ('triggered','migrated','emd_solves'):
            check(int(row[k])==sum(p[k] for p in people.values()),tag+' '+k)
        check(int(row['emd_solves'])==int(row['actual_emd']),tag+' EMD count')
        duration=float(row['dispatch_s'])+float(row['receive_s'])
        check(duration>0,tag+' time')
        close(row['server_s'],duration,tag+' time sum')
        times.append(duration)
    check(sum(sizes.values())==(10000 if vision else 1985),name+' test denominators')
    calls=sum(int(row['actual_emd']) for row in rows)
    check(meta['actual_emd']==calls,name+' EMD totals')
    close(meta['accuracy'],macro(log,IDS,'post',40)/100,name+' R40')
    close(meta['mean_post_21_40'],macro(log,IDS,'post',21,40)/100,name+' R21–40')
    close(meta['server_mean_s'],mean(times),name+' mean time')
    initial={i:[p['r1_upload_sha256'],p['cluster']] for i,p in log[1].items()}
    receipt=dict(archived=archive,summary_sha256=digest(path/'summary.json'),lock_sha256=c['lock_sha256'],
                 initial_model_sha256=c['initial_model_sha256'],r1_assignments_sha256=signature(initial),
                 controls=len(controls),groups=groups,rule=policy,actual_emd=calls,
                 deferred=sum(p['_deferred'] for z in log.values() for p in z.values()),
                 pending_at_r40=sum(p['_deferred'] for p in log[40].values()),
                 pending_observed=sum(p['_deferred'] for t in range(1,40) for p in log[t].values()),
                 confirmed=sum(p['_confirmed'] for z in log.values() for p in z.values()),
                 frozen_thresholds_applied=sum(p['_frozen'] for z in log.values() for p in z.values()))
    check(receipt['frozen_thresholds_applied']==(receipt['pending_observed'] if policy==FROZEN else 0),
          name+' frozen lifetime')
    return log,groups,controls,dict(total_emd=calls,server_r2_40_mean_s=mean(times[1:]),
                                     server_r2_40_peak_s=max(times[1:])),receipt


def match(snapshot):
    """The pre-onset permutation maximizing cluster/domain agreement, then lexical tie-break."""
    counts=Counter((p['cluster'],p['label_offset']) for p in snapshot.values())
    scores={perm:sum(counts[k,perm[k]] for k in range(3)) for perm in permutations(range(3))}
    best=max(scores.values())
    opts=[p for p,s in scores.items() if s==best]
    return dict(target_by_domain=tuple(opts[0].index(d) for d in range(3)),
                matched=best,optimal_count=len(opts),
                target_tie=tuple(len({p.index(d) for p in opts})>1 for d in range(3)),
                contingency=[[counts[k,d] for d in range(3)] for k in range(3)])


def reach(src,dst0,dst1,target):
    """Only those needing to switch can be credited for reaching a new target."""
    needed=src!=target
    return dict(target=target,need=needed,arrival_first=needed and dst0==target,
                arrival_within2=needed and target in (dst0,dst1),retained2=needed and dst1==target,
                wrong_exit=not needed and (dst0!=target or dst1!=target),at_target_end=dst1==target)


def delayed(first,second):
    """Both decision boundaries on the same second-round score, conditional on deferral."""
    waiting=first['_deferred']
    old=first['threshold'] if waiting else None
    normal=second['_standard']
    score=second['cost']
    confirmed=waiting and second['_confirmed']
    return dict(deferred=waiting,next_score=score,previous_tau=old,standard_next_tau=normal,
                used_next_tau=second['threshold'],next_frozen_used=second['_frozen'],
                next_over_frozen=score>old if waiting else None,
                next_over_rolling=score>normal if waiting else None,
                next_alarm=second['triggered'],next_confirmed=confirmed,
                same_target=second['_same'] if confirmed else None,
                next_return_source=waiting and second['triggered'] and not second['_cross'],
                next_expired=waiting and not second['triggered'])


def details(log,i,start,primary,anchor):
    first,second=log[start][i],log[start+1][i]
    src=first['source_cluster']
    d0,d1=first['cluster'],second['cluster']
    domain=first['label_offset']
    check(src==log[start-1][i]['cluster'] and second['source_cluster']==d0,'route continuity')
    now=reach(src,d0,d1,primary['target_by_domain'][domain])
    fixed=reach(src,d0,d1,anchor['target_by_domain'][domain])
    return dict(client=int(i),rho=first['rho'],domain_before=log[start-1][i]['label_offset'],
                domain_after=domain,source=src,first_dst=d0,second_dst=d1,
                eligible=first['eligible'],first_alarm=first['triggered'],
                hit_within2=first['triggered'] or second['triggered'],
                first_cost=first['cost'],first_tau=first['threshold'],
                proposal=first['_proposal'],next_proposal=second['_proposal'],
                first_cross=first['_cross'],cross_within2=first['_cross'] or second['_cross'],
                first_move=first['migrated'],second_move=second['migrated'],move_within2=d0!=src or d1!=d0,
                first_confirmed=first['_confirmed'],
                **delayed(first,second),**now,
                target_tied=primary['target_tie'][domain],
                **{'fixed_'+k:v for k,v in fixed.items()},
                first_pre_pct=macro(log,[i],'pre',start),next_pre_pct=macro(log,[i],'pre',start+1),
                r40_post_pct=macro(log,[i],'post',40))


def count(log,ids,start,end,field):
    return sum(log[t][i][field] for t in range(start,end+1) for i in ids)


def event_panel(shift_details):
    def n(field):
        return sum(x[field] is True for x in shift_details)
    group=len(shift_details)
    deferred=n('deferred')
    confirmed=n('next_confirmed')
    required=n('need')
    within=n('arrival_within2')
    reset=n('next_return_source')
    expired=n('next_expired')
    check(deferred==confirmed+reset+expired,'confirmation totals')
    return dict(shift_n=group,first_eligible=n('eligible'),first_hits=n('first_alarm'),
                first_tpr_pct=ratio(n('first_alarm'),group),hit_within2=n('hit_within2'),
                first_cross_proposals=n('first_cross'),cross_proposed_within2=n('cross_within2'),
                first_deferred=deferred,next_over_frozen=n('next_over_frozen'),
                next_over_frozen_pct=ratio(n('next_over_frozen'),deferred),
                next_over_rolling=n('next_over_rolling'),next_over_rolling_pct=ratio(n('next_over_rolling'),deferred),
                next_alarm_deferred=confirmed+reset,next_confirmed=confirmed,
                next_confirmed_pct=ratio(confirmed,deferred),same_target_confirmed=n('same_target'),
                same_target_confirmed_pct=ratio(n('same_target'),confirmed),same_source_reset=reset,
                expired=expired,first_confirmed=n('first_confirmed'),
                first_moves=n('first_move'),next_moves=n('second_move'),
                moves_within2=n('move_within2'),moves_within2_pct=ratio(n('move_within2'),group),
                need=required,arrived_first=n('arrival_first'),arrived_within2=within,
                arrived_within2_pct=ratio(within,required),retained_end2=n('retained2'),
                wrong_exits=n('wrong_exit'),already_target=group-required,at_target_end2=n('at_target_end'),
                tied_target=n('target_tied'),fixed_need=n('fixed_need'),
                fixed_arrived_within2=n('fixed_arrival_within2'),
                fixed_arrived_within2_pct=ratio(n('fixed_arrival_within2'),n('fixed_need')))


def control_counts(log,ids,start,end,prefix):
    return {prefix+'_'+key:count(log,ids,start,end,field) for key,field in (
        ('eligible','eligible'),('alarms','triggered'),('moves','migrated'),
        ('deferrals','_deferred'),('confirmed','_confirmed'))}


def observation(log,groups,controls,info,timing):
    t=info['onset']
    start=min(groups)
    primary,anchor=match(log[t-1]),match(log[start-1])
    ids=groups[t]
    details_list=[dict(**info,**details(log,i,t,primary,anchor)) for i in ids]
    row=dict(**info,**event_panel(details_list),**timing)
    if len(groups)==1:
        row.update(control_counts(log,controls,22,22,'r22_control'))
        row.update(control_counts(log,controls,22,40,'r22_40_control'))
        row.update(r23_control_pre_pct=macro(log,controls,'pre',23))
        for label,members in (('shift',ids),('control',controls),('all',IDS)):
            for which in ('pre','post'):
                row[f'r22_40_{label}_{which}_pct']=macro(log,members,which,22,40)
                row[f'r40_{label}_{which}_pct']=macro(log,members,which,40)
    else:
        end=25 if t==16 else 40
        clean=[i for i in IDS if not log[t][i]['shifted']]
        row.update(phase_end=end,phase_control_n=len(controls),phase_unshifted_n=len(clean))
        row.update(control_counts(log,controls,t,end,'phase_control'))
        row.update(control_counts(log,clean,t,end,'phase_unshifted'))
        for label,members in (('wave1',groups[16]),('wave2',groups[26]),('all',IDS),('control',controls)):
            row['r40_'+label+'_post_pct']=macro(log,members,'post',40)
    mapping=dict(**info,reference_round=t-1,matched=primary['matched'],optima=primary['optimal_count'],
                 assigned_targets=' '.join(map(str,primary['target_by_domain'])),
                 ambiguity=' '.join(str(int(x)) for x in primary['target_tie']),
                 counts_by_cluster_domain=json.dumps(primary['contingency'],separators=(',',':')),
                 fixed_reference_round=start-1,fixed_matched=anchor['matched'],
                 fixed_targets=' '.join(map(str,anchor['target_by_domain'])))
    return row,details_list,mapping


def pending_panel(log,groups,controls,info):
    pending=[]
    for t in range(1,41):
        for i in IDS:
            first=log[t][i]
            if not first['_deferred']:
                continue
            phase=next((start for start in groups if i in groups[start]),None)
            details=dict(**info,client=int(i),event_round=t,shift_start=phase,
                         control=i in controls,first_shifted=first['shifted'],source=first['source_cluster'],
                         proposal=first['_proposal'],score=first['cost'],right_censored=t==40)
            if t<40:
                second=log[t+1][i]
                details.update(next_proposal=second['_proposal'],**delayed(first,second))
                check(details['standard_next_tau']+1.e-11>=first['cost'],'five-point window bound')
                check(second['triggered']==details['next_over_frozen' if second['_frozen']
                                                     else 'next_over_rolling'],'pending threshold use')
            else:
                details.update(previous_tau=first['threshold'],deferred=True)
            pending.append(details)
    return pending


def paired(rows):
    pairs=[]
    keys=('dataset','scope','rep','seed','onset')
    indexed={tuple(x[k] for k in (*keys,'rule')):x for x in rows}
    for row in rows:
        if row['rule']!=FROZEN:
            continue
        identity={k:row[k] for k in keys}
        for control in ([BASE] if row['onset']==21 else [BASE,CROSS]):
            ref=indexed[(*identity.values(),control)]
            pair=dict(**identity,rule=FROZEN+' - '+control,run=row['run'],reference=ref['run'])
            for k,v in row.items():
                if k in KEYS or k=='phase_end':
                    continue
                field=k[:-4]+'_pp' if k.endswith('_pct') else k+'_diff'
                pair[field]=v-ref[k] if v is not None and ref[k] is not None else None
            pairs.append(pair)
    return pairs


def summarize(rows):
    panel={}
    for row in rows:
        key=row['dataset'],row['scope'],row['onset'],row['rule']
        panel.setdefault(key,[]).append(row)
    result=[]
    for (ds,scope,onset,policy),observations in panel.items():
        expected=(0,1,2) if scope=='rep0-2' else (3,4)
        check(tuple(x['rep'] for x in observations)==expected,'replicate order / coverage')
        for k in observations[0]:
            if k in (*KEYS,'phase_end','reference'):
                continue
            xs=[item[k] for item in observations if item[k] is not None]
            result.append(dict(dataset=ds,scope=scope,onset=onset,rule=policy,metric=k,
                               **{f'rep{r}':next((x[k] for x in observations if x['rep']==r),None)
                                  for r in range(5)},n=len(xs),replicates=len(observations),
                               mean=mean(xs) if xs else None,std=stdev(xs) if len(xs)>1 else None,
                               min=min(xs,default=None),max=max(xs,default=None)))
    return result


def _panel(rows):
    result={}
    for row in rows:
        key=row['dataset'],row['scope'],row['onset'],row['rule']
        result.setdefault(key,[]).append(row)
    return result


def _ratio(rows,num,den):
    a,b=sum(r[num] for r in rows),sum(r[den] for r in rows)
    return f'{a}/{b}' if b else '—'


def _values(rows,col,digits=2,signed=False):
    return ' / '.join(format(r[col],('+' if signed else '')+f'.{digits}f')
                      if r[col] is not None else '—' for r in rows)


def _stats(rows,col,digits=2,signed=False):
    xs=[r[col] for r in rows if r[col] is not None]
    if not xs:
        return '—'
    est=format(mean(xs),('+' if signed else '')+f'.{digits}f')
    return est+(f' ± {stdev(xs):.{digits}f}' if len(xs)>1 else '（1 次）')


def _source(ds,scope):
    return ('HAR' if ds=='har' else 'CIFAR-10')+' '+scope.replace('-','–')


def _label(policy):
    return ' − '.join(LABELS[k] for k in policy.split(' - '))


def _report(single,twowave,sdelta,tdelta,mappings):
    sgroups,wgroups=_panel(single),_panel(twowave)
    lines=['## 24A　待确认阈值只冻结一轮','',
           'Base 在报警时按方向立即选簇。Cross 延后首次跨簇提议，次轮按加入首报分数后的窗口判断。'
           'Frozen-τ 同样保留首报分数，仅次轮用首报阈值判断。两种确认策略都在 R1 启用，允许次轮改变目标。'
           '同簇报警直接排入重置队列。单波结果不使用从 R22 才开启保护的旧分支。','',
           '准确率单位为 %，配对差单位为百分点，均按重复等权计算并列出样本标准差。'
           '人数按指定重复组合计，表中“—”表示没有相应分母或不适用。逐次值按重复编号升序列出。','',
           '### 单波突变','',
           '首报为 R21 漂移客户报警数。跨簇提议指 R21 的非源簇提议。'
           '次轮两列在同一 R22 分数上，分别比较 R21 阈值和正常滚动后的阈值，分母都是 R21 延迟人数。'
           '确认指延迟后在 R22 实际跨簇，同目标以这些确认为分母。','',
           '|数据与重复|策略|首报|跨簇提议|延迟|次轮超旧阈值|次轮超滚动阈值|确认|同目标|两轮内换簇|两轮内正确到达 / 需换簇|',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    def mechanism(rows):
        def n(k):
            return sum(x[k] for x in rows)
        pairs=[_ratio(rows,'first_hits','shift_n'),n('first_cross_proposals'),n('first_deferred'),
               _ratio(rows,'next_over_frozen','first_deferred'),_ratio(rows,'next_over_rolling','first_deferred'),
               n('next_confirmed') if n('first_deferred') else '—',
               _ratio(rows,'same_target_confirmed','next_confirmed'),_ratio(rows,'moves_within2','shift_n'),
               _ratio(rows,'arrived_within2','need')]
        return '|'.join(map(str,pairs))
    for (ds,scope,t,policy),rows in sgroups.items():
        lines.append(f'|{_source(ds,scope)}|{_label(policy)}|{mechanism(rows)}|')
    lines+=['','|数据与重复|策略|R22 对照报警 / 合格|R22 对照误迁|R22–40 对照误迁|R23 对照 Pre|R40 全体 Post 逐次|R40 全体 Post|',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    for (ds,scope,t,policy),rows in sgroups.items():
        vals=[_ratio(rows,'r22_control_alarms','r22_control_eligible'),
              str(sum(x['r22_control_moves'] for x in rows)),str(sum(x['r22_40_control_moves'] for x in rows)),
              _stats(rows,'r23_control_pre_pct'),_values(rows,'r40_all_post_pct'),_stats(rows,'r40_all_post_pct')]
        lines.append('|'+_source(ds,scope)+'|'+_label(policy)+'|'+'|'.join(vals)+'|')
    lines+=['','|数据与重复|策略|R22–40 漂移 Pre / Post|R22–40 对照 Pre / Post|R22–40 全体 Pre / Post|R40 漂移 Pre / Post|R40 对照 Pre / Post|R40 全体 Pre / Post|',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    for (ds,scope,t,policy),rows in sgroups.items():
        cells=[' / '.join(_stats(rows,when+'_'+pop+'_'+side+'_pct') for side in ('pre','post'))
               for when in ('r22_40','r40') for pop in ('shift','control','all')]
        lines.append('|'+_source(ds,scope)+'|'+_label(policy)+'|'+'|'.join(cells)+'|')
    lines+=['','服务端耗时为下发与接收之和，去掉 R1，先逐轨迹取 39 轮均时与峰值，再按重复汇总。历史与新轨迹在同机不同批次执行。','',
            '|数据与重复|策略|总 EMD|均时（秒）|峰值（秒）|',
            '|---|---|---:|---:|---:|']
    for (ds,scope,t,policy),rows in sgroups.items():
        lines.append(f"|{_source(ds,scope)}|{_label(policy)}|{_stats(rows,'total_emd',1)}|"
                     f"{_stats(rows,'server_r2_40_mean_s',4)}|{_stats(rows,'server_r2_40_peak_s',4)}|")
    lines+=['','下表为 Frozen-τ 减 Base。每列保留差值方向，包括减退与持平。','',
            '|数据与重复|R22 对照误迁差逐次|R23 对照 Pre 差|R22–40 漂移 Post 差|R22–40 对照 Post 差|R40 全体 Post 差逐次|R40 全体 Post 差|',
            '|---|---:|---:|---:|---:|---:|---:|']
    for (ds,scope,t,policy),rows in _panel(sdelta).items():
        cells=[_values(rows,'r22_control_moves_diff',0,True)]
        cells+=[_stats(rows,k,2,True) for k in ('r23_control_pre_pp','r22_40_shift_post_pp','r22_40_control_post_pp')]
        cells.extend([_values(rows,'r40_all_post_pp',2,True),_stats(rows,'r40_all_post_pp',2,True)])
        lines.append('|'+_source(ds,scope)+'|'+'|'.join(cells)+'|')
    # Differences in direction are important even if the pooled mean is positive.
    lines+=['','|数据与重复|两轮内正确到达差（百分点，逐次）|差值均值 ± 标准差|R22–40 对照总误迁差逐次|均值 ± 标准差|',
            '|---|---:|---:|---:|---:|']
    for (ds,scope,_,_),rows in _panel(sdelta).items():
        cells=[_values(rows,'arrived_within2_pp',2,True),_stats(rows,'arrived_within2_pp',2,True),
               _values(rows,'r22_40_control_moves_diff',0,True),_stats(rows,'r22_40_control_moves_diff',2,True)]
        lines.append('|'+_source(ds,scope)+'|'+'|'.join(cells)+'|')
    lines+=['','[单波逐次结果](tables/confirm2_frozen_single.csv) · [单波汇总](tables/confirm2_frozen_single_summary.csv) · '
            '[单波配对差](tables/confirm2_frozen_single_paired.csv) · [逐人到达](tables/confirm2_frozen_single_clients.csv)','',
            '### R16 和 R26 双波漂移','',
            '两轮内指漂移当轮和紧接的一轮。两波的对照误迁分别在 R16–25、R26–40 统计，主口径是从未漂移的 21 人。'
            '明细另列当时尚未漂移者，第一波包含以后才漂移的 5 人。','',
            '|数据与波次|策略|首报|跨簇提议|延迟|次轮超旧阈值|次轮超滚动阈值|确认|同目标|两轮内换簇|两轮内正确到达 / 需换簇|阶段对照误迁|',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for (ds,scope,t,policy),rows in wgroups.items():
        lines.append(f"|{_source(ds,scope)} R{t}|{_label(policy)}|{mechanism(rows)}|"
                     f"{sum(x['phase_control_moves'] for x in rows)}|")
    lines+=['','对每种确认规则，分别把两波的首次延迟者合并。以下两种阈值在各自轨迹上只做同分数比较。'
            '一旦发生迁移或重置，后续训练轨迹可能分化，不能把两种策略后续的分数视为同一输入。','']
    for ds in ('har','cifar'):
        parts=[]
        for policy in (CROSS,FROZEN):
            group=[x for x in twowave if x['dataset']==ds and x['rule']==policy]
            frozen=_ratio(group,'next_over_frozen','first_deferred')
            standard=_ratio(group,'next_over_rolling','first_deferred')
            confirmed=_ratio(group,'next_confirmed','first_deferred')
            parts.append(f'{_label(policy)} 超首报阈值 {frozen}、超滚动阈值 {standard}、确认迁移 {confirmed}')
        lines.append('- '+_source(ds,'rep0-2')+'，'+'。'.join(parts)+'。')
    lines+=['','每条双波轨迹只在下表计一次。第一波和第二波的 Post 均在 R40 评估。','',
            '|数据与重复|策略|第一波 Post|第二波 Post|全体 Post 逐次|全体 Post|',
            '|---|---|---:|---:|---:|---:|']
    for (ds,scope,t,policy),rows in wgroups.items():
        if t==16:
            cells=[_stats(rows,'r40_wave1_post_pct'),_stats(rows,'r40_wave2_post_pct'),
                   _values(rows,'r40_all_post_pct'),_stats(rows,'r40_all_post_pct')]
            lines.append('|'+_source(ds,scope)+'|'+_label(policy)+'|'+'|'.join(cells)+'|')
    lines+=['','|数据与重复|配对|第一波 Post 差|第二波 Post 差|全体 Post 差逐次|全体 Post 差|',
            '|---|---|---:|---:|---:|---:|']
    for (ds,scope,t,policy),rows in _panel(tdelta).items():
        if t==16:
            cells=[_stats(rows,'r40_wave1_post_pp',2,True),_stats(rows,'r40_wave2_post_pp',2,True),
                   _values(rows,'r40_all_post_pp',2,True),_stats(rows,'r40_all_post_pp',2,True)]
            lines.append('|'+_source(ds,scope)+'|'+_label(policy)+'|'+'|'.join(cells)+'|')
    lines+=['','|数据与波次|配对|正确到达差（百分点，逐次）|差值均值 ± 标准差|阶段对照误迁差逐次|均值 ± 标准差|',
            '|---|---|---:|---:|---:|---:|']
    for (ds,scope,t,policy),rows in _panel(tdelta).items():
        cells=[_values(rows,'arrived_within2_pp',2,True),_stats(rows,'arrived_within2_pp',2,True),
               _values(rows,'phase_control_moves_diff',0,True),_stats(rows,'phase_control_moves_diff',2,True)]
        lines.append(f'|{_source(ds,scope)} R{t}|{_label(policy)}|'+'|'.join(cells)+'|')
    lines+=['','域匹配仅用于事后评价。在每次漂移前一轮枚举 3! 种簇到域的排列，最大化当时 30 人的域匹配数，并列时按字典序取第一个。'
            '需要换簇指漂移前所在簇与新目标簇不同。正确到达指这批人中两轮内至少一次进入目标簇。'
            '跨策略的需换簇人数可能不同，配对比例按各自分母计算。明细同时给出次轮结束时仍在正确簇的人数。','']
    ties=sum(x['optima']>1 for x in mappings)
    lines.append(f'{len(mappings)} 个波次映射中有 {ties} 个存在并列最优解。'
                 '下表将第二波主口径（R25）与始终沿用 R15 映射的结果并列。')
    lines+=['','|数据与重复|策略|第二波正确到达 / 需换簇（R25）|同指标（固定 R15）|',
            '|---|---|---:|---:|']
    for (ds,scope,t,policy),rows in wgroups.items():
        if t==26:
            lines.append(f"|{_source(ds,scope)}|{_label(policy)}|{_ratio(rows,'arrived_within2','need')}|"
                         f"{_ratio(rows,'fixed_arrived_within2','fixed_need')}|")
    lines+=['','[双波逐次结果](tables/confirm2_frozen_twowave.csv) · [双波汇总](tables/confirm2_frozen_twowave_summary.csv) · '
            '[双波配对差](tables/confirm2_frozen_twowave_paired.csv) · [逐人到达](tables/confirm2_frozen_twowave_clients.csv) · '
            '[域匹配](tables/confirm2_frozen_mappings.csv) · [待确认事件](tables/confirm2_frozen_pending.csv)']
    return '\n'.join(lines)


def analyze(root:Path,out:Path):
    root,out=Path(root),Path(out)
    check(digest(root/'frozen/mechanism.py')==KERNEL,'kernel SHA')
    single,twowave,people1,people2=[],[],[],[]
    maps,pending=[],[]
    ledger={}
    for ds in ('har','cifar'):
        for r in range(5):
            scope='rep0-2' if r<3 else 'rep3-4'
            initial,rosters={},{}
            variants=['base','single_tau']+(['wave','wave_cross','wave_tau'] if r<3 else [])
            for variant in variants:
                key=f'{ds}-r{r}-clusflot-{variant}'
                log,groups,controls,sysinfo,receipt=inspect(root,ds,r,variant)
                ledger[key]=receipt
                for k in ('lock_sha256','initial_model_sha256','r1_assignments_sha256'):
                    check(initial.setdefault(k,receipt[k])==receipt[k],key+' paired '+k)
                wave=len(groups)==2
                check(rosters.setdefault(wave,groups)==groups,key+' paired wave clients')
                meta=dict(dataset=ds,scope=scope,rep=r,seed=42+r,rule=RULES[variant],run=key)
                pending.extend(pending_panel(log,groups,controls,meta))
                for t in sorted(groups):
                    row,detail,mapping=observation(log,groups,controls,dict(**meta,onset=t),sysinfo)
                    (twowave if wave else single).append(row)
                    (people2 if wave else people1).extend(detail)
                    maps.append(mapping)
    news=sum(not q['archived'] for q in ledger.values())
    check((len(ledger),news,len(single),len(twowave),len(people1),len(people2))==
          (38,20,20,36,180,162),'coverage')
    check(len(pending)==sum(q['deferred'] for q in ledger.values()),'pending receipt')
    output={}
    for tag,rows,persons in [('single',single,people1),('twowave',twowave,people2)]:
        pairs=paired(rows)
        check(len(pairs)==(10 if tag=='single' else 24),tag+' pair count')
        for suffix,table in [('',rows),('_clients',persons),('_summary',summarize(rows)),
                             ('_paired',pairs),('_paired_summary',summarize(pairs))]:
            output[tag+suffix]=table
    output['mappings']=maps
    columns=list(dict.fromkeys(k for item in pending for k in item))
    output['pending']=[{k:item.get(k) for k in columns} for item in pending]
    out.mkdir(exist_ok=True,parents=True)
    for name,rows in output.items():
        write(out/f'confirm2_frozen_{name}.csv',rows)
    report=_report(single,twowave,output['single_paired'],output['twowave_paired'],maps)
    audit=dict(passed=True,trajectories=len(ledger),new_runs=news,reused_runs=len(ledger)-news,
               participant_rounds=len(ledger)*1200,paired_initial_models_uploads_clusters=True,
               pending_events=len(pending),pending_right_censored=sum(x['right_censored'] for x in pending),
               one_round_expiry_replayed=True,rule_verified_from_r1=True,
               mapping='Permutation maximizing agreement on all 30 clients in the round preceding each onset. Lexicographic ties. Fixed pre-first-wave mapping as secondary.',
               tied_mappings=sum(x['optima']>1 for x in maps),
               csv_rows={f'confirm2_frozen_{k}.csv':len(v) for k,v in output.items()},runs=ledger)
    return report,audit
