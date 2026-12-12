"""Replay Step 18 at the participant/round level without training dependencies."""
import csv
import json
import math
from collections import Counter
from statistics import mean,pstdev
from matrix18 import ROOT, JOBS, DATA, REUSE, LOCK_SHA, HAR_SHA, digest, policy

IDS=list(map(str,range(1,31)))
ENV=dict(gpu='NVIDIA GeForce RTX 5060 Ti',torch='2.9.1+cu128',cuda='12.8',
         pot='0.9.7.post1',threads=1)


def read(path):
    return json.loads(path.read_bytes())


def check(ok,reason):
    if not ok:raise ValueError(reason)


def close(a,b,label):
    if a is None or b is None:
        check(a is b,label)
    else:
        check(math.isclose(float(a),float(b),rel_tol=1e-8,abs_tol=1e-9),f'{label} {a} vs {b}')


def csv_out(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def verify_files(results,partial):
    check(digest(ROOT/'locks.json')==LOCK_SHA,'locks')
    locks=read(ROOT/'locks.json')
    audit=read(ROOT/'audit.json')
    check(digest(ROOT/'har_split_clean.json')==HAR_SHA==audit['manifest_sha256'],'split')
    check(audit['passed'] and audit['subjects_all_six_both']==30 and
          audit['totals']==dict(train=7954,test=1985,discarded=360,pairs=532259,
                                test_front_train_back=0,test_back_train_front=0,
                                full_matches=0,affected_tests=0),'clean audit')
    check(all(audit['totals'][k]==v for k,v in read(ROOT/'independent_audit.json')['clean'].items()),'bit replay')
    if not partial or (results/'worker18.json').is_file():
        w=read(results/'worker18.json')
        check(w['audit']==audit and w['env']==ENV,'worker')
        paths=list((ROOT/'runtime').rglob('*.py'))+[ROOT/f for f in ('locks.json','ablate18.py','matrix18.py','run18.py')]
        check({p.relative_to(ROOT).as_posix():digest(p) for p in paths}==w['files'],'worker files')
    sources=read(ROOT/'reuse.json')
    check(set(sources)==REUSE,'reuse set')
    for key,info in sources.items():
        for f,h in info['files'].items():check(digest(results/key/f)==h,'changed reuse '+key+'/'+f)
    sizes={'har':{i:(a['train'],a['test']) for i,a in audit['clients'].items()}}
    counts=read(results/'cifar-full'/'config.json')['partition']['class_counts_by_client']
    sizes['cifar']={i:tuple(sum(counts[s][i]) for s in ('train','test')) for i in IDS}
    check(list(map(sum,zip(*sizes['cifar'].values())))==[50000,10000],'CIFAR budget')
    for ds,lock in locks.items():
        check(len(lock['r1_clusters'])==30 and set(lock['r1_clusters'].values())=={0,1,2},'partition')
        check(Counter(lock['pruning_rates'].values())=={0.:8,.25:8,.5:7,.75:7},'rates')
        check(lock['seed']==42 and lock['rounds']==40 and lock['local_epochs']==3 and lock['drift_after']==20,'budget')
        check(lock['shifted_subjects']==[2,7,9,11,18,22,27,28,29],'cohort')
    return locks,sizes,sources


def setup(key,c,lock):
    ds,arm=key.split('-',1)
    controls=policy(ds,arm)
    for k,v in lock.items():
        if k not in ('r1_clusters','r1_pre_correct'):check(c[k]==v,'configuration '+k)
    check(c.get('gpu',c.get('device_name'))==ENV['gpu'] and c['cuda']==ENV['cuda'] and
          c['torch']==ENV['torch'] and c['device']=='cuda','GPU mismatch')
    check(c['scenario']==('drift' if ds=='har' else 'feature-drift'),'scenario')
    check((c['optimizer'],c['lr'],c['batch_size'])==(('adam',.002,64) if ds=='har' else ('sgd',.01,128)),'optimizer')
    if ds=='cifar':check(c['optimizer_options']==dict(momentum=.9,weight_decay=.0005),'SGD')
    if key in REUSE:
        m=c.get('method_settings',c)
        for k,v in dict(alpha=controls['alpha'],sar_lambda=controls['sar_lambda'],window=5,kappa=2.,cache_period=5).items():
            check(m[k]==v,k)
        if ds=='har':
            check(m['direction']=='cluster_mean' and m['alignment']==controls['mapping'],'HAR control')
        else:
            check(m['cluster_mean_direction'] and m['active_conv1_direction'] and m['embedding_c'] and c['groupnorm'],'CIFAR control')
            check(m.get('online_detection',True) and m['ablation' if 'ablation' in m else 'warmup_linkage']==
                  ('ward' if arm=='full' else arm),'Day 5 control')
            check(m['downlink_projection']==('prefix' if arm=='prefix' else 'hard_injective'),'CIFAR map')
    else:
        check(c['key']==key and c['policy']==controls,'switches')
        check(c['detector']==dict(window=5,kappa=2.,relative_floor=.08,cooldown=3,refresh=5,
                    layers=[0,3,4] if ds=='cifar' else [0,1,2],reference='cluster_mean'),'detector')
    return controls


def replay(key,folder,lock,sizes):
    ds,arm=key.split('-',1)
    c=read(folder/'config.json')
    pol=setup(key,c,lock)
    summary=read(folder/'summary.json')
    logs=[json.loads(b) for b in (folder/'clients.jsonl').read_bytes().splitlines()]
    with (folder/'rounds.csv').open(encoding='utf8',newline='') as f:
        rows=list(csv.DictReader(f))
    check(len(logs)==len(rows)==summary['rounds_completed']==40,'rounds')
    drift=set(map(str,c['shifted_subjects']))
    narrow=[i for i in IDS if c['pruning_rates'][i]==.75]
    control=set(IDS)-drift
    check(len(narrow)==7 and len(drift)==9,'cohorts')
    last={i:[] for i in IDS}
    starts={}
    curves=[]
    alarms=[]
    correct=[]
    measured={'before':[],'control':[]}
    accuracy={i:[] for i in IDS}
    for t,(row,event) in enumerate(zip(rows,logs,strict=True),1):
        people=event['clients']
        check(t==event['round']==int(row['round']) and set(people)==set(IDS)
              and int(row['clients'])==30 and row['after_shift']==str(t>20),'round coverage')
        flags=0
        for i,p in people.items():
            train,test=sizes[i]
            offset=c['initial_label_offsets' if t<=20 else 'post_shift_label_offsets'][i]
            check((p['label_offset'],p['rho'],p['in_shift_group'],p['shifted'])==
                  (offset,c['pruning_rates'][i],i in drift,i in drift and t>20),'label or rate')
            if t==1:
                check(p['cluster']==lock['r1_clusters'][i] and
                      p['pre']['correct']==lock['r1_pre_correct'][i],'R1 assignment or predictions')
            tr=p['training']
            check(tr['examples_seen']==3*train and tr['steps']==3*math.ceil(train/c['batch_size']),'training steps')
            for side in ['pre','post']:
                a=p[side]
                check(0<=a['correct']<=a['samples']==test,'test budget')
                close(a['accuracy'],a['correct']/test,'local test')
            accuracy[i].append(p['post']['correct']/test)
            src=0 if t==1 else logs[t-2]['clients'][i]['cluster']
            moved= t>1 and src!=p['cluster']
            check(p['source_cluster']==src and p['migrated']==moved,'move')
            age=3 if i not in starts else t-starts[i]
            check(p['migration_age']==age,'alarm clock')
            alpha=.9 if age==0 and pol['reset'] else pol['alpha']
            gamma=min(age/3,1.) if pol['gated'] else 1.
            close(p['dispatch_alpha'],alpha,'alpha')
            close(tr['gamma_mig'],gamma,'gamma')
            close(tr['sar_weight'],pol['sar_lambda']*p['rho']*gamma,'lambda')
            if tr['sar_weight']==0:close(tr['sar_loss'],0,'penalty')
            history=last[i]
            threshold=None
            if len(history)==5:
                mu=mean(history)
                threshold=mu+2*max(pstdev(history),.08*mu,1.e-6)
            close(p['threshold'],threshold,'threshold')
            eligible=threshold is not None and age>=3
            check(p.get('eligible',eligible)==eligible,'opportunity')
            score=.5*(p['transport_cost']+1-p['direction_cosine'])
            close(p['cost'],score,'score')
            flag=eligible and score>threshold
            check(p['triggered']==flag,'alarm')
            if key not in REUSE:
                check(p['proxy_reset_queued']==(flag and pol['reset']),'response')
            if not pol['migration']:check(p['cluster']==lock['r1_clusters'][i],'frozen cluster')
            if flag:
                flags+=1
                starts[i]=t+1
                last[i]=[]
                scores=p['candidate_similarities']
                if pol['migration']:
                    check(len(scores)==3 and scores[str(p['cluster'])]==max(scores.values()),'direction')
                else:
                    check(not scores and not moved,'no migration')
                alarms.append(dict(key=key,round=t,subject=i,drift_group=i in drift,rho=p['rho'],source=src,
                                   destination=p['cluster'],moved=moved,reset_queued=pol['reset'],
                                   softening_queued=pol['gated'] and pol['sar_lambda']>0,score=score,threshold=threshold))
            else:
                check(not moved,'unsignalled move')
                last[i]=(history+[score])[-5:]
            if t<=20:measured['before'].append((flag,eligible))
            elif i in control:measured['control'].append((flag,eligible))
        correct.append(tuple(people[i]['post']['correct'] for i in IDS))
        check(int(row['triggered'])==flags and int(row['migrated'])==sum(p['migrated'] for p in people.values()),'events')
        layers=2 if ds=='har' else 4
        expected=0 if pol['mapping']=='prefix' else layers*((30-flags)*int((t-1)%5==0)+flags*(3 if pol['migration'] else 1))
        check(int(row['emd_solves'])==expected,f'EMD R{t} {expected} vs {row["emd_solves"]}')
        def group(ids):return mean(accuracy[i][-1] for i in ids)
        vals=dict(all_post=group(IDS),shift_post=group(drift),control_post=group(control),narrow_post=group(narrow))
        for field,raw in zip(vals,('macro_accuracy','shift_group_accuracy','control_accuracy')):
            close(row[raw],vals[field],raw)
        curves.append(dict(key=key,round=t,**vals,emd=expected,alarms=flags,moves=int(row['migrated'])))
    total=sum(r['emd'] for r in curves)
    check(total==summary['total_emd_solves'],'total EMD')
    close(summary['last_round']['macro_accuracy'],curves[-1]['all_post'],'summary')
    def mad(seq):
        return mean(abs(x-y) for x,y in zip(seq,seq[1:]))
    per_person=[]
    for i in narrow:
        v=accuracy[i][21:]
        per_person.append(dict(key=key,subject=i,drift_group=i in drift,r40=v[-1],mean_r22_40=mean(v),
                         mad_r22_40_pp=100*mad(v),mad_r1_40_pp=100*mad(accuracy[i])))
    metrics=dict(key=key,dataset=ds,variant=arm,
                 r21_25_shift=mean(r['shift_post'] for r in curves[20:25]),
                 r21_40_shift=mean(r['shift_post'] for r in curves[20:]),
                 r40_shift=curves[-1]['shift_post'],r40_control=curves[-1]['control_post'],
                 r40_all=curves[-1]['all_post'],narrow_r40=curves[-1]['narrow_post'],
                 narrow_r22_40=mean(r['narrow_post'] for r in curves[21:]),
                 narrow_mad_pp=mean(r['mad_r22_40_pp'] for r in per_person))
    for k,group in measured.items():
        hits=sum(x for x,_ in group)
        opp=sum(x for _,x in group)
        metrics.update({k+'_alarms':hits,k+'_eligible':opp,k+'_rate':hits/opp})
    metrics.update(total_emd=total,total_moves=sum(r['moves'] for r in curves),
                   narrow_mad_r1_40_pp=mean(r['mad_r1_40_pp'] for r in per_person),
                   narrow_group_curve_mad_pp=100*mad([r['narrow_post'] for r in curves[21:]]),
                   source='reused' if key in REUSE else 'new')
    return metrics,curves,per_person,alarms,correct
