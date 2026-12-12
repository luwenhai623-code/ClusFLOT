"""Offline replay of the 42 Step 17 cells. Standard library only."""
import csv
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, pstdev
from matrix import JOBS, REUSE, CORE, SHA

ROOT = Path(__file__).resolve().parent
IDS = tuple(map(str, range(1,31)))
ENV = dict(gpu='NVIDIA GeForce RTX 5060 Ti',torch='2.9.1+cu128',cuda='12.8',threads=1,
           pot='0.9.7.post1')
DETECTORS = (*CORE,'MSCFL')
PROTOCOL = ('initial_label_offsets','post_shift_label_offsets','shifted_subjects','pruning_rates')


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def close(a,b, label):
    if a is None or b is None:
        check(a is b, f'{label}: {a} vs {b}')
    else:
        check(math.isclose(float(a),float(b),rel_tol=1e-9,abs_tol=1e-10),f'{label}: {a} vs {b}')


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def fingerprint(d):
    return sha256(json.dumps(d,sort_keys=True,allow_nan=False).encode()).hexdigest()


def csv_out(path, rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_inputs(results):
    audit=read(ROOT/'audit.json')
    second=read(ROOT/'independent_audit.json')
    check(digest(ROOT/'har_split_clean.json')==audit['manifest_sha256']==second['manifest_sha256']==SHA,'split')
    check(audit['passed'] and audit['subjects_all_six_both']==30 and
          audit['totals']==dict(train=7954,test=1985,discarded=360,pairs=532259,
                                test_front_train_back=0,test_back_train_front=0,
                                full_matches=0,affected_tests=0),'clean audit')
    check(all(audit['totals'][k]==v for k,v in second['clean'].items()),'audit replay')
    for receipt in ('worker_audit.json','step17_worker.json'):
        proof=read(results/receipt)
        check(proof['audit']==audit,'worker audit')
        paths=list((ROOT/'runtime').rglob('*.py'))
        if receipt.startswith('step17'):
            paths.extend([ROOT/'matrix.py',ROOT/'run17.py'])
            check(proof['env']==ENV,'wrong environment')
        check({p.relative_to(ROOT).as_posix():digest(p) for p in paths}==proof['files'],'source hashes')
    prior=read(results/'reused_files.json')
    check({f'{key}/{name}' for key in REUSE for name in ('clients.jsonl','config.json','summary.json','rounds.csv')}==set(prior),'reuse list')
    for key,value in prior.items():
        check(digest(results/key)==value,key)
    return audit


def config_checks(c,key,audit):
    scenario,seed,arm=JOBS[key]
    expected=dict(arm=arm,seed=seed,scenario={'abrupt':'drift'}.get(scenario,scenario),
                  optimizer='adam',lr=.002,batch_size=64,local_epochs=3,drift_after=20,
                  rounds=40,device='cuda',sar_lambda=1.,manifest_sha256=SHA,
                  archive_sha256=audit['archive_sha256'],pool_sha256=audit['pool_sha256'],**ENV)
    if key not in REUSE:
        expected.update(protocol_seed=42,effective_sar_lambda=1. if arm in (*CORE,'SubFLOT') else 0.,
                        warmup='R1 fixed prefix')
    if arm in CORE:
        expected.update(direction='cluster_mean',alignment='injective' if arm==CORE[1] else 'prefix',
                        window=5,cache_period=5,kappa=2.,reset_alpha=.9,alpha=.5,
                        direction_layers=['features.0','features.3','classifier'])
    if arm=='MSCFL':
        expected.update(hamming_threshold=1.1,first_mask_hc_round=2)
    if arm=='SubFLOT':
        expected['alpha']=.5
    if scenario=='gradual':
        expected.update(gradual_schedule={str(16+2*i):(i+1)/5 for i in range(5)})
    for k,v in expected.items():
        check(c[k]==v,f'{key} {k}: {c[k]} != {v}')
    ids=set(map(str,c['shifted_subjects']))
    old,new=c['initial_label_offsets'],c['post_shift_label_offsets']
    check(len(ids)==9 and Counter(old[i] for i in ids)=={0:3,1:3,2:3},'drift cohort')
    check(all(new[i]==(old[i]+int(i in ids))%3 for i in IDS),'shift rule')
    check(Counter(old.values())=={0:10,1:10,2:10},'domains')
    check(Counter(c['pruning_rates'].values())=={0.:8,.25:8,.5:7,.75:7},'widths')
    return ids


def phase(scenario,t):
    if scenario=='static':return 0
    if scenario=='abrupt':return int(t>=21)
    return min(5,max(0,(t-14)//2))/5


def events(records):
    if not records:
        return None,None,None
    hits=sum(p['triggered'] for p in records)
    opportunities=sum(p['eligible'] for p in records)
    return hits,opportunities,sum(p['migrated'] for p in records)


def analyze(key,results,audit):
    scenario,seed,arm=JOBS[key]
    folder=results/key
    c=read(folder/'config.json')
    shifted=config_checks(c,key,audit)
    summary=read(folder/'summary.json')
    with (folder/'rounds.csv').open(newline='',encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    logs=[json.loads(line) for line in (folder/'clients.jsonl').read_bytes().splitlines()]
    check(len(logs)==len(rows)==summary['rounds_completed']==40,'round count')
    last_costs={i:[] for i in IDS}
    last_hamming={i:None for i in IDS}
    resets={}
    curves=[]
    groups={'static':[],'before':[],'control':[]}
    for t,(row,event) in enumerate(zip(rows,logs,strict=True),1):
        people=event['clients']
        frac=phase(scenario,t)
        check(t==event['round']==int(row['round']) and set(people)==set(IDS)
              and row['after_shift']==str(bool(frac)) and int(row['clients'])==30,'participation')
        for i in IDS:
            p=people[i]
            counts=audit['clients'][i]
            in_shift=i in shifted
            shifted_now=in_shift and frac>0
            offset=(c['post_shift_label_offsets'][i] if frac==1 else
                    None if shifted_now else c['initial_label_offsets'][i])
            check((p['in_shift_group'],p['shifted'],p['label_offset'],p['rho'])==
                  (in_shift,shifted_now,offset,c['pruning_rates'][i]),f'domain R{t} subject {i}')
            if scenario=='gradual':
                close(p['shift_fraction'],frac if in_shift else 0,'schedule')
            train=p['training']
            check(train['examples_seen']==3*counts['train'] and
                  train['steps']==3*math.ceil(counts['train']/64),'local budget')
            if arm=='MSCFL' and t>1:
                check(train['phase_examples']=={'full':counts['train'],'pruned':2*counts['train']},'MSCFL budget')
            for side in ('pre','post'):
                a=p[side]
                check(0<=a['correct']<=a['samples']==counts['test'],'test budget')
                close(a['accuracy'],a['correct']/counts['test'],side)
            old=logs[t-2]['clients'][i]['cluster'] if t>1 else 0
            check(p['source_cluster']==old,'source ID')
            move=t>(2 if arm=='MSCFL' else 1) and old!=p['cluster']
            check(p['migrated']==move,'actual cluster ID changes')
            if arm in CORE:
                age=t-resets[i] if i in resets else 3
                check(p['migration_age']==age,'age')
                close(p['dispatch_alpha'],.9 if age==0 else .5,'alpha')
                close(train['sar_weight'],p['rho']*min(1.,age/3),'SAR')
                last=last_costs[i]
                threshold=None
                if len(last)==5:
                    mu=mean(last)
                    threshold=mu+2*max(pstdev(last),.08*mu,1.e-6)
                close(p['threshold'],threshold,'threshold')
                eligible=threshold is not None and age>=3
                score=.5*(p['transport_cost']+1-p['direction_cosine'])
                close(p['cost'],score,'score')
                flag=eligible and score>threshold
                check(p['eligible']==eligible and p['triggered']==flag,'eligible or alarm')
                if flag:
                    choices=p['candidate_similarities']
                    check(len(choices)==3 and choices[str(p['cluster'])]==max(choices.values()),'cluster selection')
                    resets[i]=t+1
                    last_costs[i]=[]
                else:
                    check(not move,'move without alarm')
                    last_costs[i]=(last+[score])[-5:]
            else:
                close(train['sar_weight'],p['rho'] if arm=='SubFLOT' else 0.,'baseline penalty')
                if arm=='MSCFL':
                    h=p['hamming_distance']
                    bound=last_hamming[i]*1.1 if last_hamming[i] is not None else None
                    close(p['threshold'],bound,'Hamming test')
                    check((h is not None)==(t>=3),'mask difference')
                    p['eligible']=h is not None and bound is not None
                    check(p['triggered']==(p['eligible'] and h>bound),'mask alarm')
                    last_hamming[i]=h
                else:
                    check(not p['triggered'] and not move,'unexpected event')
            if arm in DETECTORS:
                groups['static'].append(p)
                if t<=20:groups['before'].append(p)
                elif not in_shift:groups['control'].append(p)
        alarm=sum(p['triggered'] for p in people.values())
        moved=sum(p['migrated'] for p in people.values())
        check(int(row['triggered'])==alarm and int(row['migrated'])==moved,'counts')
        if arm=='MSCFL':
            check(row['reclustered']==str(bool(alarm)) and (not moved or alarm),'reclustering')
        emd=0
        if arm=='SubFLOT':emd=60 if t==1 else 120
        if arm==CORE[1]:emd=2*(3*alarm+(30-alarm)*int((t-1)%5==0))
        check(emd==int(row['emd_solves']),'EMD replay')
        wall=float(row['dispatch_s'])+float(row['receive_s'])
        close(wall,row['server_s'],'timing')
        check(wall>0,'timer')
        vals={k:mean(people[i]['post']['correct']/audit['clients'][i]['test']
                     for i in IDS if i in cohort)
              for k,cohort in [('macro_accuracy',set(IDS)),('shift_group_accuracy',shifted),
                               ('control_accuracy',set(IDS)-shifted)]}
        for k,v in vals.items():close(v,row[k],'macro replay')
        curves.append(dict(key=key,round=t,**vals,server_s=wall,emd=emd,shift_fraction=frac,
                           alarms=alarm if arm in DETECTORS else None,
                           opportunities=sum(p['eligible'] for p in people.values()) if arm in DETECTORS else None,
                           moves=moved if arm in DETECTORS else None))
    total=sum(r['emd'] for r in curves)
    check(summary['total_emd_solves']==total,'EMD receipt')
    close(summary['last_round']['macro_accuracy'],curves[-1]['macro_accuracy'],'final')
    def avg(field,start,stop):
        return mean(r[field] for r in curves[start-1:stop])
    stats=dict(key=key,scenario=scenario,seed=seed,method=arm,source='step16' if key in REUSE else 'step17',
               r40_all=curves[-1]['macro_accuracy'],r40_shift=curves[-1]['shift_group_accuracy'] if scenario!='static' else None,
               r40_control=curves[-1]['control_accuracy'] if scenario!='static' else None,
               r21_25_shift=avg('shift_group_accuracy',21,25) if scenario=='abrupt' else None,
               r21_40_shift=avg('shift_group_accuracy',21,40) if scenario=='abrupt' else None,
               r16_25_all=avg('macro_accuracy',16,25) if scenario=='gradual' else None,
               r16_25_shift=avg('shift_group_accuracy',16,25) if scenario=='gradual' else None,
               emd=total,server_s=avg('server_s',1,40))
    for g,records in groups.items():
        hits,opp,moves=events(records) if (g=='static' and scenario=='static' or g!='static' and scenario=='abrupt') else (None,None,None)
        stats.update({g+'_alarms':hits,g+'_eligible':opp,g+'_moves':moves})
    # Compare actual R1 predictions at per-client resolution. Raw logs retained.
    first=logs[0]['clients']
    checks=dict(initial=c['initial_model_sha256'],protocol=fingerprint([c[k] for k in PROTOCOL]),
                prefix=fingerprint(summary['checked_prefix_digests']) if key not in REUSE else None,
                r1_pre=fingerprint([first[i]['pre']['correct'] for i in IDS]),
                r1_post=fingerprint([first[i]['post']['correct'] for i in IDS]),
                r1_core=fingerprint([(first[i]['r1_upload_sha256'],first[i]['cluster']) for i in IDS]) if arm in CORE else None,
                r1_15=fingerprint([[e['clients'][i]['post']['correct'] for i in IDS] for e in logs[:15]]),
                r1_20=fingerprint([[e['clients'][i]['post']['correct'] for i in IDS] for e in logs[:20]]))
    return stats,curves,checks
