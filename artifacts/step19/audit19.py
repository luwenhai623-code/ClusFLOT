"""Replay paired CIFAR-10 logs. No PyTorch, NumPy, OS clock or GPU needed."""
import csv,hashlib,json,math
from pathlib import Path
from collections import Counter
from statistics import mean,stdev
from migration19 import audit
ROOT=Path(__file__).resolve().parent
IDS=tuple(map(str,range(1,31)))
NAMES={'heterofl':'HeteroFL','fedrolex':'FedRolex','mscfl':'MSCFL','subflot':'SubFLOT',
       'prefix':'Clustered-Prefix','clusflot':'ClusFLOT-Unified'}
COMPARE=[('clusflot','mscfl'),('clusflot','prefix'),('clusflot','heterofl'),('prefix','mscfl')]
ENDPOINTS=['r40_all','r40_shift','r40_control','r21_25_shift','r21_40_shift']
ACC=[s+'_'+k for s in ['post','pre'] for k in ENDPOINTS]
GAINS=['gain_'+k+'_pp' for k in ['all','shift','control']]
PAIR_FIELDS=ACC+GAINS+['narrow_r40','narrow_r22_40','narrow_mad_pp']
ENV=dict(gpu='NVIDIA GeForce RTX 5060 Ti',torch='2.9.1+cu128',cuda='12.8',pot='0.9.7.post1',threads=1)

def check(ok,label):
    if not ok:raise ValueError(label)
def close(a,b,why):
    check(math.isclose(float(a),float(b),abs_tol=1e-10,rel_tol=1e-10),f'{why} {a} != {b}')
def read(p):
    return json.loads(p.read_bytes())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,data):
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def table(p,rows):
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def stats(a):
    x=list(a)
    check(len(x)==3 and all(math.isfinite(v) for v in x),'incomplete replicate')
    return dict(mean=mean(x),std=stdev(x),min=min(x),max=max(x))

def locks(results):
    info=read(results/'worker.json')
    frozen=read(ROOT/'frozen.json')
    check(info['environment']==ENV and info['deterministic_cudnn'] and len(info['gpu_uuid_sha256'])==64,'environment')
    check(info['worker_sha256']==sha(ROOT/'run19.py') and info['frozen_sha256']==sha(ROOT/'frozen.json'),'wrapper')
    check(info['runtime']==frozen['runtime']=={p.relative_to(ROOT/'runtime').as_posix():sha(p)
          for p in (ROOT/'runtime').rglob('*.py')},'runtime files')
    batch=read(results/'batch.json')
    check(batch=={f:sha(results/f) for f in ['worker.json']+[f'rep{r}.{ext}' for r in range(3)
          for ext in ['json','u8']]},'batch lock')
    recon=read(ROOT/'allocation_replay.json')
    check(recon['archive_sha256']==info['archive_sha256']==frozen['rep0']['archive_sha256'],'CIFAR archive')
    choices=[]
    for r in range(3):
        p=read(results/f'rep{r}.json')
        check(p['rep']==r and p['seed']==42+r,'training seed')
        if not r:
            for k in p.keys() & frozen['rep0'].keys():check(p[k]==frozen['rep0'][k],k)
        check(Counter(p['pruning_rates'].values())=={0:8,.25:8,.5:7,.75:7},'rho')
        check(set(p['pruning_rates'])==set(p['initial_label_offsets'])==set(p['post_shift_label_offsets'])==set(IDS),'roster')
        group={str(x) for x in p['shifted_subjects']}
        check(len(group)==9 and Counter(p['initial_label_offsets'][i] for i in group)=={0:3,1:3,2:3},'shifts')
        check({i for i in IDS if p['initial_label_offsets'][i]!=p['post_shift_label_offsets'][i]}==group,'drift roster')
        arr=(results/f'rep{r}.u8').read_bytes()
        check(len(arr)==60000 and hashlib.sha256(arr).hexdigest()==p['index_sha256'],'indices')
        h=hashlib.sha256(b'cifar10-client-assignment-v1\0')
        replay=recon['reconstructed'][r]
        check(replay['shift_verified']==p['shifted_subjects'] and replay['assignments_verified']==60000,'replay')
        for j,(side,a) in enumerate([('train',arr[:50000]),('test',arr[50000:])]):
            split=replay['splits'][j]
            check(set(a)==set(range(1,31)) and split['participant_sha256']==hashlib.sha256(a).hexdigest(),'client indices')
            check(all(a.count(int(i))==sum(split['counts'][i]) for i in IDS),'class counts')
            h.update(side.encode()+b'\0'+a)
        check(h.hexdigest()==p['manifest_sha256']==replay['manifest_sha256'],'partition')
        choices.append(p)
    check(len({x for v in choices for x in v['streams'].values()})==12,'independent streams')
    for field in ['manifest_sha256','initial_model_sha256','pruning_rates','initial_label_offsets','shifted_subjects']:
        check(len({json.dumps(x[field],sort_keys=True) for x in choices})==3,'non-redraw '+field)
    return choices

def cfgcheck(c,method,lock,results):
    r=lock['rep']
    for k in ['seed','rep','streams','manifest_sha256','pruning_rates','initial_model_sha256','shifted_subjects',
              'initial_label_offsets','post_shift_label_offsets']:
        check(lock[k]==c[k],'lock '+k)
    check(c['method_key']==method and c['method']==('clusflot' if method=='prefix' else method),'method')
    check(c['lock_sha256']==sha(results/f'rep{r}.json') and c['batch_sha256']==sha(results/'batch.json'),'batch')
    check(c['archive_sha256']==read(results/'worker.json')['archive_sha256'],'archive')
    check(c['partition']['assignment_sha256']==c['split_sha256']==c['manifest_sha256'] and
          c['partition']['partition_seed']==lock['streams']['partition'],'sample allocation')
    for side in read(ROOT/'allocation_replay.json')['reconstructed'][r]['splits']:
        check(side['counts']==c['partition']['class_counts_by_client'][side['split']],'class counts')
    expected=dict(device_name=ENV['gpu'],torch=ENV['torch'],cuda=ENV['cuda'],device='cuda',dataset='cifar10',
        architecture='CIFAR10CNN+GroupNorm',groupnorm=True,scenario='feature-drift',batch_size=128,
        rounds=40,drift_after=20,local_epochs=3,lr=.01,optimizer='sgd',initial_model_params=390986,
        optimizer_options=dict(momentum=.9,weight_decay=.0005),client_precision='bf16_autocast_fp32_parameters',
        server_torch_threads=1,paired_feature_prefix_rounds=0,normalization=dict(type='GroupNorm',num_groups=1,
        affine=False,eps=1e-5,placement='after_each_conv_before_relu'))
    for k,v in expected.items():check(c[k]==v,k)
    s=c['method_settings']
    if method in ('clusflot','prefix'):
        for k,v in dict(alpha=.7,sar_lambda=.01,clusters=3,cache_period=5,embedding_c=True,active_conv1_direction=True,
                        cluster_mean_direction=True,kappa=2.,window=5,alpha_reset=.9,online_detection=True,
                        warmup_rounds=1,ablation='full' if method=='clusflot' else 'prefix',
                        downlink_projection='hard_injective' if method=='clusflot' else 'prefix',
                        uplink_projection='sparse_scatter' if method=='clusflot' else 'prefix').items():
            check(s[k]==v,'routing '+k)
    elif method=='mscfl':
        check((s['hamming_threshold'],s['pre_epochs'],s['post_epochs'],s['clusters'])==(1.1,1,2,3),'MSCFL')
    elif method=='subflot':
        check((s['alpha'],s['sar_lambda'],s['transport'])==(.5,.01,'independent_full_otp_and_ota'),'SubFLOT')
    else:check(s['rolling_stride']==int(method=='fedrolex'),'stride')

def cell(results,lock,method):
    r=lock['rep']
    unit=dict(rep=r,method=method)
    key=f'rep{r}-{method}'
    dest=results/key
    c=read(dest/'config.json')
    cfgcheck(c,method,lock,results)
    summary=read(dest/'summary.json')
    logs=[json.loads(s) for s in (dest/'clients.jsonl').read_bytes().splitlines()]
    with (dest/'rounds.csv').open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
    check(len(logs)==len(rows)==summary['rounds_completed']==40,'incomplete '+key)
    counts=c['partition']['class_counts_by_client']
    shifted=set(map(str,c['shifted_subjects']))
    groups={'all':IDS,'shift':[i for i in IDS if i in shifted],'control':[i for i in IDS if i not in shifted]}
    narrow=[i for i in IDS if c['pruning_rates'][i]==.75]
    events,people,mapping=audit(method,logs,rows)
    for k,eligible in [('missed_eligible_r21',True),('missed_ineligible_r21',False)]:
        events[k]=(sum(x['outcome']=='missed' and x['eligible']==eligible for x in people)
                    if mapping is not None else None)
    curves=[]
    by_narrow={i:[] for i in narrow}
    for t,(row,event) in enumerate(zip(rows,logs,strict=True),1):
        check(int(row['clients'])==30 and row['after_shift']==str(t>20),key+' round')
        vals=event['clients']
        for i,p in vals.items():
            n,m=[sum(counts[side][i]) for side in ('train','test')]
            check(p['rho']==c['pruning_rates'][i] and p['label_offset']==c['post_shift_label_offsets'
                if t>20 else 'initial_label_offsets'][i] and p['in_shift_group']==(i in shifted),'roster')
            tr=p['training']
            check(tr['samples']==n and tr['examples_seen']==3*n and tr['steps']==3*math.ceil(n/128),'budget')
            check(all(math.isfinite(tr[k]) for k in ('loss','sar_loss','ce_loss')),'training losses')
            if method=='mscfl':check(tr['phase_examples']==dict(full=n,pruned=2*n),'1+2')
            gamma=min(p['migration_age']/3,1.) if method in ('clusflot','prefix') else 1.
            close(tr['gamma_mig'],gamma,'gamma')
            close(tr['sar_weight'],.01*p['rho']*gamma if method in ('clusflot','prefix','subflot') else 0.,'SAR')
            if tr['sar_weight']==0:check(tr['sar_loss']==0.,'penalty')
            for side in ('post','pre'):
                v=p[side]
                check(v['samples']==m and 0<=v['correct']<=m and math.isfinite(v['loss']),'test coverage')
                close(v['accuracy'],v['correct']/m,'correct/n')
            if i in narrow:by_narrow[i].append(p['post']['accuracy'])
        def acc(ids,side):return mean(vals[i][side]['correct']/vals[i][side]['samples'] for i in ids)
        rec=dict(unit,round=t)
        for side in ('post','pre'):
            for g,ids in groups.items():rec[side+'_'+g]=acc(ids,side)
        for k,field in [('post_all','macro_accuracy'),('pre_all','macro_accuracy_pre'),
                        ('post_shift','shift_group_accuracy'),('pre_shift','shift_group_accuracy_pre'),
                        ('post_control','control_accuracy')]:
            close(rec[k],row[field],field)
        rec['narrow_post']=acc(narrow,'post')
        flags=int(row['triggered'])
        emd=0
        if method=='subflot':emd=240
        if method=='clusflot':emd=4*(3*flags+(30-flags)*int((t-1)%5==0))
        check(int(row['emd_solves'])==int(row['observed_emd'])==emd,'EMD count '+key+' '+str(t))
        clock={k:float(row[k]) for k in ['dispatch_s','receive_s','server_s']}
        check(all(math.isfinite(s) and s>0 for s in clock.values()),'server timer')
        close(clock['server_s'],clock['dispatch_s']+clock['receive_s'],'timer')
        rec.update(emd=emd,**clock,alarms=flags,moves=int(row['migrated']))
        curves.append(rec)
    check(summary['total_emd_solves']==sum(a['emd'] for a in curves),'total EMD')
    close(summary['last_round']['macro_accuracy'],curves[-1]['post_all'],'last')
    metrics=dict(unit)
    for side in ('post','pre'):
        for g in groups:metrics[side+'_r40_'+g]=curves[-1][side+'_'+g]
        for n in (25,40):metrics[side+f'_r21_{n}_shift']=mean(x[side+'_shift'] for x in curves[20:n])
    for g in groups:
        gain=[x['post_'+g]-x['pre_'+g] for x in curves[20:]]
        metrics['gain_'+g+'_pp']=100*mean(gain)
        metrics['decline_rounds_'+g]=sum(v<0 for v in gain)
    clients=[]
    for i in narrow:
        v=by_narrow[i][21:]
        clients.append(dict(unit,client=int(i),shift=i in shifted,r40=v[-1],mean_r22_40=mean(v),
            mad_pp=100*mean(abs(a-b) for a,b in zip(v,v[1:]))))
    metrics.update(narrow_r40=curves[-1]['narrow_post'],narrow_r22_40=mean(s['mean_r22_40'] for s in clients),
                   narrow_mad_pp=mean(s['mad_pp'] for s in clients))
    for k in ['before','control']:
        n=events[k+'_eligible']
        events[k+'_rate']=events[k+'_alarms']/n if n else None
    timings=sorted(a['server_s'] for a in curves[20:25])
    metrics.update(events)
    metrics.update(emd=summary['total_emd_solves'],dispatch_s=mean(a['dispatch_s'] for a in curves),
        receive_s=mean(a['receive_s'] for a in curves),server_s=mean(a['server_s'] for a in curves),
        p95_s=.2*timings[3]+.8*timings[4],peak_s=timings[-1],
        peak_round=max(curves[20:25],key=lambda rec:rec['server_s'])['round'])
    signature={i:{s:logs[0]['clients'][i][s]['correct'] for s in ['pre','post']} for i in IDS}
    proof=dict(key=key,rounds=40,participants=1200,files={f:sha(dest/f) for f in
               ('config.json','summary.json','rounds.csv','clients.jsonl')},lock_sha256=c['lock_sha256'],
               initial_sha256=c['initial_model_sha256'],emd_calls_verified=metrics['emd'])
    return metrics,curves,clients,[dict(unit,**p) for p in people],mapping,proof,signature

def aggregate(units):
    rows=[]
    for method in NAMES:
        runs=[u for u in units if u['method']==method]
        for k in runs[0]:
            if k in ('method','rep','peak_round'):continue
            v=[u[k] for u in runs]
            if all(x is None for x in v):continue
            rows.append(dict(method=method,metric=k,rep0=v[0],rep1=v[1],rep2=v[2],**stats(v)))
    return rows

def contrasts(units):
    lookup={(u['rep'],u['method']):u for u in units}
    rows=[]
    for left,right in COMPARE:
        for k in PAIR_FIELDS:
            v=[(lookup[r,left][k]-lookup[r,right][k])*(1 if k.endswith('_pp') else 100) for r in range(3)]
            rows.append(dict(left=left,right=right,metric=k,unit='pp',rep0=v[0],rep1=v[1],rep2=v[2],**stats(v)))
    return rows

def replay(results,out):
    plans=locks(results)
    out.mkdir(exist_ok=True,parents=True)
    info=read(results/'worker.json')
    pins=read(ROOT/'rep0_legacy_pins.json')
    by_rep=[]
    units=[]; curves=[]; narrow=[]; outcomes=[]; maps={}; proofs=[]
    for r,plan in enumerate(plans):
        first={}
        for m in NAMES:
            unit,rounds,persons,shift,mapping,proof,sig=cell(results,plan,m)
            units.append(unit)
            curves.extend(rounds)
            narrow.extend(persons)
            outcomes.extend(shift)
            if mapping is not None:maps[f'rep{r}-{m}']=mapping
            first[m]=sig
            if r==0:
                raw=results/f'rep0-{m}'/'clients.jsonl'
                counts=[[q['clients'][i][s]['correct'] for i in IDS for s in ('pre','post')]
                         for q in map(json.loads,raw.read_bytes().splitlines())]
                proof['same_test_counts_as_legacy']=hashlib.sha256(json.dumps(counts).encode()).hexdigest()==pins[m]['counts_sha256']
            proofs.append(proof)
        for m in ['fedrolex','prefix','clusflot']:
            check(all(first[m][i]['pre']==first['heterofl'][i]['pre'] for i in IDS),'common prefix pre '+m)
        check(first['fedrolex']==first['heterofl'] and first['prefix']==first['clusflot'],'R1 pair')
        by_rep.append(dict(rep=r,seed=plan['seed'],manifest=plan['manifest_sha256'],initial_model=plan['initial_model_sha256'],
                           assignment_sha=plan['index_sha256'],drift=plan['shifted_subjects'],
                           width_sha=hashlib.sha256(json.dumps(plan['pruning_rates'],sort_keys=True).encode()).hexdigest(),
                           prefix_R1_pre_equal=True,same_SAR_R1_post_equal=True))
    check(len(units)==18 and len(curves)==720 and len(outcomes)==162 and len(narrow)==126,'coverage')
    log=results/'run19.log'
    if log.exists():
        lines=log.read_text().splitlines()
        expected=[f'rep{r}-{m}' for r in range(3) for m in info['order'][str(r)]]
        check([s.split()[1] for s in lines if s.startswith('START ')]==expected,'order')
        check([s.split()[1] for s in lines if s.startswith('DONE ')]==['locks',*expected],'completion')
        check(len([s for s in lines if s.startswith('feature-drift/')])==720 and lines[-1]=='FINISHED 18/18','worker rounds')
    integrity=dict(status='PASS',environment=info['environment'],batch_sha256=sha(results/'batch.json'),paired_units=3,
              all_fresh_runs=True,units=18,rounds=720,client_records=21600,pre_post_correct_counts=43200,
              unique_assignments_reconstructed=180000,worker_trace_checked=log.is_file(),
              audited='Source, allocation, environment, optimization budget, pre/post counts, SAR, detector eligibility, threshold, actions, EMD and timers',
              limits='Execution provenance is checked against the recorded worker. Hamming distances are logged, individual masks are not stored.',
              pair_locks=by_rep,raw=proofs)
    grouped=aggregate(units)
    gaps=contrasts(units)
    for name,rows in [('units',units),('rounds',curves),('narrow_clients',narrow),('r21_destinations',outcomes),
                      ('summary',grouped),('paired_differences',gaps)]:
        table(out/(name+'.csv'),rows)
    save(out/'target_map_r20.json',maps)
    save(out/'summary.json',dict(units=units,summary=grouped,paired_differences=gaps))
    save(out/'integrity.json',integrity)
    return integrity,units,grouped,gaps
