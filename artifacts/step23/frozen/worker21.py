"""Hardware-locked executions. Validation uses only the clean train allow-list."""
from common21 import *
from mechanism import Mechanism
from clusflot.core.server import Dispatch
from clusflot.models.prunable_models import build_submodel
from clusflot.baselines.mscfl import MSCFLServer, MSCFLUpload, _masked_average
from clusflot.baselines.subflot import SubFLOTServer
import argparse, csv, io, numpy as np, statistics, hashlib, gc
from copy import deepcopy
import har_data, partial_baselines
OUT=ROOT/'results'
GRID={'val00':0.,'val01':.01,'val10':.1,'val100':1.}
CORE=('clusflot','prefix','hybrid')
def sha(b):return hashlib.sha256(b).hexdigest()
def compact(obj):return (json.dumps(obj,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n').encode()
def code():
    files=['common21.py','mechanism.py','har_data.py','worker21.py','partial_baselines.py','run19.py']
    return {f:digest(ROOT/f) for f in files}
def prefix_packet(full, rho, alpha):
    model = build_submodel(full, rho, channel_indices=prefix.indices(full,rho))
    return Dispatch(model, 0, rho, alpha, 3)


class PrefixFirstSubFLOT(SubFLOTServer):
    @torch.no_grad()
    def dispatch(self, round_id, client_id):
        if round_id == 1:
            self._dispatch_solves[client_id] = 0
            return prefix_packet(self.model,self.pruning_rates[client_id],.5)
        return super().dispatch(round_id,client_id)


class PrefixFirstMSCFL:
    """A single common prefix round, then standard MSCFL on learned masks."""
    def __init__(self, model, rates):
        self.engine = MSCFLServer(model, rates, clusters=3, hamming_threshold=1.1)

    @torch.no_grad()
    def dispatch(self, round_id, client_id):
        if round_id == 1:
            return prefix_packet(self.engine.models[0], self.engine.pruning_rates[client_id], 1.)
        return self.engine.dispatch(round_id-1,client_id)

    @torch.no_grad()
    def finish_round(self, round_id, dispatches, uploads):
        if round_id > 1:
            return self.engine.finish_round(round_id-1, dispatches, uploads)
        ref = self.engine.models[0]
        members = [MSCFLUpload(u.model,u.samples,prefix.indices(ref, dispatches[i].rho))
                   for i,u in uploads.items()]
        self.engine.models[0] = _masked_average(ref,members)
        # The leading positions are known at the server. No L1 mask exists in this round.
        records = {i:dict(source_cluster=0, cluster=0, hamming_distance=None, threshold=None,
                          triggered=False, migrated=False, dispatch_alpha=1.,migration_age=3) for i in uploads}
        return dict(emd_solves=0, strategy='common_prefix', cluster_sizes={0:len(records)},
                    reclustered=False,clients=records)


def cohort(rep):
    rng=np.random.default_rng(np.random.SeedSequence([0x51504152,42+rep]))
    return [sorted(rng.choice(np.arange(1,31),18,replace=False).tolist()) for _ in range(40)]

def instance(ds,r,m,v,lam,batch):
    clients,rates,domain,data,lock=batch
    seed=42+r
    vision=ds=='cifar'
    torch.manual_seed(seed)
    model=CIFAR10CNN(groupnorm=True) if vision else HARCNN()
    initial=hb._model_digest(model)
    if vision:check(initial==lock['initial_model_sha256'],'model lock')
    part=v in ('partial','wall')
    score=v if v in ('direction','residual') else 'composite'
    opts=argparse.Namespace(method='clusflot' if m in CORE else m,seed=seed,
        scenario='feature-drift' if vision else 'drift',drift_after=20,rounds=40,
        optimizer='sgd' if vision else 'adam',lr=.01 if vision else .002,local_epochs=3,
        batch_size=128 if vision else 64,device='cuda',sar_lambda=lam,mscfl_pre_epochs=1,
        vision_fast_path=vision)
    if m in CORE:
        srv=Mechanism(model,rates,m,score=score,center=v!='global',partial=part,
                      clock='round' if v=='wall' else 'participation')
    elif part:srv=partial_baselines.build(m,model,rates)
    elif m=='mscfl' and not vision:srv=PrefixFirstMSCFL(model,rates)
    elif m=='subflot' and not vision:srv=PrefixFirstSubFLOT(model,rates)
    else:srv=hb._server(m,model,rates)[0]
    cfg=dict(**vars(opts),arm=m,dataset=ds,rep=r,variant=v,initial_model_sha256=initial,
        pruning_rates=rates, initial_label_offsets=domain.initial_offsets, post_shift_label_offsets=domain.post_shift_offsets,
        shifted_subjects=sorted(domain.shifted_subjects), lock_sha256=digest(ROOT/f'locks/{ds}/rep{r}.json'),
        alpha=(.7 if vision else .5) if m in CORE else (.5 if m=='subflot' else None),
        evaluation='validation' if v in GRID else 'test',score=score if m in CORE else None,
        clock=getattr(srv,'clock',None),center=getattr(srv,'center',None),q=.6 if part else 1.,
        cohort_sha256=sha(enc(cohort(r))) if part else None,files=code(),environment=env())
    if ds=='har':
        cfg['manifest_sha256']=digest(ROOT/'har_split_clean.json')
        cfg['validation_sha256']=digest(ROOT/'locks/har/validation.json')
    return srv,opts,cfg

def advance(srv,options,config,batch,start,end,rows,records):
    clients,rates,domain,data,lock=batch
    sched=cohort(config['rep']) if config['q']<1 else None
    m=config['arm']
    old=ot.emd
    calls=0
    def solver(*args,**kw):
        nonlocal calls
        calls+=1
        return old(*args,**kw)
    ot.emd=solver
    try:
        for t in range(start,end+1):
            active=clients if sched is None else {i:clients[i] for i in sched[t-1]}
            opts=options
            if t==1 and m=='mscfl' and config['dataset']=='har':
                opts=argparse.Namespace(**{**vars(options),'method':'heterofl'})
            count=calls
            row,people=hb._round(srv,active,domain,t,opts,data)
            check(calls-count==row['emd_solves'],('EMD',t,calls-count,row['emd_solves']))
            row['actual_emd']=calls-count
            if m in CORE:
                for i,p in people.items():
                    for k in ('direction_diagnostic','candidate_direction_diagnostics','direction_reference_diagnostic','norm_check'):
                        p.pop(k,None)
                    if t in (1,21):
                        p['r%d_upload_sha256'%t]=hb._model_digest(srv.clients[i].proxy)
            entry=dict(round=t,clients=people)
            if sched and hasattr(srv,'last_events'):entry['partial']=srv.last_events
            rows.append(row)
            records.append(compact(entry))
            if t in (1,5,10,15,20,21,22,25,30,35,40):
                print('ROUND',config['dataset'],config['rep'],m,config['variant'],t,
                      round(row['macro_accuracy'],6),row['emd_solves'],round(row['server_s'],4),flush=True)
    finally:ot.emd=old

def save(key,config,rows,records):
    check(len(rows)==len(records)==40,key)
    folder=OUT/key
    folder.mkdir(parents=True,exist_ok=True)
    stream=io.StringIO()
    w=csv.DictWriter(stream,fieldnames=list(rows[0]))
    w.writeheader();w.writerows(rows)
    put(folder/'config.json',enc(config))
    put(folder/'rounds.csv',stream.getvalue().encode())
    put(folder/'clients.jsonl',b''.join(records))
    put(folder/'summary.json',enc(dict(accuracy=rows[-1]['macro_accuracy'],
        mean_post_21_40=statistics.mean(x['macro_accuracy'] for x in rows[20:]),
        actual_emd=sum(x['actual_emd'] for x in rows),server_mean_s=statistics.mean(x['server_s'] for x in rows),
        files={name:digest(folder/name) for name in ('config.json','rounds.csv','clients.jsonl')})))
    package(folder)

def done(key):
    p=OUT/(key+'.zip')
    if not p.exists():return False
    f=OUT/key
    if key!='selection':
        for n,h in read(f/'summary.json')['files'].items():check(digest(f/n)==h,'previous data')
        check(read(f/'config.json')['files']==code(),'previous code')
    print('DONE',key,digest(p),flush=True)
    return True

def validation(archive):
    scores={m:{v:[] for v in GRID} for m in CORE[:2]}
    hashes={}
    for r in range(3):
        batch=har_data.load(archive,r,validation=True)
        for v,lam in GRID.items():
            for m in CORE[:2]:
                key=f'har-r{r}-{m}-{v}'
                if not done(key):
                    srv,opts,cfg=instance('har',r,m,v,lam,batch)
                    rows,logs=[],[]
                    advance(srv,opts,cfg,batch,1,40,rows,logs)
                    save(key,cfg,rows,logs)
                    del srv
                    gc.collect()
                p=OUT/key/'summary.json'
                scores[m][v].append(read(p)['mean_post_21_40'])
                hashes[key]=digest(p)
    selected={m:GRID[max(vs,key=lambda v:(statistics.mean(vs[v]),-GRID[v]))] for m,vs in scores.items()}
    folder=OUT/'selection'
    folder.mkdir(exist_ok=True)
    obj=dict(selected=selected,grid=GRID,validation_scores=scores,validation_hashes=hashes,
             policy='Max mean of three R21-40 all-client macro validation Post means; tie smaller lambda.',
             validation_sha256=digest(ROOT/'locks/har/validation.json'))
    put(folder/'selection.json',enc(obj))
    if not done('selection'):package(folder)
    print('SELECTED',selected,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--har',type=Path,required=True)
    args=ap.parse_args()
    print('VALIDATION',env(),flush=True)
    validation(args.har)
    print('FINISHED validation')
