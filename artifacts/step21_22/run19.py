"""Paired feature-drift worker. Training, detectors and timers use the frozen runtime."""
from pathlib import Path
import argparse, csv, hashlib, json, sys, time, zipfile, gc
from collections import Counter
from copy import deepcopy
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'runtime'))
import numpy as np
import torch, ot
import run_cifar_bench as bench
import run_har_bench as hb
from run_har_smoke import DriftScenario, _assign_clients
from clusflot.cifar_split import load_cifar10_clients
from clusflot.models.prunable_models import CIFAR10CNN

METHODS=['clusflot','heterofl','mscfl','prefix','subflot','fedrolex']
IDS=list(range(1,31))
frozen=json.loads((ROOT/'frozen.json').read_bytes())
def check(ok,why):
    if not ok:raise ValueError(why)
def enc(x):
    return (json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,b):
    if p.exists():check(p.read_bytes()==b,'conflicting '+str(p))
    else:p.write_bytes(b)
def design(rep):
    if rep==0:return [42,43,44,45]
    return [int(x.generate_state(1,dtype=np.uint32)[0]) for x in np.random.SeedSequence(42+rep).spawn(4)]
def participants(seeds):
    _,w,g,d=seeds
    ids=np.random.default_rng(w).permutation(IDS).tolist()
    rates={i:(j%4)/4 for j,i in enumerate(ids)}
    groups=np.random.default_rng(g).permutation(IDS).reshape(3,10)
    rng=np.random.default_rng(d)
    shifts=set()
    domains={}
    for k,group in enumerate(groups):
        domains.update(dict.fromkeys(group.tolist(),k))
        shifts.update(rng.choice(group,size=3,replace=False).tolist())
    return rates,DriftScenario(domains,shifts)
def plan(rep,archive,out):
    seeds=design(rep)
    rates,domain=participants(seeds)
    if rep==0:check((rates,domain)==_assign_clients(IDS,42),'rep0 assignment')
    clients,meta=load_cifar10_clients(archive,scenario='feature',seed=seeds[0])
    h=hashlib.sha256(b'cifar10-client-assignment-v1\0')
    raw=b''
    for split,n in [('train',50000),('test',10000)]:
        a=np.zeros(n,dtype=np.uint8)
        for i in IDS:
            idx=clients[i]._indices[split]
            check(not a[idx].any(),'duplicate sample')
            a[idx]=i
        check(a.all(),'missing sample')
        raw+=a.tobytes()
        h.update(split.encode()+b'\0'+a.tobytes())
    check(h.hexdigest()==meta['assignment_sha256'],'partition hash')
    put(out/f'rep{rep}.u8',raw)
    torch.manual_seed(42+rep)
    init=hb._model_digest(CIFAR10CNN(groupnorm=True))
    lock=dict(rep=rep,seed=42+rep,streams=dict(zip(['partition','width','domain','drift'],seeds)),
              manifest_sha256=h.hexdigest(),index_sha256=hashlib.sha256(raw).hexdigest(),
              initial_model_sha256=init,pruning_rates=rates,initial_label_offsets=domain.initial_offsets,
              post_shift_label_offsets=domain.post_shift_offsets,shifted_subjects=sorted(domain.shifted_subjects))
    if rep==0:
        for k,v in json.loads(enc(lock)).items():
            if k in frozen['rep0']:check(frozen['rep0'][k]==v,'rep0 '+k)
    check(Counter(rates.values())=={0.:8,.25:8,.5:7,.75:7},'width')
    check(Counter(domain.initial_offsets[i] for i in domain.shifted_subjects)=={0:3,1:3,2:3},'cohort')
    put(out/f'rep{rep}.json',enc(lock))
    return lock,clients,meta,rates,domain

def worker(archive,out):
    files={p.relative_to(ROOT/'runtime').as_posix():digest(p) for p in (ROOT/'runtime').rglob('*.py')}
    check(files==frozen['runtime'],'runtime SHA-256')
    check(digest(archive)==frozen['rep0']['archive_sha256'],'CIFAR SHA-256')
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic=True
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported() and torch.cuda.device_count()==1,'CUDA')
    env=dict(gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),cuda=torch.version.cuda,
             pot=ot.__version__,threads=torch.get_num_threads())
    check(env==dict(gpu='NVIDIA GeForce RTX 5060 Ti',torch='2.9.1+cu128',cuda='12.8',
                    pot='0.9.7.post1',threads=1),'environment')
    out.mkdir(exist_ok=True,parents=True)
    worker=dict(environment=env,worker_sha256=digest(ROOT/'run19.py'),runtime=files,
        archive_sha256=digest(archive),frozen_sha256=digest(ROOT/'frozen.json'),numpy=np.__version__,
        cudnn=torch.backends.cudnn.version(),deterministic_cudnn=True,
        gpu_uuid_sha256=hashlib.sha256(str(torch.cuda.get_device_properties(0).uuid).encode()).hexdigest(),
        order={r:METHODS[2*r:]+METHODS[:2*r] for r in range(3)})
    put(out/'worker.json',enc(worker))
    plans=[]
    for r in range(3):
        lock=plan(r,archive,out)[0]
        plans.append(lock)
        print('LOCK',r,lock['streams'],lock['manifest_sha256'],lock['shifted_subjects'],flush=True)
    for k in ['manifest_sha256','pruning_rates','initial_label_offsets','shifted_subjects','initial_model_sha256']:
        check(len(set(enc(l[k]) for l in plans))==3,'redraw '+k)
    check(len({v for l in plans for v in l['streams'].values()})==12,'seed collision')
    print('ENV',env,flush=True)
    put(out/'batch.json',enc({p.name:digest(p) for p in [out/'worker.json',*out.glob('rep?.json'),*out.glob('rep?.u8')]}))
    bundle(out,'locks',[out/'batch.json',*(out/p for p in json.loads((out/'batch.json').read_bytes()))])
    for rep in range(3):
        series=plan(rep,archive,out)
        for name in worker['order'][rep]:
            key=f'rep{rep}-{name}'
            dest=out/key
            if not (dest/'summary.json').exists():
                partial=out/(key+'.partial-'+str(time.time_ns()))
                print('START',key,flush=True)
                run_one(archive,name,series,partial,out)
                partial.rename(dest)
            check((dest/'config.json').is_file(),'incomplete cell')
            bundle(out,key,sorted(dest.iterdir()))
            gc.collect()
        del series
        gc.collect()
    print('FINISHED 18/18',flush=True)

def bundle(out,key,paths):
    zpath=out/(key+'.zip')
    if not zpath.is_file():
        temp=zpath.with_suffix('.tmp')
        with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for p in paths:z.write(p,p.relative_to(out).as_posix())
        temp.rename(zpath)
    print('DONE',key,digest(zpath),flush=True)

def run_one(archive,name,series,dest,out):
    lock,clients,meta,rates,domain=series
    method='clusflot' if name=='prefix' else name
    args=['--method',method,'--archive',str(archive),'--device','cuda','--seed',str(lock['seed']),
        '--scenario','feature-drift','--rounds','40','--drift-after','20','--clients','30','--groupnorm',
        '--optimizer','sgd','--lr','0.01','--local-epochs','3','--mscfl-pre-epochs','1','--batch-size','128']
    if method in ('clusflot','subflot'):args+=['--sar-lambda','0.01']
    if method=='clusflot':args+=['--alpha','0.7','--embedding-c','--active-conv1-direction','--cluster-mean-direction']
    if name=='prefix':args+=['--ablation','prefix']
    # Only the input allocation and output handler change. The paired data and SGD are common.
    def inputs(*a,**kw):
        check(kw['scenario']=='feature' and kw['client_count']==30,'feature protocol')
        return clients,deepcopy(meta)
    def assignment(ids,seed):
        check(ids==IDS,'order')
        return dict(rates),deepcopy(domain)
    count=0
    original_emd,original_round=ot.emd,hb._round
    def counted(*a,**kw):
        nonlocal count
        count+=1
        return original_emd(*a,**kw)
    def monitored(*a,**kw):
        before=count
        row,details=original_round(*a,**kw)
        check(row['emd_solves']==count-before,'EMD counter')
        row['observed_emd']=count-before
        return row,details
    def emit(server,people,scenario,params,data,cfg,**opts):
        check(not opts and scenario==domain and cfg['pruning_rates']==rates,'pairing')
        for k in ['manifest_sha256','initial_model_sha256','seed','shifted_subjects','initial_label_offsets','post_shift_label_offsets']:
            check(cfg[k]==lock[k],k)
        cfg.pop('protocol_seed')
        cfg.update(rep=lock['rep'],method_key=name,streams=lock['streams'],scenario='feature-drift',
                   lock_sha256=digest(out/f"rep{lock['rep']}.json"),batch_sha256=digest(out/'batch.json'))
        if name=='prefix':
            cfg['method_settings'].update(warmup_head_projection='fixed_prefix_on_shared_reference',
               warmup_diagnostic_ot='none',warmup_cluster_initialization='per_cluster_prefix',
               warmup_embedding_definition='unit_rho_centered_conv_plus_unit_global_centered_prefix_head')
        dest.mkdir()
        hb._write_run(server,people,scenario,params,data,cfg,dest)
        check(json.loads((dest/'summary.json').read_bytes())['total_emd_solves']==count,'total EMD')
    orig=bench.load_cifar10_clients,bench._assign_clients,bench._run,sys.argv
    try:
        bench.load_cifar10_clients,bench._assign_clients,bench._run=inputs,assignment,emit
        sys.argv=['run_cifar_bench.py']+args
        hb._round,ot.emd=monitored,counted
        bench.main()
    finally:
        hb._round,ot.emd=original_round,original_emd
        bench.load_cifar10_clients,bench._assign_clients,bench._run,sys.argv=orig

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive',required=True,type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'results')
    args=parser.parse_args()
    worker(args.archive,args.output)
