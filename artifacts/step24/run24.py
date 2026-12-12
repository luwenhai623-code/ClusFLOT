"""Step 24 execution. The historical runtime is used directly, with no source edits."""
import argparse, gc, hashlib, json, platform, sys, tempfile, types
from pathlib import Path
from copy import deepcopy
BASE=Path(__file__).resolve().parent
ROOT=BASE/'frozen'
REF=BASE/'reference'
sys.path[:0]=[str(ROOT),str(ROOT/'runtime')]
import worker21 as w
import run19, locks23
from run21 import state
from mech24 import convert, SWAP, TAU
from worker21 import torch, ot, np, hb, read, check, digest, enc, sha, put, advance
SOURCE='ba10a41201077d49c375c7b877fda4e329d345ec872772b76835438fca99d248'
POLICIES={'single_tau':TAU,'wave_tau':TAU,'wave':'base','wave_cross':'confirm2_cross',
          'swap':SWAP,'k2':'base','k4':'base'}
DECISION=('r21_upload_sha256','triggered','threshold','cost','direction_cosine',
          'source_cluster','candidate_similarities','candidate_residuals')


def matrix():
    for ds in ('har','cifar'):
        for r in range(5):
            yield ds,r,'clusflot','single_tau'
            if r>=3:continue
            if ds=='cifar' and r>0:
                for v in ('wave','wave_cross'):yield ds,r,'clusflot',v
            yield ds,r,'clusflot','wave_tau'
            for m in ('clusflot','prefix'):
                for v in ('swap','k2','k4'):yield ds,r,m,v


def key(job):
    ds,r,m,v=job
    return f'{ds}-r{r}-{m}-{v}'


def inputs():
    lock=BASE/'source24.json'
    check(digest(lock)==SOURCE,'source manifest')
    for k,h in read(lock)['files'].items():
        check(digest(BASE/k)==h['sha256'],k)
    locks23.verify_design()
    runtime={p.relative_to(ROOT/'runtime').as_posix():digest(p) for p in (ROOT/'runtime').rglob('*.py')}
    pinned={k[len('frozen/runtime/'):]:v['sha256'] for k,v in read(lock)['files'].items() if k.startswith('frozen/runtime/') and k.endswith('.py')}
    check(runtime==pinned,'Step 21 runtime file set')
    for name,h in read(ROOT/'locks/cifar/worker.json')['runtime'].items():
        check(runtime[name]==h,'Step 19 runtime '+name)
    return {p:digest(BASE/p) for p in ('run24.py','mech24.py','mech23.py','locks23.py','source24.json')}


def environment(strict=True,device='auto'):
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic=True
    cuda=torch.cuda.is_available() and device!='cpu'
    if device=='cuda':check(cuda,'CUDA requested but unavailable')
    if strict:check(cuda and torch.cuda.device_count()==1,'strict mode requires the audited CUDA device')
    uuid=getattr(torch.cuda.get_device_properties(0),'uuid',None) if cuda else None
    core=dict(gpu=torch.cuda.get_device_name(0) if cuda else None,torch=str(torch.__version__),
              pot=ot.__version__,cuda=torch.version.cuda,threads=torch.get_num_threads(),
              gpu_uuid_sha256=sha(str(uuid).encode()) if uuid is not None else None)
    actual=dict(environment=core,device='cuda' if cuda else 'cpu',mode='strict-hw' if strict else 'portable',
                python=platform.python_version(),os=platform.system(),os_release=platform.release(),
                architecture=platform.machine(),numpy=np.__version__,cuda_available=torch.cuda.is_available(),
                device_count=torch.cuda.device_count() if torch.cuda.is_available() else 0,
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                bf16=bool(cuda and torch.cuda.is_bf16_supported()))
    old=read(ROOT/'locks/cifar/worker.json')
    required=dict(old['environment'],gpu_uuid_sha256=old['gpu_uuid_sha256'])
    actual['differences']=sorted(k for k in required if core[k]!=required[k])
    if strict:
        check(not actual['differences'],'strict hardware mismatch '+','.join(actual['differences']))
        check(w.env()==core,'Step 21 environment verification')
    return actual


def batch_for(ds,r,archive,strict):
    if ds=='har':
        return w.har_data.load(archive,r) if r<3 else locks23.load23(ds,archive,r)
    check(digest(archive)==run19.frozen['rep0']['archive_sha256'],'CIFAR data')
    folder=(ROOT if r<3 else BASE)/'locks/cifar'
    path=folder/f'rep{r}.json'
    lock=read(path)
    # Rebuild the entire ownership vector in a temporary directory. Different
    # architectures can initialize floating point tensors with different bytes.
    env=dict(vars(run19))
    if not strict:
        env['frozen']=deepcopy(run19.frozen)
        env['frozen']['rep0'].pop('initial_model_sha256',None)
    allocate=types.FunctionType(run19.plan.__code__,env)
    with tempfile.TemporaryDirectory() as tmp:
        proof,clients,_,rates,domain=allocate(r,archive,Path(tmp))
        vector=f'rep{r}.u8'
        check((Path(tmp)/vector).read_bytes()==(folder/vector).read_bytes(),'CIFAR individual allocations')
    expected=deepcopy(proof)
    if not strict:expected['initial_model_sha256']=lock['initial_model_sha256']
    check(enc(expected)==path.read_bytes(),'CIFAR allocation lock')
    arrays={phase:{i:(p.arrays('train',offsets[i]),p.arrays('test',offsets[i]),offsets[i],
                      phase and i in domain.shifted_subjects) for i,p in clients.items()}
            for phase,offsets in [(False,domain.initial_offsets),(True,domain.post_shift_offsets)]}
    return clients,rates,domain,arrays,proof


def identity(people):
    roster=lambda flag:sorted(int(i) for i,p in people.items() if p[flag])
    return dict(r21_inputs_sha256=sha(enc({i:[p[k] for k in DECISION] for i,p in people.items()})),
                r21_uploads_sha256=sha(enc({i:p['r21_upload_sha256'] for i,p in people.items()})),
                r21_movers_sha256=sha(enc(roster('migrated'))),r21_alarms_sha256=sha(enc(roster('triggered'))))


def launch_one(job,batch,actual,code):
    ds,r,m,v=job
    strict=actual['mode']=='strict-hw'
    k=key(job)
    src=REF/key((ds,r,m,'base'))
    original=read(src/'config.json')
    def lookup(p):
        return digest(BASE/p.relative_to(ROOT) if r>=3 and p==ROOT/f'locks/{ds}/rep{r}.json' else p)
    instance=types.FunctionType(w.instance.__code__,dict(vars(w),env=lambda:actual['environment'],digest=lookup))
    server,opts,cfg=instance(ds,r,m,v,0. if ds=='har' else .01,batch)
    opts.device=cfg['device']=actual['device']
    opts.vision_fast_path=cfg['vision_fast_path']=bool(ds=='cifar' and actual['bf16'])
    K={'k2':2,'k4':4}.get(v,3)
    if K!=3:server.cluster_count=K
    cfg.update(step='24B' if v=='swap' else ('24C' if K!=3 else '24A'),
               runner_sha256=code['run24.py'],intervention_sha256=code['mech24.py'],
               code24=code,cluster_count=K,policy=POLICIES[v],mode=actual['mode'],
               environment_actual_sha256=sha(enc(actual)))
    for name in ['lock_sha256','local_epochs','batch_size','lr','optimizer','sar_lambda','alpha',
                 'pruning_rates','initial_label_offsets','post_shift_label_offsets','shifted_subjects']:
        check(json.loads(enc(cfg[name]))==original[name],k+' '+name)
    if strict:
        check(cfg['initial_model_sha256']==original['initial_model_sha256'],'initial model')
    rows,logs=[],[]
    if v=='swap':
        # R20 tensor files were not archived. Rebuild a single identical parent
        # under the original code and intervene only on its hash-checked clone.
        advance(server,opts,cfg,batch,1,20,rows,logs)
        cfg.update(r20_state_sha256=state(server),shared_clients_sha256=sha(b''.join(logs)),
                   shared_through_round=20,policy_start=21,directional_from=22)
        if strict:
            for field in ('r20_state_sha256','shared_clients_sha256'):check(cfg[field]==original[field],k+' '+field)
        branch=convert(deepcopy(server),SWAP)
        check(state(branch)==cfg['r20_state_sha256'],'R20 clone')
        advance(branch,opts,cfg,batch,21,21,rows,logs)
        people=json.loads(logs[-1])['clients']
        cfg.update(identity(people))
        ref=(src/'clients.jsonl').read_bytes().splitlines(keepends=True)[20]
        matched=(REF/key((ds,r,m,'min_nonsrc_matched'))/'clients.jsonl').read_bytes().splitlines(keepends=True)[20]
        cfg.update(r21_matched_log_sha256=sha(logs[-1]))
        if strict:
            check(identity(people)==identity(json.loads(ref)['clients'])==identity(json.loads(matched)['clients']),'R21 inputs')
            check(cfg['r21_inputs_sha256']==original['r21_inputs_sha256'],'decision lock')
            check(matched==logs[-1],'R21 matched action log')
        advance(branch,opts,cfg,batch,22,40,rows,logs)
    else:
        convert(server,POLICIES[v])
        cfg['policy_start']=1
        if v.startswith('wave'):
            clients,rates,domain,full,lock=batch
            order=np.random.default_rng(np.random.SeedSequence([0x535447,42+r])).permutation(sorted(domain.shifted_subjects)).tolist()
            first,second=order[:4],order[4:]
            mid={False:full[False],True:{i:full[i in first][i] for i in clients}}
            cfg.update(drift_after=15,shifts={16:first,26:second})
            opts.drift_after=15
            advance(server,opts,cfg,(clients,rates,domain,mid,lock),1,25,rows,logs)
            advance(server,opts,cfg,batch,26,40,rows,logs)
        else:advance(server,opts,cfg,batch,1,40,rows,logs)
    if strict:
        def uploads(raw):return {i:p['r1_upload_sha256'] for i,p in json.loads(raw)['clients'].items()}
        check(uploads(logs[0])==uploads((src/'clients.jsonl').read_bytes().splitlines()[0]),k+' R1')
    check(len(json.loads(rows[0]['cluster_sizes']))==K,'K')
    w.save(k,cfg,rows,logs)


def execute(jobs,archives,output,actual,code):
    output.mkdir(parents=True,exist_ok=True)
    w.OUT=output
    rec=output/'machine'
    rec.mkdir(exist_ok=True)
    put(rec/'environment_actual.json',enc(actual))
    w.package(rec)
    last=None
    batch=None
    for job in jobs:
        ds,r,m,v=job
        if w.done(key(job)):
            c=read(output/key(job)/'config.json')
            check(c['code24']==code and c['environment_actual_sha256']==sha(enc(actual)),'conflicting previous output')
            continue
        if last!=(ds,r):
            del batch
            gc.collect()
            batch=batch_for(ds,r,archives[ds],actual['mode']=='strict-hw')
            last=(ds,r)
        print('START',key(job),flush=True)
        launch_one(job,batch,actual,code)
        gc.collect()


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--har',type=Path,required=True)
    ap.add_argument('--cifar',type=Path,required=True)
    a=ap.parse_args()
    actual=environment()
    code=inputs()
    print('ENV',actual,code,flush=True)
    execute(list(matrix()),vars(a),BASE/'results',actual,code)
    print('FINISHED Step24',flush=True)
