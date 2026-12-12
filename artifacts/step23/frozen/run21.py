"""Steps 21B, 21C (final), 22. Only the validation lock selects HAR lambdas."""
from worker21 import *
import math, random
from io import BytesIO

def state(s):
    """Stable digest of a checkpoint, including tensors, caches and control state."""
    def canonical(obj):
        if isinstance(obj,torch.nn.Module):return ['model',hb._model_digest(obj)]
        if isinstance(obj,torch.Tensor):
            return [str(obj.dtype),list(obj.size()),sha(obj.detach().cpu().contiguous().numpy().tobytes())]
        if isinstance(obj,np.ndarray):return [str(obj.dtype),list(obj.shape),sha(obj.tobytes())]
        if isinstance(obj,dict):return {str(k):canonical(v) for k,v in obj.items()}
        if isinstance(obj,(tuple,list)):return [canonical(x) for x in obj]
        if isinstance(obj,set):return canonical(sorted(obj))
        if hasattr(obj,'__dict__'):return [type(obj).__name__,canonical(vars(obj))]
        if isinstance(obj,np.generic):return obj.item()
        return obj
    return sha(enc(canonical(s)))

def group(ds,r,m,variants,lam,batch,selection_hash=None):
    v=variants[0]
    stem=f'{ds}-r{r}-{m}-'
    needed=[b for b in variants if not done(stem+b)]
    if not needed:return
    s,opts,cfg=instance(ds,r,m,v,lam,batch)
    cfg.update(runner_sha256=digest(ROOT/'run21.py'),selection_sha256=selection_hash)
    shared,log=[],[]
    advance(s,opts,cfg,batch,1,20,shared,log)
    frozen=state(s)
    rng=(torch.random.get_rng_state(),torch.cuda.get_rng_state(),random.getstate(),np.random.get_state())
    prefix_sha=sha(b''.join(log))
    if v=='global' or v in ('direction','residual'):
        def uploads(entry):return {i:p['r1_upload_sha256'] for i,p in json.loads(entry)['clients'].items()}
        with (OUT/(stem+'base')/'clients.jsonl').open('rb') as f:check(uploads(f.readline())==uploads(log[0]),'R1 upload changed')
    gate=None
    for branch in needed:
        key=stem+branch
        server=deepcopy(s)
        check(frozen==state(server),'checkpoint mismatch '+key)
        torch.random.set_rng_state(rng[0]);torch.cuda.set_rng_state(rng[1])
        random.setstate(rng[2]);np.random.set_state(rng[3])
        args=deepcopy(opts)
        data=dict(cfg,variant=branch,r20_state_sha256=frozen,shared_clients_sha256=prefix_sha,
                  shared_through_round=20,group_variants=variants)
        if branch=='static':data['scenario']=args.scenario='static'
        if branch=='late':data['drift_after']=args.drift_after=21
        if m in CORE:
            if branch in ('stay','min'):server.rule=branch
            data['rule_from_r21']=server.rule
        rows,records=list(shared),list(log)
        advance(server,args,data,batch,21,21,rows,records)
        if m in CORE[:2] and branch in ('base','min','stay'):
            people=json.loads(records[-1])['clients']
            now=sha(enc({i:[p[k] for k in ['r21_upload_sha256','triggered','threshold','cost','direction_cosine',
                   'source_cluster','candidate_similarities','candidate_residuals']] for i,p in people.items()}))
            if gate is None:gate=now
            check(gate==now,'R21 decision inputs changed')
            data['r21_inputs_sha256']=now
        advance(server,args,data,batch,22,40,rows,records)
        save(key,data,rows,records)
        del server
        gc.collect()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cifar',type=Path,required=True)
    p.add_argument('--har',type=Path,required=True)
    p.add_argument('--phase',choices=('all','cifar','har'),default='all')
    a=p.parse_args()
    print('ENV',env(),flush=True)
    for ds in ('har','cifar'):
        if a.phase not in ('all',ds):continue
        har=ds=='har'
        if har:
            lock=OUT/'selection'/'selection.json'
            policy=read(lock)
            for key,h in policy['validation_hashes'].items():check(digest(OUT/key/'summary.json')==h,'validation')
            check(len(policy['validation_hashes'])==24,'unlocked grid')
            lams=policy['selected']
        for r in range(3):
            batch=har_data.load(a.har,r) if har else cifar(a.cifar,r)
            def run(m,*variants):
                lam=(lams['clusflot' if m=='hybrid' else m] if har else .01) if m in CORE else float(m=='subflot')
                group(ds,r,m,list(variants),lam,batch,digest(lock) if har else None)
            for m in CORE[:2]:
                extras=['static'] if har else (['late'] if m=='clusflot' else [])
                run(m,'base','stay','min',*extras)
            run('hybrid','base')
            run('clusflot','global')
            if r==0:
                run('clusflot','direction')
                run('clusflot','residual')
            if har:
                for m in ('heterofl','fedrolex','mscfl','subflot'):run(m,'base','static')
            else:
                for m in (*CORE,'mscfl','heterofl'):run(m,'partial')
                run('clusflot','wall')
            del batch
            gc.collect()
            print('COHORT COMPLETE',ds,r,flush=True)
    print('FINISHED',a.phase,flush=True)
if __name__=='__main__':main()
