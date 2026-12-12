"""Extra closed-loop operating point comparison. Freeze before starting training."""
from worker21 import *
from run21 import state
from thresholds21 import choose,SCORES,DEFAULT

def probe(path,idx,score,kappa):
    """CIFAR training-score path. Skip all evaluation calls and discard label metrics."""
    folder=OUT/f'probe{idx}'
    if done_special(folder):return
    folder.mkdir(exist_ok=True)
    clients,rates,domain,data,lock=cifar(path,0)
    safe={k:{i:(a,None,d,changed) for i,(a,_,d,changed) in vals.items()} for k,vals in data.items()}
    srv,opts,cfg=instance('cifar',0,'clusflot','probe',.01,(clients,rates,domain,safe,lock))
    srv.score=score
    srv.kappa=kappa
    old=hb.evaluate_client
    def no_eval(model,batch,*a,**kw):
        check(batch is None,'probe evaluation forbidden')
        return {}
    signals=[]
    hb.evaluate_client=no_eval
    try:
        for t in range(1,22):
            packets,uploads={},{}
            for i in clients:
                packet=packets[i]=srv.dispatch(t,i)
                uploads[i],_=hb._one_client(packet,*safe[t>20][i][:2],t,i,opts)
            people=srv.finish_round(t,packets,uploads)['clients']
            rec={i:{k:p[k] for k in ('transport_cost','direction_cosine','triggered','eligible','migration_age','emd_solves')}
                 for i,p in people.items()}
            signals.append(compact(dict(round=t,clients=rec)))
            if t%5==0:print('CALIBRATION',idx,t,flush=True)
    finally:hb.evaluate_client=old
    put(folder/'signals.jsonl',b''.join(signals))
    cfg.update(score=score,kappa=kappa,evaluation='disabled',rounds=21,runner_sha256=digest(ROOT/'matched21.py'))
    put(folder/'config.json',enc(cfg))
    package(folder)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--cifar',type=Path,required=True)
    ap.add_argument('--har',type=Path,required=True)
    args=ap.parse_args()
    print('MATCH',env())
    selection=OUT/'selection'/'selection.json'
    plan={ds:choose(OUT,ds) for ds in ('har','cifar')}
    sources=list(DEFAULT)
    # Additional paths are only used when no nonzero common operating point exists.
    for j,(kind,kappa) in enumerate([('composite',1.e6),('direction',3.5),('composite',2.6),('residual',1.),('direction',4.5)]):
        if plan['cifar']['choice']:break
        probe(args.cifar,j,kind,kappa)
        sources.append(f'probe{j}')
        plan['cifar']=choose(OUT,'cifar',sources)
    print('JOINT', {ds:p['joint'] for ds,p in plan.items()},flush=True)
    folder=OUT/'operating'
    folder.mkdir(exist_ok=True)
    put(folder/'points.json',enc(plan))
    if not done_special(folder):package(folder)
    for ds in plan:
        check(plan[ds]['choice'],'no positive shared point '+ds)
        har=ds=='har'
        batch=har_data.load(args.har,0) if har else cifar(args.cifar,0)
        lam=read(selection)['selected']['clusflot'] if har else .01
        for score in SCORES:
            var='eq'+score
            key=f'{ds}-r0-clusflot-{var}'
            if done(key):continue
            info=plan[ds]['choice'][score]
            server,opts,cfg=instance(ds,0,'clusflot',var,lam,batch)
            server.kappa=info['kappa']
            server.score=score
            cfg.update(runner_sha256=digest(ROOT/'matched21.py'),score=score,kappa=server.kappa,
                       threshold_code_sha256=digest(ROOT/'thresholds21.py'),points_sha256=digest(folder/'points.json'),
                       selection_sha256=digest(selection) if har else None,rule_from_r21='direction')
            rows,logs=[],[]
            advance(server,opts,cfg,batch,1,20,rows,logs)
            cfg.update(r20_state_sha256=state(server),shared_clients_sha256=sha(b''.join(logs)))
            advance(server,opts,cfg,batch,21,40,rows,logs)
            early=[[t,int(i)] for t,log in enumerate(logs[:20],1) for i,p in json.loads(log)['clients'].items() if p['triggered']]
            first=sorted(int(i) for i,p in json.loads(logs[20])['clients'].items() if p['triggered'] and p['in_shift_group'])
            cfg.update(path_confirmed=sorted(info['early'])==sorted(early),first_confirmed=first==info['first'])
            print('MATCHED',key,cfg['path_confirmed'],cfg['first_confirmed'],len(first),flush=True)
            save(key,cfg,rows,logs)
    print('FINISHED matched',flush=True)

def done_special(folder):
    z=folder.with_suffix('.zip')
    if not z.exists():return False
    print('DONE',folder.name,digest(z),flush=True)
    return True
if __name__=='__main__':main()
