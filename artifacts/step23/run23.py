"""Single-worker Step 23 tests. Freeze validation before entering any test path."""
import random
import types
from time import perf_counter_ns
from validate23 import *
from run21 import state
from mech23 import convert
from locks23 import load23, thresholds

REF = read(BASE/'reference23.json')
PICK = OUT/'selection'/'selection_step23.json'
GUARDS={'cross':'confirm2_cross', 'margin':'confirm2_margin005'}
ROUTES=('min_nonsrc_matched','min_nonsrc_all')
INPUT_FIELDS=('r21_upload_sha256','triggered','threshold','cost','direction_cosine',
              'source_cluster','candidate_similarities','candidate_residuals')


def init(ds,r,m,v,lam,batch):
    # The frozen instance() hardcodes ROOT for the lock receipt. Redirect just
    # that digest lookup for independent draws, never the runtime or old locks.
    def lookup(path):
        return digest(BASE/path.relative_to(ROOT) if r>=3 and path==ROOT/f'locks/{ds}/rep{r}.json' else path)
    fn=types.FunctionType(instance.__code__,dict(vars(worker21),digest=lookup))
    s,o,c=fn(ds,r,m,'partial' if v=='warm' else v,lam,batch)
    c.update(variant=v,runner_sha256=digest(BASE/'run23.py'),
             intervention_sha256=digest(BASE/'mech23.py'),
             reference_sha256=digest(BASE/'reference23.json'),
             selection_step23_sha256=digest(PICK),holdout_runner_sha256=digest(BASE/'locks23.py'))
    if r<3:
        ref=REF[f'{ds}-r{r}-clusflot-base']
        for k in ('initial_model_sha256','environment','lock_sha256'):
            check(c[k]==ref[k],k)
    return s,o,c


def rng():
    return (torch.random.get_rng_state(),torch.cuda.get_rng_state(),random.getstate(),np.random.get_state())


def restore(saved):
    torch.random.set_rng_state(saved[0]);torch.cuda.set_rng_state(saved[1])
    random.setstate(saved[2]);np.random.set_state(saved[3])


def run_a(r,batch,picks):
    pairs=[('zero','zstatic',0.)]
    if picks['subflot'] not in (0.,1.):pairs.append(('chosen','cstatic',picks['subflot']))
    for abrupt,static,lam in pairs:
        stem=f'har-r{r}-subflot-'
        need=[v for v in (abrupt,static) if not done(stem+v)]
        if not need:continue
        s,o,c=init('har',r,'subflot',abrupt,lam,batch)
        first,logs=[],[]
        advance(s,o,c,batch,1,20,first,logs)
        c.update(step='23A',r20_state_sha256=state(s),shared_clients_sha256=sha(b''.join(logs)),shared_through_round=20)
        saved=rng()
        for v in need:
            server,opts,cfg=deepcopy(s),deepcopy(o),dict(c,variant=v)
            check(state(server)==c['r20_state_sha256'],'SubFLOT R20 clone')
            if v==static:cfg['scenario']=opts.scenario='static'
            rows,records=first.copy(),logs.copy()
            restore(saved)
            advance(server,opts,cfg,batch,21,40,rows,records)
            save(stem+v,cfg,rows,records)
    tests=[('dense','base',0.)]
    if picks['hybrid']!=0.:tests.append(('hybrid','chosen',picks['hybrid']))
    for m,v,lam in tests:
        key=f'har-r{r}-{m}-{v}'
        if done(key):continue
        s,o,c=init('har',r,'clusflot' if m=='dense' else m,v,lam,batch)
        if m=='dense':convert(s,'dense')
        rows,logs=[],[]
        advance(s,o,c,batch,1,1,rows,logs)
        r1={i:[p['r1_upload_sha256'],p['cluster']] for i,p in json.loads(logs[0])['clients'].items()}
        if m=='dense':check(r1==REF[f'har-r{r}-clusflot-base']['r1_assignments'],'R1 lock')
        advance(s,o,c,batch,2,40,rows,logs)
        c.update(step='23A',arm=m,r1_sha256=sha(enc(r1)),mapping=m)
        save(key,c,rows,logs)


def gate(record):
    people=json.loads(record)['clients']
    gatehash=sha(enc({i:[p[k] for k in INPUT_FIELDS] for i,p in people.items()}))
    return gatehash, sorted(int(i) for i,p in people.items() if p['migrated'])


def receive21(s,o,c,batch,rows,logs):
    captured={}
    original=Mechanism.finish_round
    def capture(self,t,packets,uploads):
        check(t==21 and not captured,'capture R21 once')
        captured.update(packets=packets,uploads=uploads)
        return original(self,t,packets,uploads)
    Mechanism.finish_round=capture
    try:advance(s,o,c,batch,21,21,rows,logs)
    finally:Mechanism.finish_round=original
    return captured['packets'],captured['uploads']


def bench(ds,r,pre,packets,uploads,cfg,log):
    name=f'bench-{ds}-r{r}'
    folder=OUT/name
    if (OUT/(name+'.zip')).exists():
        print('DONE',name,digest(OUT/(name+'.zip')),flush=True)
        return
    source=json.loads(log)['clients']
    expected={int(i):(p['triggered'],p['cluster']) for i,p in source.items()}
    alarms=sorted(i for i,p in expected.items() if p[0])
    upload_hash={i:hb._model_digest(u.model) for i,u in uploads.items()}
    check(len(uploads)==30 and all(source[str(i)]['r21_upload_sha256']==h for i,h in upload_hash.items()),'tensors')
    identity=state((packets,uploads))
    trials=[]
    for j in range(11):
        switches=(False,True) if (r+j)%2 else (True,False)
        for order,on in enumerate(switches):
            srv=convert(deepcopy(pre),'base',scheduled=on)
            check(state(srv)==cfg['r20_state_sha256'],'benchmark state')
            original=ot.emd
            calls=0
            def count(*a,**kw):
                nonlocal calls
                calls+=1
                return original(*a,**kw)
            ot.emd=count
            try:
                start=perf_counter_ns()
                out=srv.finish_round(21,packets,uploads)
                elapsed=perf_counter_ns()-start
            finally:ot.emd=original
            check({i:(p['triggered'],p['cluster']) for i,p in out['clients'].items()}==expected,'benchmark decisions')
            check(all(p['scheduled']==on for p in out['clients'].values()),'refresh switch')
            h=2 if ds=='har' else 4
            check(out['emd_solves']==calls==h*((30+2*len(alarms)) if on else (3*len(alarms))),'benchmark EMD')
            terminal=state(srv)
            if on:check(terminal==cfg['r21_state_sha256'],'benchmark true terminal')
            check(identity==state((packets,uploads)),'benchmark packet mutation')
            trials.append(dict(trial=j,order=order,scheduled=on,warmup=j==0,elapsed_ns=elapsed,
                               actual_emd=calls,alarms=alarms,terminal_sha256=terminal))
            del srv,out
    folder.mkdir(exist_ok=True)
    put(folder/'trials.json',enc(dict(config=cfg,trials=trials,packet_sha256=identity,uploads=upload_hash)))
    package(folder)


def guards(stem,s,o,c,batch,rows,logs,need,saved):
    for v in need:
        branch=convert(deepcopy(s),GUARDS[v])
        check(state(branch)==c['r21_state_sha256'],'R21 guard fork')
        cfg=dict(c,variant=v,guard=GUARDS[v],guard_start=22,step='23C',shared_through_round=21,
                 r20_clients_sha256=c['shared_clients_sha256'],shared_clients_sha256=c['r21_clients_sha256'])
        records,stats=logs.copy(),rows.copy()
        restore(saved)
        advance(branch,deepcopy(o),cfg,batch,22,40,stats,records)
        save(stem+v,cfg,stats,records)
        del branch
        gc.collect()


def branches(ds,r,m,batch):
    stem=f'{ds}-r{r}-{m}-'
    ref=REF[stem+'base']
    unified=m=='clusflot'
    guard=ds=='har' and unified
    need=[v for v in ROUTES if not done(stem+v)]
    protections=[v for v in GUARDS if not done(stem+v)] if guard else []
    if not need and not protections and (not unified or (OUT/f'bench-{ds}-r{r}.zip').exists()):return
    s,o,c=init(ds,r,m,'base',0. if ds=='har' else .01,batch)
    rows,logs=[],[]
    advance(s,o,c,batch,1,20,rows,logs)
    c.update(r20_state_sha256=state(s),shared_clients_sha256=sha(b''.join(logs)),shared_through_round=20)
    saved=rng()
    for k in ('r20_state_sha256','shared_clients_sha256'):check(c[k]==ref[k],stem+k)
    base=deepcopy(s)
    check(state(base)==c['r20_state_sha256'],'R20 clone')
    r21,l21=rows.copy(),logs.copy()
    restore(saved)
    packets,uploads=receive21(base,o,c,batch,r21,l21)
    rng21=rng()
    decision,departures=gate(l21[-1])
    check((decision,departures)==(ref['r21_inputs_sha256'],ref['departures']),'historical decision')
    c.update(r21_inputs_sha256=decision,base_departures=departures,r21_state_sha256=state(base),
             r21_clients_sha256=sha(b''.join(l21)),r21_sha_source='historical R20 + R21 replay')
    check(c['r21_clients_sha256']==ref['r21_clients_sha256'],'through R21')
    replay=deepcopy(s)
    replay.finish_round(21,packets,uploads)
    c['r21_replay_sha256']=state(replay)
    check(c['r21_state_sha256']==state(replay),'R21 terminal')
    witness=[]
    restore(rng21)
    advance(replay,o,c,batch,22,22,[],witness)
    c['r22_witness_sha256']=sha(witness[0])
    check(c['r22_witness_sha256']==ref['r22_row_sha256'],'R22 replay')
    del replay
    print('LOCKED',stem,c['r20_state_sha256'],c['r21_state_sha256'],flush=True)
    if unified:bench(ds,r,s,packets,uploads,c,l21[-1])
    del packets,uploads
    for v in need:
        branch=convert(deepcopy(s),v)
        check(state(branch)==c['r20_state_sha256'],'R20 branch')
        cfg=dict(c,variant=v,step='23B',rule_from_r21=v)
        # The archived terminal witness belongs only to the directional control.
        for field in ('r21_clients_sha256','r21_state_sha256','r21_replay_sha256','r22_witness_sha256','r21_sha_source'):
            cfg['directional_'+field]=cfg.pop(field)
        stats,records=rows.copy(),logs.copy()
        restore(saved)
        advance(branch,o,cfg,batch,21,21,stats,records)
        inputs,moved=gate(records[-1])
        check(inputs==decision,'R21 inputs')
        if v==ROUTES[0]:check(moved==departures,'departure mismatch')
        advance(branch,o,cfg,batch,22,40,stats,records)
        save(stem+v,cfg,stats,records)
        del branch
        gc.collect()
    guards(stem,base,o,c,batch,r21,l21,protections,rng21)


def waves(ds,r,batch):
    clients,rates,domain,full,lock=batch
    order=np.random.default_rng(np.random.SeedSequence([0x535447,42+r])).permutation(sorted(domain.shifted_subjects)).tolist()
    first,second=order[:4],order[4:]
    mid={False:full[False],True:{i:full[i in first][i] for i in clients}}
    for v,policy in [('wave','base')]+[('wave_'+k,p) for k,p in GUARDS.items()]:
        key=f'{ds}-r{r}-clusflot-{v}'
        if done(key):continue
        s,o,c=init(ds,r,'clusflot',v,0. if ds=='har' else .01,batch)
        convert(s,policy)
        c.update(drift_after=15,shifts={16:first,26:second},guard=policy,guard_start=1,step='23C')
        o.drift_after=15
        rows,logs=[],[]
        advance(s,o,c,(clients,rates,domain,mid,lock),1,25,rows,logs)
        advance(s,o,c,batch,26,40,rows,logs)
        if ds=='cifar' and v=='wave':
            check(sha(b''.join(logs))==REF['cifar-r0-clusflot-two']['clients_sha256'],'wave replay')
        save(key,c,rows,logs)
        del s
        gc.collect()


def warm(r,batch):
    for m in (*CORE,'heterofl'):
        key=f'cifar-r{r}-{m}-warm'
        if done(key):continue
        s,o,c=init('cifar',r,m,'warm',0. if m=='heterofl' else .01,batch)
        plan=cohort(r)
        plan[0]=list(range(1,31))
        c.update(step='23D',q_r1=1.,cohort_sha256=sha(enc(plan)),r1_full=True)
        rows,logs=[],[]
        advance(s,o,dict(c,q=1.),batch,1,1,rows,logs)
        advance(s,o,c,batch,2,40,rows,logs)
        check([sorted(map(int,json.loads(row)['clients'])) for row in logs]==plan,'partial sample')
        save(key,c,rows,logs)
        del s
        gc.collect()


def holdout(ds,r,batch):
    points=thresholds(ds)
    for m,v in [(m,'base') for m in CORE]+[('clusflot','eq'+score) for score in points]:
        stem=f'{ds}-r{r}-{m}-'
        key=stem+v
        guard=ds=='har' and m=='clusflot' and v=='base'
        need=[b for b in GUARDS if not done(stem+b)] if guard else []
        exists=done(key)
        if exists and not need:continue
        s,o,c=init(ds,r,m,v,0. if ds=='har' else .01,batch)
        c.update(step='23D',holdout=True)
        if v.startswith('eq'):
            s.score=v[2:]
            s.kappa=points[s.score]
            c.update(score=s.score,kappa=s.kappa,operating_sha256=digest(BASE/'locks/operating.json'))
        rows,logs=[],[]
        advance(s,o,c,batch,1,20,rows,logs)
        c.update(r20_state_sha256=state(s),shared_clients_sha256=sha(b''.join(logs)))
        if guard:
            replay=deepcopy(s)
            packets,uploads=receive21(s,o,c,batch,rows,logs)
            replay.finish_round(21,packets,uploads)
            c.update(r21_state_sha256=state(s),r21_replay_sha256=state(replay),r21_clients_sha256=sha(b''.join(logs)),
                     r21_inputs_sha256=gate(logs[-1])[0])
            check(state(s)==state(replay),'holdout control fork')
            del replay,packets,uploads
            saved=rng()
            guards(stem,s,o,c,batch,rows,logs,need,saved)
            restore(saved)
        else:advance(s,o,c,batch,21,21,rows,logs)
        advance(s,o,c,batch,22,40,rows,logs)
        if not exists:save(key,c,rows,logs)
        else:check(sha(b''.join(logs))==digest(OUT/key/'clients.jsonl'),'holdout replay')
        del s
        gc.collect()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cifar',type=Path,required=True)
    parser.add_argument('--har',type=Path,required=True)
    a=parser.parse_args()
    machine=env()
    policy=read(PICK)
    check(policy['environment']==machine and policy['validation_sha256']==digest(ROOT/'locks/har/validation.json'),'grid environment')
    check(len(policy['validation_hashes'])==24 and policy['runner_sha256']==digest(BASE/'validate23.py'),'grid provenance')
    for key,h in policy['validation_hashes'].items():
        check(digest(OUT/key/'summary.json')==h,'grid summary')
    picks=choose(policy['validation_scores'])
    check(picks==policy['selected'],'grid freeze')
    print('ENV',machine,'SELECTION',picks,flush=True)
    for ds in ('har','cifar'):
        archive=getattr(a,ds)
        for r in range(3):
            batch=har_data.load(archive,r) if ds=='har' else cifar(archive,r)
            if ds=='har':run_a(r,batch,picks)
            for m in CORE[:2]:branches(ds,r,m,batch)
            if r==0 or ds=='har':waves(ds,r,batch)
            if ds=='cifar':warm(r,batch)
            del batch
            gc.collect()
            print('PAIRED COMPLETE',ds,r,flush=True)
    for ds in ('har','cifar'):
        for r in (3,4):
            batch=load23(ds,getattr(a,ds),r)
            holdout(ds,r,batch)
            del batch
            gc.collect()
            print('HOLDOUT COMPLETE',ds,r,flush=True)
    print('FINISHED main',flush=True)


if __name__=='__main__':main()
