"""Operating points for additional online runs, from synthetic training-shift annotations.

No pre or post accuracy/loss or held-out batch is consumed here. Calibrate on
observed training paths. For a fixed pre-shift alarm sequence, identical client
updates imply identical candidate destinations. Each such path therefore implies
an interval of admissible multipliers for each detector score. Intersect each
interval with the cutoffs for exactly n hits on injected training clients.
"""
import hashlib,json,statistics
from pathlib import Path
from collections import defaultdict
from math import isfinite,inf
BASE=Path(__file__).resolve().parent
SCORES=('composite','direction','residual')
DEFAULT=('base','direction','residual')
def get_signals(root,ds,v):
    source=(root/v/'signals.jsonl' if v.startswith('probe') else root/f'{ds}-r0-clusflot-{v}'/'clients.jsonl')
    output=[]
    with source.open('rb') as f:
        for _ in range(21):
            row=json.loads(f.readline())
            output.append({i:{k:p[k] for k in ('transport_cost','direction_cosine','triggered','eligible','migration_age')} for i,p in row['clients'].items()})
    return output
def intervals(ds,observations,targets,score):
    past=defaultdict(list)
    lower,upper=0.,inf
    hits=[]
    early=[]
    for t,people in enumerate(observations,1):
        for i,p in people.items():
            cost,cos=p['transport_cost'],p['direction_cosine']
            s={'composite':.5*(cost+1.-cos),'direction':1.-cos,'residual':cost}[score]
            buf=past[i]
            eligible=len(buf)==5 and p['migration_age']>=3
            if eligible!=p['eligible']:raise ValueError('opportunity')
            if eligible:
                z=(s-statistics.mean(buf))/max(statistics.pstdev(buf),.08*statistics.mean(buf),1.e-6)
                if t<=20:
                    if p['triggered']:
                        upper=min(upper,z)
                        early.append([t,int(i)])
                    else:lower=max(lower,z)
                elif int(i) in targets:hits.append([z,int(i)])
            if t<21:past[i]=[] if p['triggered'] else (buf+[s])[-5:]
    hits.sort(reverse=True)
    for n in range(1,len(hits)+1):
        left=max(lower,hits[n][0] if n<len(hits) else -inf)
        right=min(upper,hits[n-1][0])
        if right-left>1e-7:
            yield n,dict(kappa=(left+right)/2,interval=[left,right],early=early,first=sorted(i for z,i in hits[:n]))
def choose(root,ds,sources=DEFAULT):
    targets=json.loads((BASE/f'locks/{ds}/rep0.json').read_bytes())['shifted_subjects']
    tables={s:{} for s in SCORES}
    receipt={}
    for source in sources:
        obs=get_signals(root,ds,source)
        receipt[source]=hashlib.sha256(json.dumps(obs,sort_keys=True).encode()).hexdigest()
        for score in SCORES:
            for n,value in intervals(ds,obs,targets,score):
                # Prefer own default training trajectory, otherwise use stable predeclared order.
                if n not in tables[score] or source==DEFAULT[SCORES.index(score)]:
                    tables[score][n]=dict(value,source=source)
    counts=sorted(set.intersection(*(set(x) for x in tables.values())))
    return dict(dataset=ds,sources=list(sources),available={s:sorted(tables[s]) for s in SCORES},joint=counts,training_signals_sha256=receipt,
                choice={s:tables[s][max(counts)] for s in SCORES} if counts else {})
if __name__=='__main__':
    import sys
    print(json.dumps(choose(BASE/'results',sys.argv[1]),indent=2))
