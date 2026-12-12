"""Independent matrix calculation of the displayed numerical summaries. Requires NumPy."""
from pathlib import Path
import argparse,csv,json
import numpy as np
ROOT=Path(__file__).resolve().parent

def rows(p):
    with p.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))

def main(src,output):
    units={}
    count=0
    def equal(a,b):
        nonlocal count
        np.testing.assert_allclose(float(a),float(b),rtol=1.e-10,atol=1.e-10)
        count+=1
    def grouped(x,d):
        for k,v in zip(['rep0','rep1','rep2','min','max','mean','std'],[*x,x.min(),x.max(),x.mean(),x.std(ddof=1)]):
            equal(v,d[k])
    for row in rows(output/'units.csv'):
        r,m=int(row['rep']),row['method']
        direct=src/f'rep{r}-{m}'
        lock=json.loads((src/f'rep{r}.json').read_bytes())
        who=np.arange(1,31)
        shift=np.isin(who,lock['shifted_subjects'])
        narrow=np.array([lock['pruning_rates'][str(i)]==.75 for i in who])
        raw=[json.loads(line)['clients'] for line in (direct/'clients.jsonl').read_bytes().splitlines()]
        n=np.bincount(np.fromfile(src/f'rep{r}.u8',dtype='u1')[50000:],minlength=31)[1:]
        v=np.array([[[p[str(i)][s]['correct'] for i in who] for p in raw] for s in ['pre','post']])/n
        if v.shape!=(2,40,30):raise ValueError(v.shape)
        report={}
        for k,mask in [('all',who>0),('shift',shift),('control',~shift)]:
            acc=v[:,:,mask].mean(axis=2)
            report['gain_'+k+'_pp']=100*(acc[1,20:]-acc[0,20:]).mean()
            for j,side in enumerate(['pre','post']):
                report[side+'_r40_'+k]=acc[j,-1]
                if k=='shift':
                    report[side+'_r21_25_shift']=acc[j,20:25].mean()
                    report[side+'_r21_40_shift']=acc[j,20:].mean()
        vn=v[1][21:,:][:,narrow]
        roundtable=rows(direct/'rounds.csv')
        timer=np.array([float(q['receive_s'])+float(q['dispatch_s']) for q in roundtable])
        report.update(narrow_r40=vn[-1].mean(),narrow_r22_40=vn.mean(),
                      narrow_mad_pp=np.abs(np.diff(vn,axis=0)).mean()*100,
                      server_s=timer.mean(),p95_s=np.percentile(timer[20:25],95,method='linear'),
                      peak_s=timer[20:25].max(),emd=sum(int(q['observed_emd']) for q in roundtable))
        for k,t in report.items():equal(t,row[k])
        units[r,m]=report
    if len(units)!=18:raise ValueError('incomplete units')
    for d in rows(output/'summary.csv'):
        k=d['metric']
        if k in units[0,d['method']]:grouped(np.array([units[r,d['method']][k] for r in range(3)]),d)
    pairs=rows(output/'paired_differences.csv')
    if len(pairs)!=64:raise ValueError('incomplete contrasts')
    for d in pairs:
        k=d['metric']
        x=np.array([units[r,d['left']][k]-units[r,d['right']][k] for r in range(3)])*(1 if k.endswith('_pp') else 100)
        grouped(x,d)
    result=dict(passed=True,checks=count,units=len(units),contrasts=len(pairs),
                protocol='Count matrix from clients.jsonl / reconstructed test denominators in rep*.u8; linear p95; paired sample SD.')
    (output/'independent.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--results',type=Path,default=ROOT/'results')
    p.add_argument('--out',type=Path,default=ROOT)
    a=p.parse_args()
    main(a.results,a.out)
