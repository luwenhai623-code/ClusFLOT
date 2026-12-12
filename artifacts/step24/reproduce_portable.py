"""Reproduce specified Step 24 runs on audited hardware or a different CUDA/CPU host."""
import argparse
import csv
import hashlib
import json
import platform
import statistics
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
PIN={
    'source24.json':'ba10a41201077d49c375c7b877fda4e329d345ec872772b76835438fca99d248',
    'run24.py':'d9a89f3a427c528f2c9f257a1db617044e0570964d0c8410c206c79ed43074df',
    'mech24.py':'54e02ee1434dab1c0cc9c557d2a034aeb23a988a21fdae67a706ed293240070c'
}
TOLERANCE_PP=1.5


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(cond,why):
    if not cond:raise ValueError(why)


def verify_sources(root):
    for name,h in PIN.items():
        check(sha(root/name)==h,'source mismatch '+name)
    files=json.loads((root/'source24.json').read_bytes())['files']
    for name,entry in files.items():
        check(sha(root/name)==entry['sha256'],'input mismatch '+name)
    return len(files)+len(PIN)


def save(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_bytes((json.dumps(data,indent=2,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode())


def prepare(root,out,strict,device):
    n=verify_sources(root)
    import run24
    code=run24.inputs()
    actual=run24.environment(strict,device)
    if not strict and actual['device']=='cuda':
        props=run24.torch.cuda.get_device_properties(0)
        major=getattr(props,'major',0)
        actual['bf16']=actual['bf16'] and major>=8
        actual['compute_capability_major']=major
    save(out/'environment_actual.json',actual)
    save(out/'input_audit.json',dict(verified=n,code=code,launcher_sha256=sha(HERE/'reproduce_portable.py'),
                                     portable_differences=actual['differences']))
    return actual,code


def measurements(folder):
    s=json.loads((folder/'summary.json').read_bytes())
    for name,h in s['files'].items():check(sha(folder/name)==h,'trajectory integrity '+folder.name)
    series=[json.loads(x)['clients'] for x in (folder/'clients.jsonl').read_bytes().splitlines()]
    with (folder/'rounds.csv').open(encoding='utf8',newline='') as f:rows=list(csv.DictReader(f))
    check(len(rows)==len(series)==40 and all(len(g)==30 for g in series),'coverage')
    def pct(rounds,who,phase):
        return 100*statistics.mean(statistics.mean(p[phase]['correct']/p[phase]['samples'] for p in people.values()
                    if who=='all' or (who=='shift')==p['in_shift_group']) for people in rounds)
    metrics={time+'_'+who+'_'+phase:pct(window,who,phase)
             for time,window in [('r40',series[-1:]),('r21_40',series[20:])]
             for who in ('all','shift','control') for phase in ('pre','post')}
    c=json.loads((folder/'config.json').read_bytes())
    check(folder.name==f"{c['dataset']}-r{c['rep']}-{c['arm']}-{c['variant']}",'different trajectory key')
    k=c['cluster_count']
    check(k=={'k2':2,'k4':4}.get(c['variant'],3),'cluster count')
    check(all(c['code24'][f]==h for f,h in PIN.items()),'algorithm digest')
    lock=(HERE if c['rep']>=3 else HERE/'frozen')/'locks'/c['dataset']/f"rep{c['rep']}.json"
    check(c['lock_sha256']==sha(lock),'assignment receipt')
    h=4 if c['dataset']=='cifar' else 2
    alarms=[(t,i) for t,g in enumerate(series,1) for i,p in g.items() if p['triggered']]
    joint=sum((t-1)%5==0 for t,i in alarms)
    emd=sum(int(x['actual_emd']) for x in rows)
    theoretical=0 if c['arm']=='prefix' else h*(30*8+k*len(alarms)-joint)
    check(emd==s['actual_emd']==theoretical,'EMD formula '+folder.name)
    return dict(metrics_pct=metrics,emd=emd,expected_emd=theoretical,alarms=len(alarms),
                scheduled_alarms=joint,clients_sha256=s['files']['clients.jsonl'],
                initial_sha256=c['initial_model_sha256'],lock_sha256=c['lock_sha256'])


def compare(observed,reference,strict):
    check(observed['lock_sha256']==reference['lock_sha256'],'different assignment')
    diffs={k:v-reference['metrics_pct'][k] for k,v in observed['metrics_pct'].items()}
    tol=0. if strict else TOLERANCE_PP
    same=observed['clients_sha256']==reference['clients_sha256']
    emd=observed['emd']-reference['emd']
    over=sorted(k for k,v in diffs.items() if abs(v)>tol)
    same_init=observed['initial_sha256']==reference['initial_sha256']
    return dict(actual=observed,reference=reference,delta_pp=diffs,exceeds_tolerance=over,
                clients_byte_equal=same,initial_model_byte_equal=same_init,emd_difference=emd,
                emd_formula_exact=True,emd_affected_by_alarms=emd!=0,
                within_tolerance=not over and (not strict or (same and same_init and emd==0)))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    flags=ap.add_mutually_exclusive_group()
    flags.add_argument('--strict-hw',action='store_true',help='Default, audited hardware and byte identity')
    flags.add_argument('--portable',action='store_true',help='Report accuracy differences with a 1.5 pp tolerance')
    ap.add_argument('--output',type=Path,required=True,help='New directory outside this archive')
    ap.add_argument('--device',choices=('cpu','cuda','auto'),default='auto')
    ap.add_argument('--har',type=Path)
    ap.add_argument('--cifar',type=Path)
    ap.add_argument('--run',action='append',help='Trajectory key, repeatable. Default is the entire 56-run matrix.')
    ap.add_argument('--check-only',action='store_true',help='Check sources and machine without training')
    a=ap.parse_args()
    out=a.output.resolve()
    check(not (out==HERE or HERE in out.parents),'write outside the archived inputs')
    check(not out.exists() or (out.is_dir() and not any(out.iterdir())),'use a fresh output directory')
    strict=not a.portable
    actual,code=prepare(HERE,out,strict,a.device)
    import run24
    print(json.dumps(actual),flush=True)
    if a.check_only:return
    known={run24.key(j):j for j in run24.matrix()}
    names=list(known) if not a.run else list(dict.fromkeys(a.run))
    check(all(k in known for k in names),'invalid key')
    for name in names:
        ds=known[name][0]
        check(getattr(a,ds) is not None,'missing --'+ds)
    report=dict(mode=actual['mode'],tolerance_pp=0 if strict else TOLERANCE_PP,results={},
                timing_compared=False,emd_policy='Exact formula for each trajectory. Log count differences caused by alarm timing.')
    for name in names:
        ref=HERE/'results'/name
        integrity=HERE/'integrity.json'
        if integrity.exists():
            sums=json.loads(integrity.read_bytes())['payload_sha256']
            for f in ('clients.jsonl','config.json','rounds.csv','summary.json'):
                check(sums['results/'+name+'/'+f]==sha(ref/f),'archived result '+name)
        validated=measurements(ref)
        job=known[name]
        run24.execute([job],vars(a),out/'results',actual,code)
        item=compare(measurements(out/'results'/name),validated,strict)
        report['results'][name]=item
        report['within_tolerance']=all(x['within_tolerance'] for x in report['results'].values())
        save(out/'tolerance_report.json',report)
        print('CHECK',name,'within_tolerance',item['within_tolerance'],'emd_delta',item['emd_difference'],flush=True)
    if not report['within_tolerance']:raise SystemExit(2)


if __name__=='__main__':main()
