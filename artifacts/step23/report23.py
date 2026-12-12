"""Build all Step 23 tables and the integrity ledger offline with the standard library."""
import csv
import hashlib
import json
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory
import table_a, table_b, table_c, table_bench, table_d

HERE=Path(__file__).resolve().parent
FROZEN_SUM='0b711565b89c9e3af452a9188597190e075d3d003e368065126108ea79f91c2b'
MUST_HAVE='subflot_validation subflot_har_main dense_lam0_har routing_nonsrc control_confirm2 staggered_confirm2 snapshot_refresh_bench partial_full_warmup holdout_rep34'.split()


def check(value,msg):
    if not value:raise ValueError(msg)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def encode(obj):
    return (json.dumps(obj,sort_keys=True,indent=2,allow_nan=False,ensure_ascii=False)+'\n').encode()


def verify_inputs(root):
    old=root/'frozen'
    check(digest(old/'SHA256SUMS')==FROZEN_SUM,'Step 21-22 parent manifest')
    md={name:h for h,name in (row.split('  ',1) for row in (old/'SHA256SUMS').read_text().splitlines())}
    kept={}
    for p in sorted(old.rglob('*')):
        if p.is_file() and p!=old/'SHA256SUMS' and '__pycache__' not in p.parts:
            k=p.relative_to(old).as_posix()
            check(digest(p)==md[k],k)
            kept[k]=md[k]
    for name,h in read(root/'transport23.json').items():
        check(digest(root/name)==h,'worker transport receipt '+name)
    lock=read(root/'locks/holdout.json')
    for name,h in lock['files'].items():check(digest(root/'locks'/name)==h,name)
    return dict(parent_sha256=FROZEN_SUM,frozen_sha256=kept,holdout_sha256=lock['files'])


def coverage(root,out):
    # Count files once. Sections overlap, e.g. full HAR is a reference in A, B and C.
    receipts=read(root/'checks/transfers.json')
    check(len(receipts)==125,'transfer count')
    for key,entry in receipts.items():
        log=(root/'results'/entry['log']).read_text()
        check(('DONE '+key+' '+entry['zip_sha256']) in log.splitlines(),'job receipt '+key)
        for p,h in entry['files'].items():
            check(digest(root/'results'/p)==h,p)
    runs=[]
    expected=read(root/'frozen/locks/cifar/worker.json')
    env=dict(expected['environment'],gpu_uuid_sha256=expected['gpu_uuid_sha256'])
    pick=root/'results/selection/selection_step23.json'
    check(pick.read_bytes()==(root/'selection_step23.json').read_bytes(),'selection copy')
    for hist,folder in [(False,root/'results'),(True,root/'frozen/results')]:
        for p in sorted(folder.iterdir()):
            if not p.is_dir() or p.name=='selection' or p.name.startswith('bench-'):continue
            cfg=read(p/'config.json')
            s=read(p/'summary.json')
            check(cfg['environment']==env,p.name+' machine')
            for k,h in s['files'].items():check(digest(p/k)==h,p.name+' '+k)
            if not hist:
                validation=cfg['evaluation']=='validation'
                worker='validate23.py' if validation else 'run23.py'
                check(cfg['runner_sha256']==digest(root/worker),p.name+' worker')
                if not validation:
                    for k,file in [('intervention_sha256','mech23.py'),('holdout_runner_sha256','locks23.py'),
                                   ('selection_step23_sha256','selection_step23.json'),('reference_sha256','reference23.json')]:
                        check(cfg[k]==digest(root/file),p.name+' '+k)
                if cfg['dataset']=='cifar' and cfg['rep'] in (3,4):
                    check(cfg['loader_correction_sha256']==digest(root/'resume23.py'),'CIFAR continuation digest')
            with (p/'rounds.csv').open(encoding='utf8',newline='') as f:rows=list(csv.DictReader(f))
            logs=(p/'clients.jsonl').read_bytes().splitlines()
            check(len(rows)==len(logs)==40,p.name)
            times=[]
            rounds=0
            for i,(q,l) in enumerate(zip(rows,logs),1):
                group=json.loads(l)
                n=len(group['clients'])
                check(i==int(q['round'])==group['round'] and n==int(q['clients']),p.name+' participants')
                rounds+=n
                t=float(q['dispatch_s'])+float(q['receive_s'])
                check(abs(t-float(q['server_s']))<1e-10 and t>0,p.name+' server')
                times.append(t)
            check(s['actual_emd']==sum(int(q['actual_emd']) for q in rows),p.name+' EMD')
            check(abs(statistics.mean(times)-s['server_mean_s'])<1e-10,p.name+' mean')
            runs.append(dict(source='Step21-22' if hist else 'Step23',run=p.name,section=cfg.get('step','reference'),
                             data=cfg['dataset'],rep=cfg['rep'],evaluation=cfg['evaluation'],variant=cfg['variant'],
                             client_records=rounds,emd=s['actual_emd'],server_s=statistics.mean(times),
                             r1_s=times[0],excl_r1_s=statistics.mean(times[1:]),summary_sha256=digest(p/'summary.json')))
    new=[x for x in runs if x['source']=='Step23']
    selected=read(pick)['selected']
    n=115+6*int(selected['subflot'] not in (0.,1.))+3*int(selected['hybrid']!=0.)
    check(len(runs)-len(new)==49 and len(new)==n,('unexpected trajectory count',n,len(new)))
    check(sum(x['evaluation']=='validation' for x in new)==24,'grid size')
    checks=read(root/'checks/unit.json')
    check(checks['passed'] and checks['tests']>=33,'unit checks')
    table_bench.dump(out/'timing_all.csv',runs)
    return dict(verified_transfers=len(receipts),new_trajectories=len(new),archived_trajectories=len(runs)-len(new),
                new_client_records=sum(x['client_records'] for x in new),environment=env,
                archived_client_records=sum(x['client_records'] for x in runs if x['source']=='Step21-22'),
                concept='Counts include copied common prefixes once per trajectory.',
                units=checks)


def build(root,dest):
    out=dest/'tables'
    out.mkdir(parents=True,exist_ok=True)
    provenance=verify_inputs(root)
    meta=coverage(root,out)
    details={}
    parts=[]
    for label,module in [('23A',table_a),('23B',table_b),('23C',table_c),('snapshot',table_bench),('23D',table_d)]:
        md,info=module.analyze(root,out)
        check(info['passed'],label)
        details[label]=info
        parts.append(md.strip())
    for n in MUST_HAVE:check((out/(n+'.csv')).stat().st_size>100,n)
    heading=f"""# ClusFLOT · Step 23 外审补验

本次新增 {meta['new_trajectories']} 条 40 轮轨迹，含 24 条训练内验证。另按原始哈希复用 {meta['archived_trajectories']} 条历史记录。新日志含 {meta['new_client_records']:,} 条客户端记录。分叉前共享的前缀会在每个分支保留，不能作为独立重复。计时另有 6 个固定快照、132 次调用，其中 120 次纳入统计。

- 全部训练和计时使用同一张 RTX 5060 Ti，PyTorch 2.9.1+cu128、POT 0.9.7.post1、服务端单线程，cuDNN 启用确定性模式。初始化、分配锁和训练内选参分别核验。HAR 的外层划分来自 Step 16。
- rep0–2 为原配对重复，rep3–4 为种子 45、46 的独立检验。所有方法和门限在读取新重复结果前冻结。结果按客户端宏平均计算，Pre 为当轮本地训练前，Post 为训练后。小样本差异按重复呈现。
- [全部轨迹的服务端计时](tables/timing_all.csv) 同列 40 轮均时、R1 和去掉 R1 后的 39 轮均时，单位为秒。历史轨迹按原运行时保留。固定快照仅对接收端计时。
- [审计记录](integrity.json) · [验证选择](selection_step23.json) · [复算说明](README.md)

"""
    findings=(root/'findings.md').read_text(encoding='utf8').strip() if (root/'findings.md').exists() else ''
    report=heading+((findings+'\n\n') if findings else '')+'\n\n'.join(parts)+'\n'
    (dest/'report.md').write_bytes(report.encode())
    manifest={p.relative_to(dest).as_posix():digest(p) for p in sorted(out.iterdir())}
    audit=dict(passed=True,summary=meta,inputs=provenance,sections=details,tables=manifest,
               report_sha256=digest(dest/'report.md'),
               checkpoint_scope='No historical R21 terminal digest was stored. Replayed the hash-verified R20 prefix with the same inputs, verified full logs through R21, matched two reconstructed terminal states, then compared the next directional R22 log with the archive.',
               package_checks='checks/recompute.json and checks/unit.json. Run verify_bundle.py for a fresh replay.')
    (dest/'integrity.json').write_bytes(encode(audit))
    return meta


if __name__=='__main__':
    print(build(HERE,HERE))
