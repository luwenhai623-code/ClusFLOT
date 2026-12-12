"""Step 24. Recompute all tables from per-client logs using only the standard library."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import findings24
import table24a
import table24b
import table24c
import reproduce_portable as rp

ROOT=Path(__file__).resolve().parent
MUST=('confirm2_frozen_single confirm2_frozen_single_summary confirm2_frozen_single_paired '
      'confirm2_frozen_twowave confirm2_frozen_twowave_summary confirm2_frozen_twowave_paired '
      'confirm2_frozen_twowave_clients r21_swap_per_replicate r21_swap_paired r21_swap_summary '
      'r21_swap_r21_hashes k_misspec k_misspec_summary k_misspec_paired').split()


def check(ok,msg):
    if not ok:raise ValueError(msg)


def read(path):
    return json.loads(path.read_bytes())


def enc(obj):
    return (json.dumps(obj,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def payload(root):
    return {p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob('*'))
            if p.is_file() and p.name not in ('.DS_Store',) and '__pycache__' not in p.parts
            and p.suffix!='.pyc' and p!=root/'SHA256SUMS'}


def ledger(root,out):
    provenance=rp.verify_sources(root)
    ancestry=read(root/'checks/ancestors.json')
    check(ancestry['step23']['manifest_sha256']==read(root/'source24.json')['parent'],'history')
    env=read(root/'environment_actual.json')
    worker=read(root/'frozen/locks/cifar/worker.json')
    check(env==read(root/'results/machine/environment_actual.json'),'hardware receipt')
    check(env['mode']=='strict-hw' and env['environment']==dict(**worker['environment'],gpu_uuid_sha256=worker['gpu_uuid_sha256'])
          and env['cudnn_deterministic'] and env['device_count']==1 and env['bf16'] and not env['differences'],'machine')
    transfers=read(root/'checks/transfers.json')
    check(len(transfers)==57,'received packages')
    dirs={p.name for p in (root/'results').iterdir() if p.is_dir()}
    check(dirs==set(transfers),'trajectory name set')
    for name,part in transfers.items():
        p=root/'results'/name
        check('DONE '+name+' '+part['zip_sha256'] in (root/'results'/part['log']).read_text().splitlines(),'receipt '+name)
        for k,h in part['files'].items():check(sha(root/'results'/k)==h,k)
    expected={k:sha(root/k) for k in ('run24.py','mech24.py','mech23.py','locks23.py','source24.json')}
    rows=[]
    for source in ('results','reference'):
        for p in sorted((root/source).glob('*/config.json')):
            folder=p.parent
            cfg=read(p)
            stats=read(folder/'summary.json')
            name=folder.name
            check(cfg['environment']==env['environment'] and cfg['device']=='cuda',name+' hardware')
            check(cfg['evaluation']=='test' and cfg['rounds']==40 and cfg['q']==1.,name+' protocol')
            if source=='results':
                check(cfg['code24']==expected and cfg['mode']=='strict-hw',name+' executable')
                check(cfg['environment_actual_sha256']==sha(root/'environment_actual.json'),name+' environment')
            for f,h in stats['files'].items():check(sha(folder/f)==h,name+' '+f)
            with (folder/'rounds.csv').open(encoding='utf8',newline='') as f:rounds=list(csv.DictReader(f))
            data=(folder/'clients.jsonl').read_bytes().splitlines()
            check(len(rounds)==len(data)==40,name+' length')
            h=2 if cfg['dataset']=='har' else 4
            k=cfg.get('cluster_count',3)
            n=30 if cfg['arm']=='clusflot' else 0
            a=b=actual=0
            times=[]
            for t,(line,raw) in enumerate(zip(rounds,data),1):
                entry=json.loads(raw)
                clients=entry['clients']
                check(len(clients)==30 and entry['round']==int(line['round'])==t,name+' coverage')
                alert=sum(int(q['triggered']) for q in clients.values() if q['ot_active'])
                check(all(bool(q['scheduled'])==((t-1)%5==0) for q in clients.values()),name+' period')
                a+=alert
                refresh=(t-1)%5==0
                b+=int(refresh)*alert
                observed=int(line['actual_emd'])
                check(observed==sum(q['emd_solves'] for q in clients.values())==
                      h*(int(refresh)*n+(k-int(refresh))*alert),name+f' EMD round {t}')
                actual+=observed
                dt=float(line['dispatch_s'])+float(line['receive_s'])
                check(dt>0 and abs(dt-float(line['server_s']))<1e-10,name+' timing')
                times.append(dt)
            target=h*(n*8+k*a-b)
            check(actual==target==stats['actual_emd'],name+' EMD total')
            rows.append(dict(group='historical' if source=='reference' else cfg['step'],name=name,rep=cfg['rep'],
                             H=h,N_OT=n,P=5,T=40,K=k,A=a,B=b,actual_emd=actual,predicted_emd=target,diff=actual-target,
                             r2_40_mean_s=mean(times[1:]),r2_40_peak_s=max(times[1:]),summary_sha256=sha(folder/'summary.json')))
    check([sum(x['group']==g for x in rows) for g in ['24A','24B','24C','historical']]==[20,12,24,36],'job matrix')
    with (out/'emd_audit.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    return dict(ancestors=ancestry,frozen_files_including_controls=provenance,verified_transfers=len(transfers),hardware=env,
                emd_formula='H * (N_OT * ceil(T/P) + K*A - B)',all_diffs_zero=True,
                checked_rounds=len(rows)*40,new_clients_logged=56*30*40,
                archived_clients_logged=36*30*40,emd_by_trajectory=rows)


def portability(root):
    folder=root/'portability'
    env=read(folder/'environment_actual.json')
    inp=read(folder/'input_audit.json')
    check(inp['launcher_sha256']==sha(root/'reproduce_portable.py') and inp['portable_differences']==env['differences'],'portable CLI')
    check(all(sha(root/name)==h for name,h in inp['code'].items()),'portable inputs')
    which='har-r0-clusflot-single_tau'
    stable=rp.measurements(root/'results'/which)
    repeated=rp.measurements(folder/which)
    result=rp.compare(repeated,stable,False)
    receipt=read(folder/'tolerance_report.json')
    check(env['mode']=='portable' and env['device']=='cpu' and receipt['results'][which]==result,'portable replay')
    check(receipt['tolerance_pp']==rp.TOLERANCE_PP,'tolerance')
    diffs=result['delta_pp']
    rows=[]
    for name in sorted(diffs):
        rows.append('| '+name+f" | {stable['metrics_pct'][name]:.3f} | {repeated['metrics_pct'][name]:.3f} | {diffs[name]:+.3f} |")
    status='全部在 ±1.5 个百分点内' if not result['exceeds_tolerance'] else '超出 ±1.5 个百分点的指标为 '+', '.join(result['exceeds_tolerance'])
    text=f"""## 24D · 跨设备复现与匿名检查

严格模式默认执行冻结机器、软件、分配锁、源码及原始客户端日志的逐字节核验。计时会随负载变化，单独记录。可移植模式保留数据与源码校验，记录实际环境及差异。模型初始化、低精度路径、库版本、线程实现均可能影响数值。跨设备准确率按预设 ±1.5 个百分点标注，EMD 随报警变化，但每条轨迹仍须精确满足式 (15)。

另将同一条 HAR rep0 单波 Frozen-τ 轨迹在 {env['os']} {env['architecture']} CPU、PyTorch {env['environment']['torch']} 上复跑 40 轮。此工程复核独立于 56 条严格模式实验，不参与任何选参和配对统计。12 项指标{status}。GPU 与 CPU 的 EMD 分别为 {stable['emd']} 和 {repeated['emd']} 次。

|指标|严格模式 %|CPU %|差值 pp|
|---|---:|---:|---:|
"""+'\n'.join(rows)+"""

[容差明细](portability/tolerance_report.json) · [严格环境](environment_actual.json) · [CPU 环境](portability/environment_actual.json) · [命令与范围](README.md)

匿名扫描覆盖文本、注释、文档字符串和文件路径，另以包外身份词表复查。设备标识仅保留核验所需的单向摘要。自动检查的范围限于规则和提供的词项。公开发布的内容仍有被检索关联的可能。"""
    return text,dict(passed=True,hardware=env,within_tolerance=result['within_tolerance'],trajectory=which,
                     check_only_excluded_from_inference=True,metrics=result)


def build(root,dest):
    out=dest/'tables'
    out.mkdir(parents=True,exist_ok=True)
    audit=ledger(root,out)
    sections={}
    parts=[]
    for label,fn in [('24A',table24a.analyze),('24B',table24b.analyze),('24C',table24c.analyze)]:
        text,data=fn(root,out)
        check(data['passed'],label)
        parts.append(text.strip())
        sections[label]=data
    text,data=portability(root)
    sections['24D']=data
    parts.append(text)
    for name in MUST:check((out/(name+'.csv')).stat().st_size>100,name)
    checks=read(root/'checks/unit.json')
    check(checks['passed'] and len(checks['names'])>=6,'tests')
    header="""# ClusFLOT · Step 24 机制补验与可复现性

本报告汇总 56 条新轨迹（24A 20 条、24B 12 条、24C 24 条）与 36 条通过哈希复核的历史对照。同一对照在不同章节复用，统计单位始终是配对重复。主组为 rep0–2，独立组为 rep3–4，不合并推断。R21 单轮替换的前 20 轮用于重建原检查点，只有 R21–40 属于干预分支。每条日志保留 40 轮。

全部正式训练使用同一台 RTX 5060 Ti、PyTorch 2.9.1+cu128、POT 0.9.7.post1、单线程服务端及确定性 cuDNN。HAR λ=0，CIFAR-10 λ=0.01。触发、路由与训练不访问评估标签。域匹配只在事后复算。所有参数按预先指定值运行。Pre 和 Post 分别为本轮本地训练前后的客户端宏平均，pp 表示百分点。小样本胜场为描述性结果。

[运行说明](README.md) · [完整性台账](integrity.json) · [逐轨迹 EMD 核验](tables/emd_audit.csv) · [原始日志](results/) · [冻结对照](reference/)

"""
    findings=findings24.findings(out).strip()
    (dest/'findings.md').write_bytes((findings+'\n').encode())
    result=header+((findings+'\n\n') if findings else '')+'\n\n'.join(parts)+'\n'
    (dest/'report.md').write_bytes(result.encode())
    return dict(passed=True,new_trajectories=56,reference_trajectories=36,unit_tests=checks,
                frozen_sha256=sha(root/'frozen/mechanism.py'),clean_sha256=sha(root/'frozen/har_split_clean.json'),
                checkpoint_scope='Rebuilt 12 unarchived R20 tensor states with historical code, then required matching state and log hashes before cloning. Only R21 changed policy.',
                audit=audit,modules=sections,recomputed={'tables/'+k:h for k,h in payload(out).items()}|{name:sha(dest/name) for name in ('report.md','findings.md')})
