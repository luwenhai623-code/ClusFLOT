"""Step 18b. Recompute five HAR arms and three matched contrasts from participant counts."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from matrix18 import ROOT, LOCK_SHA, HAR_SHA, NEW, digest, policy
from verify18 import check, read, csv_out, replay, ENV, IDS

# Hash pins for the published Step 18 archive, independent of the local file copies.
PINS={
    'locks.json':'3aa61130e4f57b753c3dc8c859de1b514a0f6f63d0cafa3ddb83a8763e119cea',
    'har_split_clean.json':'634a02ad6637be1aa72c0980a21512c2099b9b92a85da31c5576791096656e46',
    'worker18_original.json':'6d1cb9380c68bea05b90c67f486352e70bac0ab6c3ccb40c8f60485858ccfaf2',
    'reuse_original.json':'a3aac93cc7ca419891cbebac337d06c0a7127c991ddde835955deb63a8e7ed86',
    'independent_audit.json':'ffe533cfde3fec95587e2774d90e4dc84b4c4ec1848c8f6a8c3a1dd37f8a9f8c',
}
NO_SAR={
    'rounds.csv':'f7ca5259e029e11d34a024bae0f1f3c8e33cb27b57025f5ceaba94bfb4aed0e1',
    'summary.json':'e6e39b096963fb801d834ddef822b49453561fbbcf97c792d1f2214820098ffd',
    'config.json':'d7247357b5a27ecf194ca7bd55a30dc0a9186feb2fc59751d6c049d698be4ca6',
    'clients.jsonl':'b5cc150c6cf4d2b9d687098333a505cccd46b39f79f2d294bad412efc970cf95',
}
ARMS={
    'har-prefix':('Prefix λ=1','prefix',1.),
    'har-prefix-zero':('Prefix λ=0','prefix',0.),
    'har-full':('Unified λ=1','injective',1.),
    'har-mild':('Unified λ=0.01','injective',.01),
    'har-no-sar':('Unified λ=0','injective',0.),
}
PAIRS=[('har-no-sar','har-prefix-zero'),('har-mild','har-full'),('har-mild','har-no-sar')]
SCORES=('r21_25_shift','r21_40_shift','r40_shift','r40_control','r40_all','narrow_r40','narrow_r22_40')
HEAD=['漂移 21–25','漂移 21–40','漂移 40','对照 40','全体 40','窄端 40','窄端 22–40','窄端波动 pp']


def frozen():
    for name,h in PINS.items():
        check(digest(ROOT/name)==h,'Step 18 file drift '+name)
    lock=read(ROOT/'locks.json')['har']
    original=read(ROOT/'worker18_original.json')
    audit=read(ROOT/'audit.json')
    check(HAR_SHA==lock['manifest_sha256']==PINS['har_split_clean.json'] and
          LOCK_SHA==PINS['locks.json'],'control hashes')
    check(original['env']==ENV and original['audit']==audit and audit['passed'] and
          audit['subjects_all_six_both']==30,'Step 18 worker')
    check(audit['totals']==dict(train=7954,test=1985,discarded=360,pairs=532259,
        test_front_train_back=0,test_back_train_front=0,full_matches=0,affected_tests=0),
        'split audit')
    independent=read(ROOT/'independent_audit.json')['clean']
    check(all(audit['totals'][k]==v for k,v in independent.items()),'byte audit')
    sizes={i:(a['train'],a['test']) for i,a in audit['clients'].items()}
    check(set(sizes)==set(IDS) and Counter(lock['pruning_rates'].values())=={0.:8,.25:8,.5:7,.75:7},
          'HAR participants or widths')
    check(set(NEW)=={'har-mild','har-prefix-zero'},'Step 18b arms')
    for k,(_,mapping,lam) in ARMS.items():
        check(policy('har',k[4:])==dict(mapping=mapping,alpha=.5,sar_lambda=lam,migration=True,
                                         reset=True,gated=True,detector=True),k+' treatment')
    training_files=[ROOT/p for p in ('ablate18.py','matrix18.py','run18.py','locks.json')]
    training_files+=list((ROOT/'runtime').rglob('*.py'))
    expect={p.relative_to(ROOT).as_posix():digest(p) for p in training_files}
    prev=original['files']
    check(expect=={**prev,'matrix18.py':expect['matrix18.py']},'training code drift')
    source=read(ROOT/'reuse_original.json')
    pins={k:source[k]['files'] for k in ('har-full','har-prefix')}
    pins['har-no-sar']=NO_SAR
    return lock,sizes,pins,dict(env=ENV,audit=audit,files=expect)


def audit_matrix(results,check_only=False):
    lock,sizes,pins,expected=frozen()
    worker=results/'worker18.json'
    summary,curves,people,alarms,first={},[],[],[],{}
    checks={}
    if worker.is_file():
        check(read(worker)==expected,'new GPU, environment, data or runtime mismatch')
    for key in ARMS:
        folder=results/key if key in NEW else ROOT/'results'/key
        if check_only and key in NEW and not (folder/'summary.json').is_file():
            continue
        digests={f:digest(folder/f) for f in NO_SAR}
        if key in pins:
            check(digests==pins[key],key+' Step 18 logs changed')
        else:
            check(worker.is_file(),key+' worker18.json is required')
        cfg=read(folder/'config.json')
        check(all(cfg[k]==v for k,v in ENV.items()) and cfg['sar_lambda']==ARMS[key][2],key+' parameters')
        if 'policy' in cfg:
            check(cfg['initialization']=='prefix' and cfg['frozen_labels_source']=='har-full'
                  and cfg['r1_clusters']==lock['r1_clusters'] and cfg['r1_pre_correct']==lock['r1_pre_correct']
                  and cfg['optimizer_options']=={} and not cfg['vision_fast_path'],key+' R1 lock')
        m,series,narrow,events,_=replay(key,folder,lock,sizes)
        m['source']='new' if key in NEW else 'reused'
        summary[key]=m
        curves.extend(series)
        people.extend(narrow)
        alarms.extend(events)
        with (folder/'clients.jsonl').open('rb') as log:
            first[key]=json.loads(log.readline())['clients']
        checks[key]=dict(files=digests,source=m['source'],settings=policy('har',key[4:]),
                         participant_rounds=30*len(series),alarms=len(events),moves=m['total_moves'],
                         r1_pre_counts_and_clusters_equal=30)
    full_width=[i for i in IDS if lock['pruning_rates'][i]==0.]
    for key,participants in first.items():
        ref='har-no-sar' if ARMS[key][2]==0 else 'har-full'
        comparable=full_width if key=='har-mild' else IDS
        for i,person in participants.items():
            check(person['pre']==first['har-full'][i]['pre'],key+' R1 Pre '+i)
            if i in comparable:
                for field in ('r1_upload_sha256','post'):
                    check(person[field]==first[ref][i][field],key+' R1 '+field+' '+i)
        checks[key]['r1_same_treatment_upload_hashes_equal']=len(comparable)
        checks[key]['r1_upload_comparator']=ref
    check(len(curves)==40*len(summary) and len(people)==7*len(summary),'row count')
    if not check_only:
        check(len(summary)==5 and len(alarms)>0,'incomplete matrix')
    integrity=dict(lock_sha256=LOCK_SHA,har_sha256=HAR_SHA,initial_model_sha256=lock['initial_model_sha256'],
        shifted_subjects=lock['shifted_subjects'],environment=ENV,training_code_diff_from_step18=['matrix18.py'],
        cells=len(summary),rounds=len(curves),client_rounds=30*len(curves),
        worker_sha256=digest(worker) if worker.is_file() else None,checks=checks,
        reused=len(pins),new=len(summary)-len(pins))
    return summary,curves,people,alarms,integrity


def contrasts(stats):
    rows=[]
    for x,y in PAIRS:
        a,b=stats[x],stats[y]
        rows.append(dict(lhs=x,rhs=y,**{k+'_pp':100*(a[k]-b[k]) for k in SCORES},
            narrow_mad_diff_pp=a['narrow_mad_pp']-b['narrow_mad_pp'],
            **{k+'_rate_pp':100*(a[k+'_rate']-b[k+'_rate']) for k in ('before','control')},
            **{k+'_diff':a[k]-b[k] for k in ('before_alarms','before_eligible','control_alarms','control_eligible','total_moves')},
            emd_diff=a['total_emd']-b['total_emd']))
    return rows


def table(header,rows):
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in
                     [header,[':---']+['---:']*(len(header)-1),*rows])


def render(stats,diffs):
    rows=[[ARMS[k][0],*[f'{100*m[f]:.2f}' for f in SCORES],f"{m['narrow_mad_pp']:.2f}",
           *[f"{m[g+'_alarms']}/{m[g+'_eligible']}" for g in ('before','control')],m['total_emd']]
          for k,m in stats.items()]
    paired=[[ARMS[d['lhs']][0]+' − '+ARMS[d['rhs']][0],*[f"{d[f+'_pp']:+.2f}" for f in SCORES],
             f"{d['narrow_mad_diff_pp']:+.2f}",f"{d['before_rate_pp']:+.2f}",
             f"{d['control_rate_pp']:+.2f}",f"{d['emd_diff']:+d}"] for d in diffs]
    return f"""# Step 18b · UCI-HAR 突变漂移下的 SAR 强度

固定 seed 42。本次新增 Prefix λ=0 和 Unified λ=0.01，复用 Step 18 三组同口径日志。共复核 200 轮、6,000 条客户端记录。

- λ=0 时，Unified 相对 Prefix 的 R40 全体差为 {diffs[0]['r40_all_pp']:+.2f} pp，漂移组差为 {diffs[0]['r40_shift_pp']:+.2f} pp。
- Unified 使用 λ=0.01，R40 漂移组相对 λ=1 和 λ=0 的差分别为 {diffs[1]['r40_shift_pp']:+.2f} pp 和 {diffs[2]['r40_shift_pp']:+.2f} pp。窄端相邻轮波动的变化分别为 {diffs[1]['narrow_mad_diff_pp']:+.2f} pp 和 {diffs[2]['narrow_mad_diff_pp']:+.2f} pp。

## 1　审计汇总

全部准确率为本地训练后 Post（%），先逐人计算正确率，再按人等权，区间首尾均计入。漂移组 9 人，对照组 21 人。窄端包括所有 7 名 ρ=0.75 的客户端。

{table(['方案',*HEAD,'前期报警/机会','对照报警/机会','EMD'],rows)}

## 2　配对差值

逐项使用未舍入值计算左减右。准确率、波动及报警率的差值单位为百分点，EMD 差值单位为次。波动差为负表示前者更平稳。单种子结果限于此划分和训练过程，不能从连续轮次估算独立重复的方差。

{table(['配对',*HEAD,'前期报警率','对照报警率','EMD'],paired)}

## 3　控制与计量

- 复核 [冻结划分](har_split_clean.json) 的 SHA-256 为 `{HAR_SHA}`。训练 7,954 窗，测试 1,985 窗，丢弃 360 窗。逐字节审计记录中双向半窗重叠和重复整窗均为 0，全部 30 人在训练和测试中均有 6 类活动。
- HARCNN、Adam 0.002、本地 3 轮、batch 64、30 人全参与，R21 起 2、7、9、11、18、22、27、28、29 号发生标签偏移。沿用 RTX 5060 Ti 和 PyTorch 2.9.1+cu128。保持初始权重、每人宽度、首轮前缀下发、首轮簇编号和检测规则一致。
- R1 逐人核对 Pre 结果及簇号。对相同 λ 的 Prefix 与 Unified，R1 上传模型 SHA-256 均逐人一致。对 λ=0.01 与 λ=1，R1 只要求 8 名 ρ=0 客户端的上传模型相同，其余客户端从 R1 起已受不同正则强度影响。
- 两种映射均使用簇均值方向。Prefix 采用固定前缀与坐标平均，Unified 采用单射下行与稀疏回写。改变映射也会改变检测器使用的坐标。报警后下一轮 α 从 0.5 调至 0.9，然后恢复。所有组均保留迁移门控，SAR 系数为 λ × ρ × min(1, age/3)，λ=0 时惩罚为零。
- 前期统计 R1–20 全体，后期统计 R21–40 对照组。仅当最近 5 个历史分数已集齐且冷却年龄至少为 3，才计入机会。每次报警清空窗口，故机会数随轨迹变化。EMD 统计实际调用次数，按每层调度及报警记录交叉核对。
- 窄端均值取 R22–40。相邻轮波动为先对每人 R23–40 的 |Post(t) − Post(t−1)| 取均值，再对 7 人等权平均，乘以 100。共 126 对，排除 R21 突变。

## 4　复算与来源

[汇总 CSV](har.csv) · [配对差值](contrasts.csv) · [逐人窄端](narrow_clients.csv) · [逐轮](rounds.csv) · [报警](alarms.csv) · [审计记录](integrity.json) · [运行环境](results/worker18.json)

在本目录用 Python 3.11 或更新版本运行 `python report18b.py --out replay`，仅需标准库。原始日志在 results 下。har-prefix、har-full 复用 Step 18 收录的 Step 16 日志，har-no-sar 复用 Step 18 日志。脚本验证这三组的文件摘要。两组新增实验沿用 Step 18 的训练代码，仅实验矩阵 matrix18.py 不同。CSV 中准确率和报警率为 0–1，小数后缀 pp 表示百分点。

如需重新训练，在原 CUDA 环境使用 `python run18.py --har HAR.zip --cifar cifar-10-python.tar.gz --output new-results --only har-prefix-zero har-mild`，然后执行 `python report18b.py --results new-results --out replay`。保留原入口对两个数据归档的摘要检查，本次仅训练 HAR。
"""


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT/'results',help='New arms and their worker18.json')
    parser.add_argument('--out',type=Path,default=ROOT)
    parser.add_argument('--check-only',action='store_true',help='Validate all available complete arms. Do not write reports.')
    args=parser.parse_args()
    stats,rounds,narrow,alarms,checks=audit_matrix(args.results,args.check_only)
    print('Validated',len(stats),'arms,',len(rounds),'rounds,',checks['client_rounds'],'participant records')
    if args.check_only:
        return
    diffs=contrasts(stats)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('har',list(stats.values())),('summary',list(stats.values())),('contrasts',diffs),
                      ('rounds',rounds),('alarms',alarms),('narrow_clients',narrow)]:
        csv_out(args.out/(name+'.csv'),rows)
    for name,data in [('integrity',checks),('summary',dict(cells=stats,contrasts=diffs))]:
        (args.out/(name+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')
    (args.out/'report.md').write_text(render(stats,diffs),encoding='utf8',newline='\n')


if __name__=='__main__':
    main()
