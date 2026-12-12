"""Audit actual alert and reset trajectories at shared R21 hit counts."""
from pathlib import Path
from collections import defaultdict
import hashlib, json, csv, statistics
import thresholds21

def analyze(root,out):
    def data(p):return json.loads(p.read_bytes())
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    def check(ok,s):
        if not ok:raise ValueError(s)
    def write(fn,rows):
        with (out/fn).open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader();w.writerows(rows)
    file=root/'operating'/'points.json'
    plan=data(file)
    summary=[];individual=[]
    lines=['### 相同命中数下的端到端复跑','',
           '此外，三种分数均从 R1 开始使用各自的固定 κ 重训 40 轮。只读取训练端的方向、残差、告警、资格与预设的 R21 漂移名单。'
           '在三条默认运行的漂移前告警序列上（没有正的共同命中数时再加仅训练信号的校准轨迹），分别求能保留该序列、且在 R21 命中给定人数的非负 κ 区间。'
           '取三种分数在已观察路径上都能实现的最高非零命中人数。优先保留本分数自身的路径，否则按复合、方向、残差、校准轨迹顺序取首条可行路径，并用可行区间中点。'
           '先冻结参数，再实跑核对命中人数。后续重置与检测窗口按各自实际告警更新。'
           '这项比较使用同一批人工漂移事件校准和核验检出率，只反映相同检出下的误报，不是对新名单的泛化估计。未用评估损失或准确率选门限。','',
           '| 数据 | 分数 | κ | R21 检出 | 前期误报 | 后期对照误报 | 合计 | ρ=0 | ρ>0 | 40 轮人均报警 |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    receipt={}
    for ds,points in plan.items():
        check(points==thresholds21.choose(root,ds,points['sources']),ds+' calibration')
        for score,choice in points['choice'].items():
            name=f'{ds}-r0-clusflot-eq{score}'
            folder=root/name
            c=data(folder/'config.json')
            check(c['threshold_code_sha256']==sha(Path(thresholds21.__file__)) and c['points_sha256']==sha(file)
                  and c['path_confirmed'] and c['first_confirmed'] and c['kappa']==choice['kappa'],name+' lock')
            before=[];hits=[];obs=defaultdict(list);buf=defaultdict(list);last={}
            for t,line in enumerate((folder/'clients.jsonl').read_bytes().splitlines(),1):
                for i,p in json.loads(line)['clients'].items():
                    cost=p['cost']
                    hist=buf[i]
                    age=t-last[i]-1 if i in last else 3
                    if len(hist)==5:
                        mu=statistics.mean(hist)
                        threshold=mu+c['kappa']*max(statistics.pstdev(hist),.08*mu,1.e-6)
                        check(abs(threshold-p['threshold'])<1e-10,name+' threshold')
                    flag=len(hist)==5 and age>=3 and cost>p['threshold']
                    check(p['triggered']==flag and p['eligible']==(len(hist)==5 and age>=3)
                          and p['migration_age']==age and p['reset_applied']==(age==0),name+' online')
                    if flag:
                        last[i]=t
                        if t<21:before.append([t,int(i)])
                        if t==21 and p['shifted']:hits.append(int(i))
                    buf[i]=[] if flag else (hist+[cost])[-5:]
                    obs[i].append((t,p['shifted'],p['eligible'],flag,p['rho']))
            check(sorted(before)==sorted(choice['early']) and sorted(hits)==choice['first'] and len(hits)==max(points['joint']),name+' actual alerts')
            receipt[name]=dict(hits=hits,kappa=c['kappa'],pre_path=choice['source'],verified=True)
            meta=dict(dataset=ds,score=score,kappa=c['kappa'],r21_all_hits=len(hits))
            def stat(ids):
                events=[e for i in ids for e in obs[i]]
                eligible=[e for e in events if e[2] and not e[1]]
                pre=[e for e in eligible if e[0]<=20]
                after=[e for e in eligible if e[0]>20]
                alerts=sum(e[3] for e in events)
                return dict(n=len(ids),r21_hits=sum(int(i) in hits for i in ids),alarms=alerts,alarms_per_client=alerts/len(ids),
                            false=sum(e[3] for e in eligible),eligible=len(eligible),pre_false=sum(e[3] for e in pre),pre_eligible=len(pre),
                            after_control_false=sum(e[3] for e in after),after_control_eligible=len(after))
            for i in obs:
                individual.append(dict(**meta,client=int(i),rho=obs[i][0][-1],**stat([i])))
            def frac(row,key=''):
                n,d=row[key+'false'],row[key+'eligible']
                return f'{n}/{d} ({100*n/d:.2f}%)' if d else '—'
            a=stat(obs)
            b=stat([i for i in obs if obs[i][0][-1]==0.])
            z=stat([i for i in obs if obs[i][0][-1]>0.])
            for w,row in zip(('all','rho=0','rho>0'),(a,b,z)):
                summary.append(dict(**meta,width=w,**row))
            lines.append('| '+' | '.join([ds.upper(),score,format(c['kappa'],'.6g'),f'{len(hits)}/9',frac(a,'pre_'),
                   frac(a,'after_control_'),frac(a),frac(b),frac(z),format(a['alarms_per_client'],'.2f')])+' |')
    write('detector_matched_online.csv',summary)
    write('detector_matched_people.csv',individual)
    return '\n'.join(lines),receipt
