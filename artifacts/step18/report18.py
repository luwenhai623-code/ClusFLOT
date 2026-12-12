"""Step 18 — matched ablations, verified from local prediction counts. Python 3.11+."""
from pathlib import Path
import argparse
import json
from explore18 import document
from matrix18 import ROOT, JOBS, ARMS, DATA, NEW, REUSE, policy, LOCK_SHA, HAR_SHA
from verify18 import check, read, verify_files, replay, csv_out, digest

LEGEND={'prefix':'A · Clustered-Prefix','dense':'A · DenseOT','full':'A/B/C · Unified (Full)',
        'no-sar':'B · w/o SAR','constant':'B · Constant SAR','none':'C · No Mig & No Reset',
        'mig':'C · Mig-Only','reset':'C · Reset-Only'}
ACCURACIES=('r21_25_shift','r21_40_shift','r40_shift','r40_control','r40_all','narrow_r40','narrow_r22_40')
CONTRASTS=[('full','prefix'),('full','dense'),('constant','no-sar'),('full','constant'),('full','no-sar'),
           ('mig','none'),('reset','none'),('full','mig'),('full','reset'),('full','none')]


def compare(stats):
    rows=[]
    for ds in DATA:
        for lhs,rhs in CONTRASTS:
            a,b=(stats[ds+'-'+key] for key in (lhs,rhs))
            rows.append(dict(dataset=ds,lhs=lhs,rhs=rhs,**{f+'_pp':100*(a[f]-b[f]) for f in ACCURACIES},
                             narrow_mad_diff_pp=a['narrow_mad_pp']-b['narrow_mad_pp'],
                             emd_diff=a['total_emd']-b['total_emd']))
    return rows


def replay_matrix(results,partial=False):
    locks,sizes,sources=verify_files(results,partial)
    stats={}
    curves=[]
    narrow=[]
    alarms=[]
    predictions={}
    checks={}
    for k in JOBS:
        folder=results/k
        if partial and not (folder/'summary.json').is_file():continue
        d,a=k.split('-',1)
        try:
            metrics,series,people,events,post=replay(k,folder,locks[d],sizes[d])
        except Exception as exc:
            raise RuntimeError(f'{k}: {exc}') from exc
        checks[k]=dict(settings=policy(d,a),first_flag=events[0]['round'] if events else None,
                       source=sources[k]['source'] if k in REUSE else 'Step 18',
                       r1_assignments_equal=30,r1_pre_correct_counts_equal=30,
                       r1_to_40_alarms=len(events),r1_to_40_moves=metrics['total_moves'])
        stats[k]=metrics
        curves.extend(series)
        narrow.extend(people)
        alarms.extend(events)
        predictions[k]=post
    for d in DATA:
        base=d+'-full'
        first=checks[base]['first_flag']
        for a in ARMS:
            k=d+'-'+a
            if k not in stats or a=='no-sar':continue
            # Local post accuracy in the alarm round is scored before server response.
            end=1 if a in ('prefix','dense') else first
            check(predictions[k][:end]==predictions[base][:end],k+' changed before its intervention')
            if a not in ('prefix','dense'):
                check(first==checks[k]['first_flag'],k+' first alarm')
            checks[k]['equal_preintervention_client_rounds']=30*end
    if not partial:
        check(len(stats)==16 and len(curves)==640 and len(narrow)==112,'matrix')
    integrity=dict(lock_sha256=LOCK_SHA,har_sha256=HAR_SHA,cells=len(stats),rounds=len(curves),
                   client_rounds=30*len(curves),reused=len(REUSE),new=len(set(stats)-REUSE),
                   checks=checks,worker_sha256=digest(results/'worker18.json') if (results/'worker18.json').exists() else None)
    return stats,curves,narrow,alarms,integrity


def table(headers,body):
    def line(a):return '| '+' | '.join(map(str,a))+' |'
    return '\n'.join([line(headers),line([':---']+['---:']*(len(headers)-1)),*map(line,body)])


def dataset_table(d,stats):
    rows=[]
    for a in ARMS:
        m=stats[d+'-'+a]
        rows.append([LEGEND[a],*[f'{100*m[f]:.2f}' for f in ACCURACIES],f"{m['narrow_mad_pp']:.2f}",
                     *[f"{m[x+'_alarms']}/{m[x+'_eligible']}" for x in ('before','control')],m['total_emd']])
    return table(['消融及方案','漂移 21–25','漂移 21–40','漂移 40','对照 40','全体 40',
                  '窄端 40','窄端 22–40','窄端波动 pp','前期报警/机会','对照报警/机会','EMD'],rows)


def render(stats,diffs):
    def signed(ds,a,b,f):
        x,y=stats[ds+'-'+a],stats[ds+'-'+b]
        return f"{(x[f]-y[f])*(1 if f=='narrow_mad_pp' else 100):+.2f}"
    findings=[]
    for d,label in [('har','UCI-HAR'),('cifar','CIFAR-10')]:
        def diff(a,b,field):
            return signed(d,a,b,field)
        findings.append(f"- **{label}** 中，Unified 相对 Prefix 的 R40 全体变化为 {diff('full','prefix','r40_all')} pp。"
                        f"门控 SAR 相对无 SAR 的窄端 R22–40 准确率变化为 {diff('full','no-sar','narrow_r22_40')} pp，"
                        f"波动变化为 {diff('full','no-sar','narrow_mad_pp')} pp。"
                        f"只迁移相对关闭两种响应的 R21–40 漂移组均值变化为 {diff('mig','none','r21_40_shift')} pp，"
                        f"在只迁移基础上启用重置后该均值变化为 {diff('full','mig','r21_40_shift')} pp。")
    panel=table(['差值（百分点）','HAR 漂移 21–40','HAR 窄端均值','HAR 窄端波动',
                 'CIFAR 漂移 21–40','CIFAR 窄端均值','CIFAR 窄端波动'],
                [[a+' − '+b,*[signed(ds,a,b,f) for ds in DATA
                  for f in ('r21_40_shift','narrow_r22_40','narrow_mad_pp')]] for a,b in CONTRASTS])
    return f"""# Step 18 · 双数据集突变漂移消融

每个数据集 8 次独立结果，A、B、C 共用一条 Full。两数据集合计 16 组，复用 6 组、新跑 10 组。共 640 轮、19,200 条客户端记录，seed 42。全程使用 RTX 5060 Ti 和 PyTorch 2.9.1+cu128。

所有准确率均为本地训练后 Post（%）。窄端为全部 7 名 ρ = 0.75 的客户端，含 4 名漂移者和 3 名对照者。窄端波动越低表示相邻两轮的准确率变化越小。前期统计 R1–20 的全部客户端，后期只统计 R21–40 未漂移的 21 人。

{chr(10).join(findings)}

[交互式逐轮对照](explore.html) · [HAR 数据](har.csv) · [CIFAR-10 数据](cifar.csv)\n\n## 1　UCI-HAR · 冻结时间块划分

{dataset_table('har',stats)}

## 2　CIFAR-10 · feature-drift

{dataset_table('cifar',stats)}

## 3　配对差值

差值均按原始记录相减后再舍入。准确率正值表示前者更高，波动负值表示前者更平稳。full 表示 Unified、渐升 SAR、迁移和重置全部启用。none 表示保留检测，关闭迁移和重置。

{panel}

- A 比较固定前缀、稠密 OT 和单射下行加稀疏回写。三者使用同一簇均值方向与报警规则，映射机制同时影响下行、聚合、距离和方向的可观测坐标，因此不能把全部差异归给单一上行算子。
- B 的 constant − no-sar 衡量恒定近端约束的增量，full − constant 衡量在相同 λ 和代理重置下软爬坡的增量。对窄端应同时看 R22–40 均值和波动。
- C 的 mig − none 和 full − reset 衡量不重置、重置时的迁移增量。reset − none 和 full − mig 衡量原地、允许迁移时的重置增量。这里的重置包含下一轮 α = 0.9 和 SAR 软化。门控单独的作用由 B 检验。
- 相同检测器是指同一历史窗口、评分公式和阈值规则。干预后模型轨迹会改变，各组报警名单和机会数可以不同。R21 Post 先于该轮迁移与重置，R22 开始反映此次响应。单种子比较只描述本次运行。

## 4　审计与计量口径

1. 按数据集从 Full 的 R1 日志固定 30 个簇编号。所有组共用首次前缀下发、剪枝率、训练预算、数据分配和 9 人漂移名单。每组已核对初始参数摘要和每人的 R1 Pre 正确数。关闭 SAR 从 R1 生效，本地上传可随之改变，R1 簇编号依然固定。聚类锁定文件仅取首轮和配置中的信息，不使用后续准确率进行路由。
2. HAR 使用 [冻结清单](har_split_clean.json)，SHA-256 为 {HAR_SHA}。训练 7,954 窗，测试 1,985 窗，丢弃 360 窗。双向精确半窗重叠和整窗重复均为零。沿用 HARCNN、Adam 0.002、batch 64、常规 α = 0.5、非零 λ = 1。三层方向取 conv1、conv2 和分类头。
3. CIFAR-10 使用固定旋转域分配、GroupNorm、SGD 0.01、动量 0.9、权重衰减 0.0005、batch 128、常规 α = 0.7、非零 λ = 0.01。方向取 conv1、conv4 和分类头。两数据集均为 30 人全参与、本地 3 个 epoch，R21 开始改变受影响人员的训练和测试分布。
4. 每人按正确数除以本地测试数，各人等权。区间包括首尾轮。窄端均值取 R22–40 共 19 轮。相邻轮波动定义为每人的 |Post(t) − Post(t−1)| 对 t = 23,…,40 取均值，再对 7 人等权平均，乘 100 得到百分点。共 126 对，不混入 R21 突变。CSV 另列全 40 轮口径和先做组均值再取相邻差的口径。
5. 检测分数是距离与 1 − 方向余弦的等权平均。使用前 5 轮均值与总体标准差，阈值为均值加 2 倍 max(标准差, 0.08 × 均值, 1e−6)。历史满 5 轮并且冷却年龄至少 3 才计入机会数。所有组报警后清空检测历史，当前映射按 P = 5 或报警刷新。不允许迁移时只刷新原簇，不计算其他候选簇。Prefix 无 EMD。对照中没有使用旧版关闭检测的 no-drift 日志。
6. 重置仅在触发后的第一轮将 α 提至 0.9。启用门控时，SAR 的 γ 在随后四轮取 0、1/3、2/3、1。Constant SAR 保留代理重置，γ 恒为 1。Mig-Only 与 No Mig & No Reset 保持常规 α 和 γ = 1。Reset-Only 保持 R1 簇归属，允许代理重置及 SAR 软化。

## 5　来源与复核

- HAR 的 prefix、dense、full 复用 Step 16 对应的 Clustered-Prefix、DenseOT-ClusterMean、Unified，未混用 Legacy。
- CIFAR-10 的 full 复用 Day 4 冻结版，prefix 和 no-sar 复用 Day 5。三组 R1 簇编号逐人相同。其余 10 组由本次运行生成。
- [汇总 CSV](summary.csv) · [逐组 JSON](summary.json) · [配对差值](contrasts.csv) · [每轮记录](rounds.csv) · [窄端逐人结果](narrow_clients.csv) · [报警明细](alarms.csv) · [审计](integrity.json) · [原始文件摘要](reuse.json) · [复现说明](README.md)
"""


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results',type=Path,default=ROOT/'results')
    ap.add_argument('--out',type=Path,default=ROOT)
    ap.add_argument('--partial',action='store_true')
    args=ap.parse_args()
    stats,curves,narrow,alarms,checks=replay_matrix(args.results,args.partial)
    print('PASS',len(stats),'cells',len(curves),'rounds',len(curves)*30,'client records')
    if args.partial:return
    args.out.mkdir(parents=True,exist_ok=True)
    diff=compare(stats)
    for name,rows in [('summary',list(stats.values())),('contrasts',diff),('rounds',curves),
                      ('narrow_clients',narrow),('alarms',alarms)]:
        csv_out(args.out/(name+'.csv'),rows)
    for d in DATA:
        csv_out(args.out/(d+'.csv'),[stats[d+'-'+a] for a in ARMS])
    for name,data in [('integrity',checks),('summary',dict(cells=stats,contrasts=diff))]:
        (args.out/(name+'.json')).write_bytes((json.dumps(data,indent=2,allow_nan=False)+'\n').encode())
    (args.out/'explore.html').write_bytes(document(stats,curves).encode())
    (args.out/'report.md').write_bytes(render(stats,diff).encode())


if __name__=='__main__':main()
