"""Export replicate tables, paired contrasts and the publication audit."""
import argparse
from audit19 import ROOT,NAMES,ACC,ENDPOINTS,GAINS,COMPARE,PAIR_FIELDS,stats,replay,read

LABELS=dict(zip(ENDPOINTS,['全体 R40','漂移 R40','对照 R40','漂移 R21–25','漂移 R21–40']))
LABELS.update({s+'_'+k:s.title()+' '+LABELS[k] for k in ENDPOINTS for s in ('post','pre')})
LABELS.update(gain_all_pp='全体 Δ',gain_shift_pp='漂移 Δ',gain_control_pp='对照 Δ',narrow_r40='窄端 R40',
    narrow_r22_40='窄端 R22–40',narrow_mad_pp='窄端波动',server_s='全程秒/轮',p95_s='R21–25 P95 秒',peak_s='R21–25 最大秒',
    emd='EMD 次数',before_rate='前期报警 %',control_rate='对照报警 %',hits_r21='R21 检出人数',
    moves='个人改簇人次',reclusters='全局重聚类次数',dispatch_s='下行秒/轮',receive_s='上行秒/轮')
NARROW=['narrow_r40','narrow_r22_40','narrow_mad_pp']
TIME=['emd','server_s','peak_s','p95_s']
DETECT=['before_rate','control_rate','hits_r21','reclusters','moves']
def factor(k):
    return 100 if k in ACC+NARROW[:2] or k.endswith('_rate') else 1

def write(out,check,units,grouped,gaps):
    report=[]
    add=report.append
    def tab(head,body):
        add('| '+' | '.join(head)+' |')
        add('| '+' | '.join([':---']+['---:']*(len(head)-1))+' |')
        for row in body:
            add('| '+' | '.join(map(str,row))+' |')
        add('')
    by={(s['method'],s['metric']):s for s in grouped}
    def num(v,k):
        if v is None:return '—'
        if k.endswith('_s'):return f'{v:.4f}'
        if k in ['emd','hits_r21','moves','reclusters']:return str(v)
        if k in GAINS:return f'{v:+.2f}'
        return f'{factor(k)*v:.2f}'
    def span(k,d,gap=False):
        if d is None:return '—'
        a,b,l,h=[d[j]*(1 if gap else factor(k)) for j in ['mean','std','min','max']]
        precision=4 if k.endswith('_s') else 2
        sign='+' if gap or k in GAINS else ''
        return f'{a:{sign}.{precision}f} ± {b:.{precision}f} [{l:{sign}.{precision}f}, {h:{sign}.{precision}f}]'
    def group(keys,methods=NAMES):
        tab(['方法']+[LABELS[k] for k in keys],[[NAMES[m]]+[span(k,by.get((m,k))) for k in keys] for m in methods])
    def show(keys):
        tab(['重复','方法']+[LABELS[k] for k in keys],[[u['rep'],NAMES[u['method']]]+
             [num(u[k],k) for k in keys] for u in units])
    def contrast_rows(which):
        tab(['配对（前者减后者）','指标','rep0','rep1','rep2','均值 ± SD [最小, 最大]'],
        [[NAMES[d['left']]+' − '+NAMES[d['right']],LABELS[d['metric']],
          *[f"{d['rep'+str(i)]:+.2f}" for i in range(3)],span(d['metric'],d,True)]
         for d in gaps if d['metric'] in which])
    add('# Step 19 · CIFAR-10 旋转域突变漂移配对审计\n')
    add('**3 组独立配对重复 · 6 个方法 · 18 次全新训练 · 720 个联邦轮次 · 21,600 条客户端记录。**\n')
    add('[交互图](explore.html) · [逐次结果](units.csv) · [全指标统计](summary.csv) · [配对差](paired_differences.csv) · [逐轮](rounds.csv) · [9 人去向](r21_destinations.csv) · [窄端](narrow_clients.csv) · [审计](integrity.json)\n')
    add('准确率用 %，差值和波动用百分点（pp）。先在每个重复内求客户端等权均值，区间指标再对轮次等权。汇总采用 3 个重复的算术均值、样本标准差（分母 2）与范围。所有差值均从未舍入的配对值计算。连续轮次和客户端均不增加重复数。\n')
    def value(m,k):return by[m,k]['mean']
    def contrast(m,k):
        return next(x for x in gaps if x['left']=='clusflot' and x['right']==m and x['metric']==k)
    def total(m,k):return sum(x[k] for x in units if x['method']==m)
    diff=contrast('prefix','post_r40_all')
    add('### 核心发现\n')
    add(f"- Unified 的 R40 全体 Post 相对 MSCFL 和 HeteroFL 的平均配对差分别是 {contrast('mscfl','post_r40_all')['mean']:+.2f} 和 {contrast('heterofl','post_r40_all')['mean']:+.2f} pp。相对 Prefix 的平均配对差为 {diff['mean']:+.2f} pp，范围为 {diff['min']:+.2f} 至 {diff['max']:+.2f} pp。三次实验中两者排名发生过反转。")
    add(f"- Prefix 在 R21–40 漂移组 Post 平均领先 Unified {-contrast('prefix','post_r21_40_shift')['mean']:.2f} pp。在 R21 需要换簇的 24 人次中，Prefix 正确迁移 {total('prefix','correct_r21')} 人次，Unified 正确迁移 {total('clusflot','correct_r21')} 人次。Unified 在两个非漂移窗口的报警率更低。")
    add(f"- R21–40 全体 Post 低于同轮 Pre 的轮数，Unified 为 {total('clusflot','decline_rounds_all')}/60，Prefix 为 {total('prefix','decline_rounds_all')}/60。其平均差分别为 {value('clusflot','gain_all_pp'):+.2f}、{value('prefix','gain_all_pp'):+.2f} pp。这是本地训练前后的观测差异，不能单凭该比较确定下降机制。")
    add(f"- 与 SubFLOT 比较，Unified 的 EMD 调用减少 {100*(1-value('clusflot','emd')/value('subflot','emd')):.2f}%，按三次平均耗时之比计算加速比为 {value('subflot','server_s')/value('clusflot','server_s'):.2f}×。R21–25 的 P95 却更高，分别为 {value('clusflot','p95_s'):.3f} 和 {value('subflot','p95_s'):.3f} 秒。\n")
    add('## 1　主要结果\n')
    for s in ['post','pre']:
        add('### '+('Post　本地训练后的准确率' if s=='post' else 'Pre　收到模型后、本地训练前的准确率')+'\n')
        group([s+'_'+k for k in ENDPOINTS])
    add('### 本地训练前后变化与窄端稳定性\n')
    add('Δ 为 R21–40 同一轮、同一批客户端的 Post 减 Pre。负值表示本地训练后当轮测试准确率平均下降。窄端为当次全部 7 名 ρ=0.75 客户端，波动取每人 R22–40 区间内 18 个相邻差的绝对值，再对 7 人取均值，共 126 对。\n')
    group(GAINS)
    group(NARROW)
    add('### 报警与开销\n')
    group(DETECT,['mscfl','prefix','clusflot'])
    group(TIME)
    add('前期为 R1–20 全体，后期为 R21–40 的 21 名对照客户端。各次先按合格机会数算率。服务端为 dispatch + receive，同轮相加后对 40 轮取平均。高发窗口预先定为 R21–25，P95 用 5 个观测的线性插值，即第二大值的 20% 加最大值的 80%。短窗 P95 仅描述本次观测。\n')
    add('## 2　配对差值（pp）\n')
    add('逐个重复先做方法差，再对三个差值汇总。正值表示左侧指标较高，波动越低越稳。小样本范围仅供描述，不能由 3 次重复得出总体显著性结论。\n')
    for title,keys in [('Post',ACC[:5]),('Pre',ACC[5:]),('本地训练前后变化与窄端',GAINS+NARROW)]:
        add(f'### {title}\n')
        contrast_rows(keys)
    add('## 3　逐次结果\n')
    for title,keys in [('Post（%）',ACC[:5]),('Pre（%）',ACC[5:]),('R21–40 本地变化（pp）与窄端',GAINS+NARROW),
                       ('服务端开销',['emd','dispatch_s','receive_s','server_s','peak_s','p95_s'])]:
        add(f'### {title}\n')
        show(keys)
    add('### 报警、重聚类和个人改簇\n')
    add('只列带检测器的 3 个方法。HeteroFL、FedRolex 和 SubFLOT 没有相应检测与迁移机制，原表留空。R1 初始分配不算改簇。MSCFL 自 R3 起比较本轮汉明距离和上轮的 1.1 倍，任一人报警触发一次全局重聚类。重聚类可能改变没有报警的客户端。Prefix 和 Unified 需要 5 个历史分数且冷却年龄至少 3，报警后清空窗口。\n')
    def ratio(u,k):return f"{u[k+'_alarms']}/{u[k+'_eligible']}"
    active=[u for u in units if u['hits_r21'] is not None]
    tab(['重复','方法','前期报警/机会','对照报警/机会','R21 检出/9','R21 合格/9','全局重聚类','个人改簇','其中未报警者改簇'],
         [[u['rep'],NAMES[u['method']],ratio(u,'before'),ratio(u,'control'),f"{u['hits_r21']}/9",f"{u['eligible_r21']}/9",u['reclusters'],u['moves'],u['moves_unflagged']] for u in active])
    add('### R21 漂移组去向\n')
    add('以 R20 的簇和旋转域列联表冻结最大匹配，遇并列用字典序优先。下表“原在目标、正确迁移、迁错、报警未动、漏检未动”五项之和为 9。已在目标的优先归入第一列，误踢单列。余者按实际目的地分，到达目标计正确，去了其他错误簇计迁错，仍在错误原簇按有无报警拆开。MSCFL 的全局重聚类可使未报警者改簇。漏检未动包含当轮未达到检测资格的客户端，另列其中无资格人数。四类汇总时将“迁错”和“报警未动”合并为错误响应。\n')
    tab(['重复','方法','原在目标','正确迁移','迁错','报警未动','漏检未动','漏检中无资格','原在目标后被移出','目标有歧义','无歧义的正确迁移/需换簇'],
         [[u['rep'],NAMES[u['method']],*[u[k+'_r21'] for k in ['already','correct','moved_wrong','stayed_wrong','missed','missed_ineligible','departed','ambiguous']],
           f"{u['strict_correct_r21']}/{9-u['ambiguous_r21']-u['strict_already_r21']}" if 9-u['ambiguous_r21']-u['strict_already_r21'] else '—'] for u in active])
    add('若某域的最优目标不唯一，或该域并非对应簇的唯一众数，目标视为有歧义。严口径剔除这些人。完整 [R20 映射](target_map_r20.json)、[每人去向](r21_destinations.csv)、各指标逐次及三次汇总 [CSV](summary.csv) 均保留。旋转标签只用于离线审计。\n')
    add('## 4　配对与运行审计\n')
    tab(['重复','种子','分配 SHA 前缀','宽度 SHA 前缀','初始权重 SHA 前缀','R21 漂移客户端'],
         [[x['rep'],x['seed'],x['manifest'][:14],x['width_sha'][:14],x['initial_model'][:14],', '.join(map(str,x['drift']))] for x in check['pair_locks']])
    add('rep0 的样本、宽度、域、漂移随机流沿用 42、43、44、45。rep1 与 rep2 分别从 43、44 派生四个独立子流。每次使用 50,000 张训练图、10,000 张测试图，30 人全参与，三个初始旋转域各 10 人。R21 起每域随机 3 人轮换至下一域，训练与测试同步切换。四档 ρ=0/0.25/0.5/0.75 的人数始终为 8/8/7/7。[数据划分复核](allocation_replay.json) 由官方归档重建全部 180,000 个图像归属。\n')
    add('每组 6 个方法的初始完整模型哈希、划分、剪枝率、旋转域、漂移名单和训练预算一致。所有模型使用无仿射参数的单组 GroupNorm、SGD 0.01、动量 0.9、权重衰减 0.0005、batch 128、本地 3 个 epoch。HeteroFL、FedRolex、Prefix 和 Unified 的 R1 前缀下发在训练前逐人正确数一致。MSCFL 下发全宽模型，预训练 1 个 epoch 后剪枝再训练 2 个，Pre 与 Post 模型宽度可不同。SubFLOT 保留起始 OTP，α=0.5，每轮独立 OTP 与 OTA。两种簇方法 α=0.7，重置为 0.9。三种使用 SAR 的方法 λ=0.01。FedRolex 沿用项目按样本数加权的滚动切片实现。\n')
    n=sum(p.get('same_test_counts_as_legacy',False) for p in check['raw'])
    add(f'6 个 rep0 方法均重新运行，既有实验来自不同批次和运行代码。旧日志只用于回归检查，{n}/6 组的全部逐轮、逐人 Pre 和 Post 正确数与旧记录逐项相同。旧记录的耗时与成绩未进入汇总。核验了单卡 RTX 5060 Ti、PyTorch 2.9.1+cu128、同一运行文件集及单线程服务器。三个重复轮换方法顺序，18 次训练串行进行。全量核对了实际 ot.emd 调用、计时相加、正确数、SAR 强度、报警资格与改簇。MSCFL 依据记录的汉明距离复核，原始通道掩码未留存。\n')
    add('## 5　复算\n')
    add('在包内执行 `python verify_bundle.py` 核对全部文件。运行 `python report19.py --out replay` 从日志重建汇总，再运行 `python explore19.py --out replay` 生成交互页。三者只需 Python 3.11 或更新版本的标准库。安装 NumPy 后，运行 `python independent19.py --out replay` 可独立核算准确率、配对差和计时。若持有官方 CIFAR-10 Python 归档，可安装 NumPy 后运行 `python verify_split19.py --archive cifar-10-python.tar.gz --out replay/allocation_replay.json` 复核每一张图的归属。训练入口为 `python run19.py --archive cifar-10-python.tar.gz --output new-results`，要求与原实验相同的 CUDA 环境。\n')
    (out/'report.md').write_text('\n'.join(report),encoding='utf-8')

if __name__=='__main__':
    from pathlib import Path
    p=argparse.ArgumentParser()
    p.add_argument('--results',type=Path,default=ROOT/'results')
    p.add_argument('--out',type=Path,default=ROOT)
    args=p.parse_args()
    data=replay(args.results,args.out)
    write(args.out,*data)
    print('PASS 18 runs, 720 rounds, 21600 client-rounds, 3 matched replicates.')
