"""Build the short interpretation from the actual matched rows in the archive."""
import csv
from statistics import mean, stdev

from table24a import BASE,CROSS,FROZEN


def load(folder,key,**where):
    with (folder/(key+'.csv')).open(encoding='utf8',newline='') as f:
        return [row for row in csv.DictReader(f) if all(row[k]==v for k,v in where.items())]


def total(rows,key):
    return sum(int(x[key]) for x in rows)


def arrivals(rows):
    return f"{total(rows,'arrived_within2')}/{total(rows,'need')}"


def avg(rows,key):
    return mean(float(l[key]) for l in rows)


def findings(folder):
    lines=['## 主要发现','',
           '**R21 只改一次选簇，下一轮下发效果就能区分两种规则。** '
           '12 组实验的 R20 状态、R21 上传、报警与迁出名单完全一致。从 R22 起两边都用方向法。'
           '下表给出方向法减单轮非源最小残差的配对差。每格为 3 次重复的均值 ± 样本标准差，单位为百分点。','',
           '| 数据集 | 通道映射 | R22 漂移 Pre | R22 实迁 Pre | R22–40 漂移 Post | R40 全体 Post |',
           '|---|---|---:|---:|---:|---:|']
    pair='Directional - R21-Swap'
    cols=['r22_shift_pre_pp','r22_movers_pre_pp','r22_40_shift_post_pp','r40_all_post_pp']
    for data in ('HAR','CIFAR-10'):
        for method in ('Unified','Prefix'):
            delta=load(folder,'r21_swap_paired',dataset=data,method=method,contrast=pair)
            if len(delta)!=3:raise ValueError('R21 pairs')
            def cell(key):
                values=[float(x[key]) for x in delta]
                return f'{mean(values):+.2f} ± {stdev(values):.2f}'
            lines.append('| '+' | '.join([data,method,*map(cell,cols)])+' |')
    wins={x['metric']:x['wins']+'/'+x['comparisons'] for x in load(folder,'r21_swap_wins',contrast=pair)}
    lines.extend(['',f'按上述四列统计，方向法胜场依次为 {"、".join(wins[x] for x in cols)}。'
                  '这些配对共用部分数据划分，不能把 12 组当成 12 个独立随机样本。'
                  'HAR Unified 从全程强制迁出改成仅 R21 替换后，R22–40 对照组迁出明显减少，'
                  '说明早先全程替换的差距同时受后续路由影响。','',
                  '**冻结阈值能恢复一部分被滚动窗口挡下的迁移，效果随数据集和重复而变。** '
                  '表中分子为两轮内到达目标的人次，分母只含原来不在目标簇的漂移人次。双波合计按两次实际漂移事件计数，R40 每条轨迹只计一次。'
                  '对照误迁列为单波 R22–40 或双波两阶段合计。','',
                  '| 数据与组别 | Base 到达 | Cross 到达 | 冻结到达 | 对照误迁 Base → 冻结 | R40 全体 Post Base → 冻结 |',
                  '|---|---:|---:|---:|---:|---:|'])
    for ds,label in [('har','HAR'),('cifar','CIFAR-10')]:
        for wave,scope,title in [(False,'rep0-2','单波主组'),(False,'rep3-4','单波留出'),(True,'rep0-2','双波主组')]:
            tag='confirm2_frozen_'+('twowave' if wave else 'single')
            base=load(folder,tag,dataset=ds,scope=scope,rule=BASE)
            tau=load(folder,tag,dataset=ds,scope=scope,rule=FROZEN)
            cross=load(folder,tag,dataset=ds,scope=scope,rule=CROSS)
            if len(base)!=len(tau) or len(base)!=(6 if wave else (3 if scope=='rep0-2' else 2)):
                raise ValueError('confirmation pairs')
            def post(xs):
                keep=[x for x in xs if not wave or x['onset']=='16']
                return f"{avg(keep,'r40_all_post_pct'):.2f}%"
            moves='phase_control_moves' if wave else 'r22_40_control_moves'
            lines.append(f"| {label} {title} | {arrivals(base)} | {arrivals(cross) if wave else '—'} | {arrivals(tau)} | "
                         f"{total(base,moves)} → {total(tau,moves)} | {post(base)} → {post(tau)} |")
    lines.extend(['','HAR 双波中冻结阈值恢复了正确到达，但在 HAR 单波留出组仍有次轮改选目标导致的错误。'
                  'CIFAR-10 双波的冻结策略优于旧确认规则，仍落后于立即迁移。'
                  '阈值越界、跨簇确认、正确到达应分别报告。这里保留预设策略，不按测试结果改参数。','',
                  '**低估簇数对 HAR 的影响更大。** 下表以 K=3 为参照，列出 Unified 的三次配对均值差，单位为百分点。','',
                  '| 数据集 | K | R40 全体 Post 差 | R21–40 漂移 Post 差 |',
                  '|---|---:|---:|---:|'])
    for data in ('HAR','CIFAR-10'):
        for k in ('2','4'):
            delta=load(folder,'k_misspec_paired',dataset=data,method='Unified',K=k)
            lines.append(f"| {data} | {k} | {avg(delta,'r40_all_post_pp'):+.2f} | {avg(delta,'r21_40_shift_post_pp'):+.2f} |")
    allk=load(folder,'k_misspec_pooled')
    lines.extend(['',f"两种映射、三个 K 值合计出现空簇 {total(allk,'empty_cluster_rounds')}/{total(allk,'cluster_rounds')} 个簇轮。"
                  'HAR 的 K=4 即便终点全体准确率接近 K=3，漂移组的恢复均值仍下降。CIFAR-10 的 K=4 均值小幅提高，逐次差值有正有负。'])
    return '\n'.join(lines)+'\n'
