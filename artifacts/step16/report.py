"""Replay all 4,800 HAR records and generate tables. Python 3.11+, standard library."""
from __future__ import annotations
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, pstdev
from types import SimpleNamespace
from recovery import draw
from runtime.day4_final_cifar_report import close, finite, migration_metrics, require

ROOT = Path(__file__).resolve().parent
SHA = '634a02ad6637be1aa72c0980a21512c2099b9b92a85da31c5576791096656e46'
ARMS = {
    'ClusFLOT-Unified': ('injective', 'cluster_mean'),
    'ClusFLOT-DenseOT-ClusterMean': ('dense', 'cluster_mean'),
    'ClusFLOT-Legacy': ('dense', 'initial'),
    'Clustered-Prefix': ('prefix', 'cluster_mean'),
}
ID = [str(n) for n in range(1, 31)]
ACCS = ('r21_shift', 'r21_25_shift', 'r21_40_shift', 'r40_shift', 'r40_control', 'r40_all')


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def verify_split(results):
    audit = read(ROOT / 'audit.json')
    second = read(ROOT / 'independent_audit.json')
    receipt = read(results / 'worker_audit.json')
    require(digest(ROOT / 'har_split_clean.json') == SHA == audit['manifest_sha256']
            == second['manifest_sha256'], 'split SHA')
    require(receipt['audit'] == audit and audit['passed'], 'worker receipt')
    require(all(audit['totals'][k] == v for k, v in second['clean'].items()), 'audit mismatch')
    require(all(second['clean'][k] == 0 for k in ('affected_tests', 'full_matches',
                                                  'test_front_train_back', 'test_back_train_front')), 'overlap')
    sources = {p.relative_to(ROOT).as_posix(): digest(p) for p in (ROOT / 'runtime').rglob('*.py')}
    require(sources == receipt['files'], 'worker source differs')
    return audit


def replay(path, arm, audit):
    cfg = read(path / 'config.json')
    raw = read(path / 'summary.json')
    require(cfg['arm'] == arm and (cfg['alignment'], cfg['direction']) == ARMS[arm], 'arm')
    for key, val in dict(seed=42, optimizer='adam', lr=.002, batch_size=64, local_epochs=3,
                         rounds=40, drift_after=20, scenario='drift', cache_period=5,
                         window=5, kappa=2., alpha=.5, reset_alpha=.9, sar_lambda=1.,
                         manifest_sha256=SHA, pool_sha256=audit['pool_sha256'],
                         archive_sha256=audit['archive_sha256']).items():
        require(cfg[key] == val, key)
    with (path / 'rounds.csv').open(encoding='utf8', newline='') as f:
        rows = list(csv.DictReader(f))
    logs = [json.loads(line) for line in (path / 'clients.jsonl').read_bytes().splitlines()]
    finite(logs)
    require(len(rows) == len(logs) == raw['rounds_completed'] == 40, 'rounds')
    shift = set(map(str, cfg['shifted_subjects']))
    require(len(shift) == 9 and shift == {i for i in ID if cfg['initial_label_offsets'][i]
                != cfg['post_shift_label_offsets'][i]}, 'shifted population')
    history = {i: [] for i in ID}
    reset = {}
    metrics = []
    groups = {'pre': [], 'control': []}
    for t, (row, event) in enumerate(zip(rows, logs, strict=True), 1):
        people = event['clients']
        require(t == event['round'] == int(row['round']) and set(people) == set(ID), 'participation')
        flags = 0
        for i in ID:
            p = people[i]
            size = audit['clients'][i]
            stage = 'initial_label_offsets' if t <= 20 else 'post_shift_label_offsets'
            require(p['label_offset'] == cfg[stage][i] and p['rho'] == cfg['pruning_rates'][i]
                    and p['in_shift_group'] == (i in shift) and p['shifted'] == (i in shift and t > 20), 'assignment')
            require(p['training']['examples_seen'] == 3 * size['train']
                    and p['training']['steps'] == 3 * math.ceil(size['train'] / 64), 'training budget')
            for part in ('pre', 'post'):
                acc = p[part]
                require(0 <= acc['correct'] <= acc['samples'] == size['test'], 'sample count')
                close(acc['accuracy'], acc['correct'] / size['test'], 'client accuracy')
            old = 0 if t == 1 else logs[t-2]['clients'][i]['cluster']
            age = t - reset[i] if i in reset else 3
            require(p['source_cluster'] == old and p['migration_age'] == age, 'source or reset')
            close(p['dispatch_alpha'], .9 if age == 0 else .5, 'alpha')
            close(p['training']['sar_weight'], p['rho'] * min(1., age / 3), 'SAR')
            last = history[i]
            threshold = None
            if len(last) == 5:
                mu = mean(last)
                threshold = mu + 2 * max(pstdev(last), .08 * mu, 1.e-6)
            close(p['threshold'], threshold, 'threshold')
            eligible = threshold is not None and age >= 3
            cost = .5 * (p['transport_cost'] + 1. - p['direction_cosine'])
            close(p['cost'], cost, 'drift score')
            fired = eligible and cost > threshold
            require(p['eligible'] == eligible and p['triggered'] == fired, 'alarm replay')
            require(p['migrated'] == (t > 1 and old != p['cluster']), 'movement count')
            if fired:
                choices = p['candidate_similarities']
                require(len(choices) == 3 and choices[str(p['cluster'])] == max(choices.values()), 'routing')
                flags += 1
                reset[i] = t + 1
                history[i] = []
            else:
                require(t == 1 or p['cluster'] == old, 'untriggered migration')
                history[i] = (last + [cost])[-5:]
            if t <= 20:
                groups['pre'].append(p)
            elif i not in shift:
                groups['control'].append(p)
        n = 0 if arm == 'Clustered-Prefix' else 2 * (3 * flags + (30 - flags) * ((t - 1) % 5 == 0))
        require(flags == int(row['triggered']) and n == int(row['emd_solves']), 'EMD accounting')
        vals = {key: mean(people[i]['post']['correct']/audit['clients'][i]['test']
                       for i in ID if i in cohort)
                for key, cohort in [('macro_accuracy', set(ID)), ('shift_group_accuracy', shift),
                                     ('control_accuracy', set(ID)-shift)]}
        for key, val in vals.items():
            close(row[key], val, key)
        wall = float(row['dispatch_s']) + float(row['receive_s'])
        close(wall, row['server_s'], 'server timing')
        require(wall > 0, 'timing')
        metrics.append(dict(arm=arm, round=t, **vals, emd_solves=n, server_s=wall))
    total = sum(m['emd_solves'] for m in metrics)
    require(raw['total_emd_solves'] == total, 'solver receipt')
    close(raw['last_round']['macro_accuracy'], metrics[-1]['macro_accuracy'], 'summary')
    # Day 4's matching code uses label_offset as the categorical domain, also in HAR.
    mapped = migration_metrics(SimpleNamespace(method='clusflot', scenario='feature-drift',
                                               config=cfg, clients=logs))
    ms = mapped['summary']
    series = [m['shift_group_accuracy'] for m in metrics]
    summary = dict(arm=arm, r21_shift=series[20], r21_25_shift=mean(series[20:25]),
                   r21_40_shift=mean(series[20:40]), r40_shift=series[-1],
                   r40_control=metrics[-1]['control_accuracy'], r40_all=metrics[-1]['macro_accuracy'])
    for key, group in groups.items():
        hits = sum(p['triggered'] for p in group)
        eligible = sum(p['eligible'] for p in group)
        summary.update({key+'_alarms':hits, key+'_eligible':eligible, key+'_rate':hits/eligible})
    summary.update(r21_detected=ms['r21_detected_all9'], shift_size=9,
                   r21_moved=sum(p['r21_migrated'] for p in mapped['clients']),
                   r21_exact=ms['r21_reached_target_among_needs_change'], needs_move=ms['needs_cluster_change'],
                   ambiguous=ms['ambiguous_targets'], evicted=ms['r21_departed_preexisting_correct_target'],
                   emd_total=total, server_s=mean(m['server_s'] for m in metrics))
    common = {k:v for k,v in cfg.items() if k not in ('arm','alignment','direction')}
    r1 = {i:{k:p[k] for k in ('pre','post','r1_upload_sha256','embedding_sha256','cluster')}
          for i,p in logs[0]['clients'].items()}
    return summary, mapped, metrics, common, r1


def md_table(header, body):
    def row(values):
        return '| ' + ' | '.join(map(str,values)) + ' |'
    return '\n'.join([row(header), row([':---']+['---:']*(len(header)-1)), *map(row,body)])


def formatted(rows, audit, cfg, r1):
    acc = md_table(['方法','R21 漂移','R21–25 漂移','R21–40 漂移','R40 漂移','R40 对照','R40 全体'],
        [[d['arm'], *[f"{d[k]:.2%}" for k in ACCS]] for d in rows])
    events = md_table(['方法','R1–20 全体报警','R21–40 对照报警','R21 检出','R21 移动人数','R21 精准迁移','EMD 总数','秒/轮'],
        [[d['arm'],*[f"{d[k+'_alarms']}/{d[k+'_eligible']} ({d[k+'_rate']:.2%})" for k in ('pre','control')],
          f"{d['r21_detected']}/9",d['r21_moved'],f"{d['r21_exact']}/{d['needs_move']}" if d['needs_move'] else '不适用',
          d['emd_total'],f"{d['server_s']:.4f}"] for d in rows])
    extra = md_table(['方法','目标不明确','已在目标簇','误移出目标','R1 服务端秒','R2–40 秒/轮'],
        [[d['arm'],d['ambiguous'],9-d['ambiguous']-d['needs_move'],d['evicted'],
          f"{d['r1_server_s']:.4f}",f"{d['r2_40_server_s']:.4f}"] for d in rows])
    changes = md_table(['差值（百分点）','R21 漂移','R21–25 漂移','R21–40 漂移','R40 漂移','R40 对照','R40 全体'],
        [[title,*[f"{100*(rows[a][k]-rows[b][k]):+.2f}" for k in ACCS]]
         for a,b,title in [(0,1,'Unified − DenseOT-ClusterMean'),(1,2,'DenseOT-ClusterMean − Legacy'),
                            (0,3,'Unified − Prefix')]])
    totals, bounds = audit['totals'], audit['ranges']
    sizes = ' / '.join(str(sum(p['cluster']==k for p in r1.values())) for k in range(3))
    before = md_table(['方法','R20 漂移组','R21 相对 R20（百分点）','R40 相对 R20（百分点）'],
        [[d['arm'],f"{d['r20_shift']:.2%}",f"{100*(d['r21_shift']-d['r20_shift']):+.2f}",f"{100*(d['r40_shift']-d['r20_shift']):+.2f}"] for d in rows])
    winner = max(rows,key=lambda d:d['r21_40_shift'])
    best = max(rows,key=lambda d:d['r40_all'])
    return f"""# Step 16 · UCI-HAR 时间块划分与突变漂移

单种子 42，30 名受试者，4 组各 40 轮，共 4,800 条客户端轮次记录。R21–40 漂移组均值最高的是 **{winner['arm']}（{winner['r21_40_shift']:.2%}）**。R40 全体最高的是 **{best['arm']}（{best['r40_all']:.2%}）**。结果仅描述本次运行。

## 1　划分冻结与独立审计

- 官方训练和测试文件的受试者互不重叠。保留发布行序，按人和活动形成 180 个序列。每序列取前 round(0.8 × (n − 2)) 个窗训练，跳过 2 窗，余下连续窗测试。未随机抽窗。
- 原始 10,299 窗中训练 {totals['train']:,}、测试 {totals['test']:,}、丢弃 {totals['discarded']}。每人原始 {bounds['original'][0]}–{bounds['original'][1]}，训练 {bounds['train'][0]}–{bounds['train'][1]}，测试 {bounds['test'][0]}–{bounds['test'][1]}，保留 {bounds['retained'][0]}–{bounds['retained'][1]}。30/30 人两侧均有全部 6 类。
- 以人划定检查范围，跨全部活动穷举 {totals['pairs']:,} 对训练窗与测试窗。9 通道 float32 逐字节比对，测试前 64 步与训练后 64 步相同 0 对，反向 0 对，重复整窗 0 对，受影响测试窗 0/{totals['test']:,}。独立位模式复核与训练机审计一致。旧清单阳性对照复现 1,940/2,074 个受影响测试窗，仅用于核对审计程序。
- 官方窗口文件未提供独立时间戳或录制段 ID。相邻同人同类窗的 64 步精确衔接形成 {audit['exact_contiguous_chains']} 条可观察连续链，已核验链内顺序。审计支持精确重叠为零，不能保证不同录制会话隔离或排除相近动作的时间相关性。
- [冻结清单](har_split_clean.json) SHA-256 为 `{SHA}`。
- [逐人逐类样本数](subject_activity.csv) · [审计](audit.json) · [独立检查](independent_audit.json) · [训练机收据](results/worker_audit.json)

## 2　Post 准确率

{acc}

先对每名受试者本地训练后的测试正确数除以其测试窗数，再对组内客户端等权平均。区间取首尾均含的逐轮宏平均。R21 Post 发生在该轮报警和路由之前，R21 的迁移最早影响 R22 的下发。

![四组同一批漂移受试者的逐轮 Post 准确率，R21 同步改变训练与测试标签](recovery.svg)

### 漂移前起点\n\n{before}\n\n部分差距在漂移前已经出现，因此不能将 R40 方法间的差距全部归因于漂移检测或迁移。\n\n### 配对差值

{changes}

差值使用未舍入原数。第一行考察单射下行、稀疏回写和活跃坐标相对稠密 OT 的组合变化。第二行在稠密 OT 下只改变方向参照。第三行比较 OT 个性化匹配与固定前缀，包含匹配残差定义的差异。

## 3　报警、迁移与服务端开销

{events}

- 报警分母逐条复算。仅已有 5 个历史分数且迁移年龄至少 3 的客户端轮次有资格报警。报警后清空历史，下一轮重置代理。静态期统计所有 30 人，漂移后仅计 21 名对照。R21 检出以全部 9 名漂移者为分母。
- 按 R20 的簇与标签偏移列联表做一对一最大匹配，跨漂移冻结。排除映射不唯一或目标域不是该簇唯一众数的情况。精准迁移分母仅含原本需要换簇者，分子仅计 R21 当轮落在目标簇者。移动人数也只统计漂移组。目标评估使用的标签偏移未输入聚类或路由。
- EMD 为实际调用计数，已按刷新日程、报警和隐层数逐轮复算。服务端时间为 40 轮 dispatch + receive 的算术平均，包括首轮，排除端侧训练和评估。四组依次运行，耗时受首轮初始化和机器负载影响。

{extra}

[按人核查 R21](migration_r21.csv) · [逐轮曲线数据](trajectories.csv) · [汇总 CSV](summary.csv) · [含映射和协议的 JSON](summary.json)

## 4　受控协议

各组使用同一 HARCNN、同一份划分和同一初始参数。R1 固定共享前缀，所有客户端的上传权重摘要、聚类输入摘要、训练前后测试结果与簇编号在四组间逐一一致。R1 以已知前缀坐标构造 Embedding C，首卷积按宽度去均值、分类头按全体去均值，分别单位化后拼接做 Ward 聚类。簇规模为 {sizes}。

- Adam，学习率 0.002，本地 3 个 epoch，batch 64。剪枝率为 0、0.25、0.50、0.75。沿用 HAR 的 α = 0.5，重置 α = 0.9，SAR λ = 1，P = 5，κ = 2，相对噪声地板 0.08。
- R1–20 三个标签偏移域各 10 人，R21 起每域 3 人的训练及测试标签偏移切到下一域。漂移受试者编号为 {', '.join(map(str,cfg['shifted_subjects']))}。
- 方向层统一为 conv1、conv2、classifier。Unified 采用 CIFAR 的簇均值参照、单射下行及 Sparse OTA。DenseOT-ClusterMean 和 Legacy 均用稠密 OT，前者以等权簇均值为参照，后者以初始模型为参照。这里的 Legacy 保留原 HAR 方向基准和稠密映射，首轮分簇及方向层服从本次统一对照，不能视作旧归档的逐行复现。Prefix 使用簇均值、固定前缀对应残差及按坐标样本加权聚合。
- 初始权重 SHA-256 为 `{cfg['initial_model_sha256']}`。训练硬件为 {cfg['gpu']}，PyTorch {cfg['torch']}，POT {cfg['pot']}，服务端 Torch 线程数 {cfg['threads']}。

复核方法见 [README](README.md)。单一随机种子不支持跨种子显著性结论，旧随机切分与本次时间块切分的准确率也不能直接比较。
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT/'results')
    parser.add_argument('--out', type=Path, default=ROOT)
    args = parser.parse_args()
    audit = verify_split(args.results)
    rows, curves, details, moves = [], [], {}, []
    common = r1 = None
    for arm in ARMS:
        row, mapping, series, cfg, first = replay(args.results/arm, arm, audit)
        if common is None:
            common, r1 = cfg, first
        require(common == cfg, 'config mismatch')
        require(first == r1, 'first-round upload, embedding, prediction or cluster mismatch')
        row['r20_shift'] = series[19]['shift_group_accuracy']
        row['r1_server_s'] = series[0]['server_s']
        row['r2_40_server_s'] = mean(m['server_s'] for m in series[1:])
        rows.append(row)
        curves.extend(series)
        details[arm] = mapping
        moves.extend(dict(arm=arm, **p) for p in mapping['clients'])
    sizes = [dict(subject=i,activity_id=j,train=tr,discarded=gap,test=te)
             for i in ID for j,(tr,gap,te) in enumerate(audit['clients'][i]['by_activity_train_gap_test'],1)]
    output = dict(summary=rows, common_config=common, r1_matched_clients=r1, migration=details,
                  audit_sha256=digest(ROOT/'audit.json'), records_checked=4800)
    args.out.mkdir(parents=True,exist_ok=True)
    for name, data in [('summary',rows),('trajectories',curves),('migration_r21',moves),('subject_activity',sizes)]:
        write_csv(args.out/(name+'.csv'), data)
    (args.out/'summary.json').write_bytes((json.dumps(output,indent=2,allow_nan=False)+'\n').encode())
    draw(curves, args.out/'recovery.svg')
    (args.out/'report.md').write_bytes(formatted(rows,audit,common,r1).encode())
    print('PASS: 4 arms, 160 rounds, 4800 client records, shared initialization and 30 identical R1 uploads.')


if __name__ == '__main__':
    main()
