"""Offline Step 21A replay. The five checkpoints and their limits follow trace21a.py."""
from collections import Counter
import csv
from hashlib import sha256
from itertools import combinations
import json
from math import isfinite, ceil
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
MODES = ('fp32', 'default')
ARMS = ('native', 'forced', 'repeat')
PAIRS = tuple(combinations(ARMS, 2))
PATH = ('aggregate', 'download', 'first_gradient', 'upload')
CONTROL = 'arithmetic_control'
POINTS = (*PATH, CONTROL)
IDS = tuple(map(str, range(1, 31)))
CLUSTERS = ('0', '1', '2')
# Conv2d weights/biases and classifier weights/biases. GroupNorm is non-affine.
PARAMETERS = {0.: 390986, .25: 220666, .5: 98730, .75: 25178}
NAME = dict(aggregate='R1 聚合模型', download='R2 实际下发', first_gradient='R2 首批梯度',
            upload='R2 训练后模型', arithmetic_control='R2 旁路重算')
MODE_NAME = dict(fp32='确定性 FP32', default='默认 BF16')
ARM_NAME = dict(native='原生', forced='强制', repeat='复跑')


def require(value, what):
    if not value:
        raise ValueError('Step 21A: ' + what)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def indexed(path, fields):
    result = {}
    with path.open(encoding='utf8', newline='') as f:
        for row in csv.DictReader(f):
            key = tuple(row[field] for field in fields)
            require(key not in result, 'duplicate ' + repr(key))
            result[key] = row
    return result


def emit(path, rows):
    with path.open('w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check_config(config):
    frozen = HERE / 'locks' / 'cifar'
    worker = read(frozen / 'worker.json')
    require(config['lock'] == read(frozen / 'rep0.json'), 'rep0 lock')
    require(config['env'] == dict(worker['environment'], gpu_uuid_sha256=worker['gpu_uuid_sha256']), 'worker')
    require(config['source'] == {f: digest(HERE/f) for f in ('trace21a.py', 'common21.py')}, 'source hashes')
    require(all(digest(HERE/'runtime'/name) == h for name, h in worker['runtime'].items()), 'runtime')
    require(config['workspace'] == ':4096:8', 'cuBLAS workspace')
    require(config['modes']['fp32'] == dict(amp=False, deterministic=True,
                                           cudnn_tf32=False, matmul_tf32=False), 'fp32 flags')
    require(config['modes']['default']['amp'] and not config['modes']['default']['deterministic'],
            'default autocast')
    assignments = (frozen/'rep0.u8').read_bytes()
    require(sha256(assignments).hexdigest() == config['lock']['index_sha256'], 'sample assignment')
    return Counter(assignments[:50000]), Counter(assignments[50000:])


def load_logs(trace, rates, counts):
    logs = {}
    for mode in MODES:
        for arm in ARMS:
            records = [json.loads(line) for line in (trace/f'{mode}-{arm}.jsonl').read_bytes().splitlines()]
            require(len(records) == 6, 'six rounds')
            for t, row in enumerate(records, 1):
                require((row['mode'], row['arm'], row['round']) == (mode, arm, t), 'run identity')
                people = row['clients']
                require(set(people) == set(IDS), 'one record per participant')
                flags = 0
                for i, p in people.items():
                    train, test = counts[0][int(i)], counts[1][int(i)]
                    tr = p['training']
                    require(p['rho'] == tr['rho'] == rates[i] and p['cluster'] in (0, 1, 2), 'roster')
                    require((tr['samples'], tr['examples_seen'], tr['steps']) ==
                            (train, 3*train, 3*ceil(train/128)), 'SGD budget')
                    require(tr['sar_weight'] == .01*rates[i] and tr['gamma_mig'] == 1, 'SAR')
                    require(all(isfinite(tr[k]) for k in ('ce_loss', 'sar_loss', 'loss')), 'training losses')
                    for side in ('pre', 'post'):
                        a = p[side]
                        require(0 <= a['correct'] <= a['samples'] == test and
                                a['accuracy'] == a['correct']/test and isfinite(a['loss']), 'test record')
                    flags += p['triggered']
                require(t == 6 or not flags, 'alarm before first opportunity')
                expected = 0 if arm == 'native' else (120+8*flags if t in (1, 6) else 0)
                require(row['emd'] == expected, 'solver schedule')
                for side in ('pre', 'post'):
                    require(row[side] == mean(p[side]['accuracy'] for p in people.values()), 'macro accuracy')
            logs[mode, arm] = records
    return logs


def compare_people(a, b):
    stats = {}
    left, right = a['clients'], b['clients']
    for side in ('pre', 'post'):
        stats[f'{side}_left_pct'] = 100*a[side]
        stats[f'{side}_right_pct'] = 100*b[side]
        stats[f'{side}_left_minus_right_pp'] = 100*(a[side]-b[side])
        for key in ('correct', 'loss'):
            diff = [abs(left[i][side][key] - right[i][side][key]) for i in IDS]
            stats[f'{side}_{key}_different'] = sum(d != 0 for d in diff)
            stats[f'{side}_{key}_max'] = max(diff)
    for key in ('loss', 'ce_loss', 'sar_loss'):
        diff = [abs(left[i]['training'][key] - right[i]['training'][key]) for i in IDS]
        stats[f'train_{key}_different'] = sum(d != 0 for d in diff)
        stats[f'train_{key}_max'] = max(diff)
    for key in ('cluster', 'triggered'):
        stats[key+'_different'] = sum(left[i][key] != right[i][key] for i in IDS)
    return stats


def summarize_tensors(records, rates, point):
    n = sum(PARAMETERS[0. if point == 'aggregate' else rates[i]] for i in records)
    return dict(objects=len(records), different_hashes=sum(x['left_sha'] != x['right_sha'] for x in records.values()),
                different_numeric=sum(int(x['changed']) > 0 for x in records.values()),
                changed=sum(int(x['changed']) for x in records.values()), elements=n,
                max_abs=max(float(x['max_abs']) for x in records.values()))


def first_event(rounds, tensors):
    # Compare like with like. Recorded EMD counts differ by design and are
    # not a floating-point difference. The side computation was never trained.
    for t, r in enumerate(rounds, 1):
        if t == 2 and tensors['download']['different_hashes']:
            return NAME['download']
        if r['pre_correct_different'] or r['pre_loss_different']:
            return f'R{t} Pre 评估'
        if t == 2 and tensors['first_gradient']['different_hashes']:
            return NAME['first_gradient']
        if any(r[f'train_{k}_different'] for k in ('ce_loss', 'sar_loss', 'loss')):
            return f'R{t} 训练损失'
        if t == 2 and tensors['upload']['different_hashes']:
            return NAME['upload']
        if r['post_correct_different'] or r['post_loss_different']:
            return f'R{t} Post 评估'
        if r['triggered_different'] or r['cluster_different']:
            return f'R{t} 报警或簇归属'
        if t == 1 and tensors['aggregate']['different_hashes']:
            return NAME['aggregate']
    return None


def analyze(root: Path, out: Path):
    """Analyze archived results only. All generated files are written under out."""
    trace = Path(root) / 'trace'
    out = Path(out)
    config, hashes = read(trace/'config.json'), read(trace/'sha256.json')
    rates = config['lock']['pruning_rates']
    logs = load_logs(trace, rates, check_config(config))
    keys = ('mode', 'left', 'right')
    raw = indexed(trace/'numeric.csv', (*keys, 'point', 'idx'))
    flags = indexed(trace/'correctness.csv', keys)
    require(len(raw) == 738 and len(flags) == 6, 'six pair comparisons with 123 checkpoints each')
    tensors, by_width, people, controls, first = [], [], [], [], []
    for mode in MODES:
        for a, b in PAIRS:
            key = (mode, a, b)
            run = dict(zip(keys, key))
            stages = {}
            for point in POINTS:
                ids = CLUSTERS if point == 'aggregate' else IDS
                data = {i: raw[(*key, point, i)] for i in ids}
                for i, x in data.items():
                    for arm, side in ((a, 'left'), (b, 'right')):
                        h = x[side+'_sha']
                        require(h == hashes[mode][arm][point][i] and len(h) == 64 and
                                set(h) <= set('0123456789abcdef'), 'snapshot hash')
                    changed, max_abs = int(x['changed']), float(x['max_abs'])
                    n = PARAMETERS[0. if point == 'aggregate' else rates[i]]
                    require(0 <= changed <= n and isfinite(max_abs) and max_abs >= 0 and
                            (changed == 0) == (max_abs == 0) and
                            (not changed or x['left_sha'] != x['right_sha']), 'tensor delta')
                stages[point] = summarize_tensors(data, rates, point)
                tensors.append(dict(**run, point=point, **stages[point]))
                if point != 'aggregate':
                    for rho in PARAMETERS:
                        by_width.append(dict(**run, point=point, rho=rho, **summarize_tensors(
                            {i: x for i, x in data.items() if rates[i] == rho}, rates, point)))
            per_round = []
            for t, (left, right) in enumerate(zip(logs[mode, a], logs[mode, b], strict=True), 1):
                stats = compare_people(left, right)
                if t == 2:
                    for side in ('pre', 'post'):
                        for metric in ('correct', 'loss'):
                            for measure in ('different', 'max'):
                                column = f'{side}_{metric}_{measure}'
                                require(float(flags[key][column]) == stats[column],
                                        'R2 correctness.csv differs from JSONL')
                per_round.append(stats)
                people.append(dict(**run, round=t, left_emd=left['emd'], right_emd=right['emd'], **stats))
            r2 = per_round[1]
            first.append(dict(**run, first_observation=first_event(per_round, stages),
                              first_tensor=next((k for k in PATH if stages[k]['different_hashes']), None),
                              first_numeric_tensor=next((k for k in PATH if stages[k]['changed']), None),
                              first_correct_count_round=next((t for t, p in enumerate(per_round, 1)
                                  if p['pre_correct_different'] or p['post_correct_different']), None),
                              first_post_count_round=next((t for t, p in enumerate(per_round, 1)
                                  if p['post_correct_different']), None),
                              r2_pre_count_diffs=r2['pre_correct_different'],
                              r2_pre_loss_diffs=r2['pre_loss_different'],
                              r2_post_count_diffs=r2['post_correct_different'],
                              r2_post_loss_diffs=r2['post_loss_different'],
                              r6_post_left_minus_right_pp=per_round[-1]['post_left_minus_right_pp']))
        native = hashes[mode]['native']['download']
        for arm in ARMS:
            record = hashes[mode][arm]
            controls.append(dict(mode=mode, arm=arm, clients=30,
                download_vs_own_control=sum(record['download'][i] != record[CONTROL][i] for i in IDS),
                control_vs_native_download=sum(record[CONTROL][i] != native[i] for i in IDS),
                download_vs_native_download=sum(record['download'][i] != native[i] for i in IDS)))

    files = ['numeric.csv', 'correctness.csv', 'config.json', 'sha256.json',
             *(f'{m}-{a}.jsonl' for m in MODES for a in ARMS)]
    audit = dict(passed=True, environment=config['env'], flags=config['modes'],
                 data_sha256={f: digest(trace/f) for f in files}, source=config['source'],
                 rounds=36, participant_rounds=1080, pairwise_snapshot_records=len(raw),
                 forced_repeats_per_mode=1, native_repeats_per_mode=0,
                 paired_first=first, controls=controls, tensor_summary=tensors,
                 verification_scope='cross-check recorded hashes, pairwise differences, logs and configuration; raw tensors not retained')
    md = render(first, tensors, controls, logs, config)
    out.mkdir(parents=True, exist_ok=True)
    for name, records in [('tensors', tensors), ('by_width', by_width), ('rounds', people),
                          ('first', first), ('control', controls)]:
        emit(out/f'trace_{name}.csv', records)
    (out/'trace_report.md').write_text(md, encoding='utf8')
    (out/'trace_audit.json').write_text(json.dumps(audit, ensure_ascii=False, allow_nan=False, indent=2)+'\n',
                                         encoding='utf8')
    return md, audit


def render(first, tensors, controls, logs, config):
    def pair(r):
        return ARM_NAME[r['left']] + ' / ' + ARM_NAME[r['right']]
    def stage(mode, point):
        return next(x for x in tensors if x['mode'] == mode and x['point'] == point
                    and x['left'] == 'native' and x['right'] == 'forced')
    def arm_control(mode, arm):
        return next(x for x in controls if x['mode'] == mode and x['arm'] == arm)
    default = config['modes']['default']
    lines = [
        '## Step 21A　固定前缀后的数值分叉', '',
        'CIFAR-10 rep0，每组 30 人、6 轮，全部处在漂移前。原生组使用固定前缀投影。强制组保留 OT 求解与残差计算，'
        '只把匹配通道强制设为前缀。复跑组在同一进程按同一设置重复强制组一次。每种精度各 3 组，共核验 1,080 条客户端记录。',
        '',
        '确定性 FP32 关闭自动混合精度与 TF32。默认组使用 BF16 自动混合精度，参数仍为 FP32，'
        f"cuDNN TF32={default['cudnn_tf32']}、矩阵乘 TF32={default['matmul_tf32']}。"
        '两个模式同时改变多项后端设置，比较时以同一模式内的配对为准。', '',
        '| 模式 | 比较 | 首个可见差异 | 首个不同张量 | R2 Pre 正确数 / 损失 | R2 Post 正确数 / 损失 | 首次 Post 正确数不同 |',
        '| --- | --- | --- | --- | ---: | ---: | ---: |']
    for r in first:
        when = r['first_post_count_round']
        lines.append(f"| {MODE_NAME[r['mode']]} | {pair(r)} | {r['first_observation'] or '未见'} | "
                     f"{NAME.get(r['first_tensor'], '未见')} | {r['r2_pre_count_diffs']} / {r['r2_pre_loss_diffs']} | "
                     f"{r['r2_post_count_diffs']} / {r['r2_post_loss_diffs']} | {('R'+str(when)) if when else '未见'} |")
    lines += ['', '正确数与损失两列均按逐人测试结果不同的人数计，分母各为 30。正确数相同仍可能有不同的逐样本预测。'
              '首个可见差异按实验步骤排列，排除设计上不同的 EMD 调用数和未参与训练的旁路。',
              '', '### 原生与强制前缀逐节点核对', '',
              '| 模式 | 观测点 | 哈希不同 / 总数 | 数值不同的元素 | 最大绝对差 |',
              '| --- | --- | ---: | ---: | ---: |']
    for mode in MODES:
        for point in POINTS:
            row = stage(mode, point)
            lines.append(f"| {MODE_NAME[mode]} | {NAME[point]} | {row['different_hashes']}/{row['objects']} | "
                         f"{row['changed']:,} | {row['max_abs']:.8g} |")
    lines += ['', 'R1 比较 3 个簇模型，按簇编号对应。R2 比较 30 个客户端。首批梯度取自第一次调用 SGD 更新前的参数梯度。'
              '快照记录 SHA-256、数值不同元素数和最大绝对差，未保留完整张量。R1 未逐人保存上传权重，R3–6 只比较日志。',
              '', '### R2 算术旁路与解释边界', '']
    for mode in MODES:
        a = arm_control(mode, 'forced')
        native = arm_control(mode, 'native')
        lines.append(f"- {MODE_NAME[mode]} 下，原生组实际下发与自身旁路有 {native['download_vs_own_control']}/30 人哈希不同。"
                     f"强制组实际下发与自身旁路有 {a['download_vs_own_control']}/30 人不同，"
                     f"其旁路与原生实际下发有 {a['control_vs_native_download']}/30 人不同。")
    hits = [m for m in MODES if stage(m, 'aggregate')['different_hashes'] == 0
            and stage(m, 'download')['changed'] > 0 and
            arm_control(m, 'forced')['control_vs_native_download'] == 0 and
            arm_control(m, 'forced')['download_vs_own_control'] > 0]
    if hits:
        lines += ['', '、'.join(MODE_NAME[m] for m in hits) +
                  ' 下，R1 聚合后各簇参数哈希一致，改用原生算术旁路重算后 R2 的下发哈希重新吻合。'
                  '这一结果支持把观测到的下发分叉定位到两种融合计算路径。']
    lines += ['', '原生路径先乘再加，强制路径使用 `lerp_`。两者在实数下等价，浮点舍入可能不同。'
              '`arithmetic_control` 只用每组自身的簇参数、历史代理与 α，在 R2 旁路重算一次原生下发。'
              '旁路结果未送进训练，因此它无法直接说明改用同一算术后梯度、后续精度或迁移是否一致。'
              '同一模式只有一次强制复跑，原生组未复跑，不能据此估计跨种子方差或长期稳定性。',
              '', '### R6 本地训练后准确率', '',
              '| 模式 | 原生 | 强制 | 强制复跑 | 原生 − 强制（百分点） |', '| --- | ---: | ---: | ---: | ---: |']
    for mode in MODES:
        native, forced, repeat = [100*logs[mode, arm][-1]['post'] for arm in ARMS]
        lines.append(f'| {MODE_NAME[mode]} | {native:.4f}% | {forced:.4f}% | {repeat:.4f}% | {native-forced:+.4f} |')
    deltas = [r['r6_post_left_minus_right_pp'] for r in first if r['left'] == 'native' and r['right'] == 'forced']
    if min(deltas) < 0 < max(deltas):
        lines += ['', '两种模式下，R6 的准确率差方向相反。这组短跑无法支持一种融合路径在精度上稳定占优的结论。']
    repeats = [r for r in first if r['left'] == 'forced']
    if all(r['first_observation'] is None for r in repeats):
        lines += ['', '两种模式下，强制组与各自的一次复跑在记录的训练、评估、簇归属和实测张量节点上均未发现差异。']
    if not any(p['triggered'] for rows in logs.values() for r in rows for p in r['clients'].values()):
        lines += ['', '6 组均无报警。每组 6 轮内，原生路径求解 EMD 0 次，强制路径 240 次。首次下发分叉发生在首次可报警轮 R6 之前。']
    lines += ['', '[首次差异](trace_first.csv) · [张量比较](trace_tensors.csv) · [各宽度](trace_by_width.csv) · '
              '[逐轮指标](trace_rounds.csv) · [算术旁路](trace_control.csv) · [审计](trace_audit.json)', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=HERE/'results')
    parser.add_argument('--out', type=Path, default=HERE/'report')
    args = parser.parse_args()
    print(analyze(args.root, args.out)[0])
