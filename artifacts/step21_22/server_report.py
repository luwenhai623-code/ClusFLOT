"""Step 22 offline audit of paired width, server time and EMD measurements.

Run with Python 3.11+. This file uses only the standard library. It does not
import the training runtime, initialize a GPU, or read model predictions to
choose settings. Every width contrast pairs runs from the same allocation.
"""
from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
IDS = tuple(map(str, range(1, 31)))
T, P, K = 40, 5, 3
LAYERS = dict(har=2, cifar=4)
DATASETS = dict(har='UCI-HAR', cifar='CIFAR-10')
LABEL = dict(clusflot='Full', hybrid='Hybrid', prefix='Prefix', late='Full · R22')
ARMS = dict(har=('clusflot', 'hybrid', 'prefix'), cifar=tuple(LABEL))
WIDTHS = {'all': (0., .25, .5, .75), 'rho<0.75': (0., .25, .5),
          'rho=0': (0.,), 'rho=0.25': (.25,), 'rho=0.50': (.5,), 'rho=0.75': (.75,)}
TIMES = {
    'r1': (1,), 'r6_11_16': (6, 11, 16),
    'r2_20_other': tuple(t for t in range(2, 21) if (t-1) % P),
    'r21': (21,), 'r22': (22,), 'r23_40': tuple(range(23, 41)),
}
EXTRA = {'r21_25': range(21, 26), 'r22_26': range(22, 27), 'r26_31_36': (26, 31, 36),
         'r23_40_other': tuple(t for t in range(23, 41) if (t-1) % P), 'r2_40': range(2, 41)}
assert sorted(x for block in TIMES.values() for x in block) == list(range(1, T+1))


def require(ok, where):
    if not ok:
        raise ValueError('Step 22 server audit: ' + where)


def close(a, b, where):
    require(math.isclose(float(a), float(b), rel_tol=1e-11, abs_tol=1e-12), where)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def save(out, name, rows):
    with (out/f'server_{name}.csv').open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load(root, dataset, rep, arm):
    late = arm == 'late'
    method, variant = ('clusflot', 'late') if late else (arm, 'base')
    tag = f'{dataset}-r{rep}-{method}-{variant}'
    folder = root/tag
    summary = read(folder/'summary.json')
    for filename in ('config.json', 'clients.jsonl', 'rounds.csv'):
        require(digest(folder/filename) == summary['files'][filename], tag+' '+filename)
    config = read(folder/'config.json')
    path = HERE/'locks'/dataset/f'rep{rep}.json'
    lock = read(path)
    onset = 22 if late else 21
    expected = dict(dataset=dataset, rep=rep, arm=method, variant=variant, seed=42+rep, q=1.,
                    evaluation='test', clock='participation', score='composite', center=True,
                    rule_from_r21='direction', rounds=T, local_epochs=3, shared_through_round=20,
                    drift_after=onset-1, lock_sha256=digest(path), device='cuda')
    if dataset == 'har':
        selection = root/'selection'/'selection.json'
        selected = read(selection)['selected']
        expected.update(sar_lambda=selected['prefix' if arm == 'prefix' else 'clusflot'],
                        selection_sha256=digest(selection), alpha=.5, optimizer='adam', lr=.002,
                        batch_size=64, manifest_sha256=lock['manifest_sha256'], scenario='drift')
    else:
        expected.update(sar_lambda=.01, alpha=.7, optimizer='sgd', lr=.01, batch_size=128,
                        initial_model_sha256=lock['initial_model_sha256'], scenario='feature-drift')
    for k in ['pruning_rates','initial_label_offsets','post_shift_label_offsets','shifted_subjects']:
        expected[k] = lock[k]
    for k, v in expected.items():
        require(config[k] == v, tag+' '+k)
    worker = read(HERE/'locks/cifar/worker.json')
    require(config['environment'] == dict(worker['environment'], gpu_uuid_sha256=worker['gpu_uuid_sha256']),
            tag+' environment')
    drift = set(map(str, lock['shifted_subjects']))
    rates = lock['pruning_rates']
    require(Counter(rates.values()) == {0.:8,.25:8,.5:7,.75:7} and len(drift) == 9, tag+' design')
    active = {i for i in IDS if method == 'clusflot' or (method == 'hybrid' and rates[i] == .75)}
    h, n = LAYERS[dataset], len(active)
    lines = (folder/'clients.jsonl').read_bytes().splitlines(keepends=True)
    require(sha256(b''.join(lines[:20])).hexdigest() == config['shared_clients_sha256'], tag+' R1-20')
    with (folder/'rounds.csv').open(encoding='utf8', newline='') as f:
        raw = list(csv.DictReader(f))
    require(len(lines) == len(raw) == T, tag+' round count')
    rounds, r1 = [], {}
    accuracy = {i:[] for i in IDS}
    for t, (line, row) in enumerate(zip(lines, raw, strict=True), 1):
        check = f'{tag} R{t}'
        entry = json.loads(line)
        people = entry['clients']
        require(t == entry['round'] == int(row['round']) and set(people) == set(IDS)
                and int(row['clients']) == 30 and row['after_shift'] == str(t >= onset), check+' roster')
        scheduled = (t-1) % P == 0
        alarms = ot_alarms = calls = 0
        for i, p in people.items():
            flag = p['triggered']
            moving = i in drift
            offsets = lock['initial_label_offsets' if t < onset else 'post_shift_label_offsets']
            require((p['rho'],p['label_offset'],p['shifted'],p['in_shift_group']) ==
                    (rates[i],offsets[i],moving and t >= onset,moving), check+' assignment')
            require(p['participation'] == t and p['first_seen'] == (t == 1)
                    and p['scheduled'] == scheduled and p['ot_active'] == (i in active), check+' clock')
            for k in ('candidate_similarities', 'candidate_residuals'):
                require(set(p[k]) == ({'0','1','2'} if flag else set()), check+' candidates')
            if t == 1:
                r1[i] = p['r1_upload_sha256']
            alarms += flag
            ot_alarms += flag and i in active
            expected_i = h*(K if flag else int(scheduled)) if i in active else 0
            require(expected_i == p['emd_solves'], check+' solver calls client '+i)
            calls += p['emd_solves']
            post = p['post']
            require(0 <= post['correct'] <= post['samples'] and post['samples'] > 0, check+' test count')
            acc = post['correct']/post['samples']
            close(post['accuracy'], acc, check+' client accuracy')
            accuracy[i].append(acc)
        overall = mean(a[-1] for a in accuracy.values())
        shifted = mean(accuracy[i][-1] for i in drift)
        close(row['macro_accuracy'], overall, check+' macro')
        close(row['shift_group_accuracy'], shifted, check+' shift')
        overlap = ot_alarms if scheduled else 0
        theory = h*(n*scheduled + K*ot_alarms - overlap)
        require(theory == calls == int(row['actual_emd']) == int(row['emd_solves']), check+' EMD')
        require(alarms == int(row['triggered']), check+' alerts')
        dispatch, receive = float(row['dispatch_s']), float(row['receive_s'])
        require(min(dispatch, receive) >= 0 and math.isfinite(dispatch+receive), check+' timing')
        close(row['server_s'], dispatch+receive, check+' dispatch + receive')
        rounds.append(dict(round=t, scheduled=scheduled, alarms=alarms, A=ot_alarms, B=overlap,
                           predicted_emd=theory, actual_emd=calls, dispatch_s=dispatch,
                           receive_s=receive, server_s=dispatch+receive,
                           overall_pct=100*overall, shift_pct=100*shifted))
    a, b = [sum(x[k] for x in rounds) for k in ('A','B')]
    actual = sum(x['actual_emd'] for x in rounds)
    theory = h*(n*math.ceil(T/P) + K*a - b)
    require(actual == theory == summary['actual_emd'], tag+' EMD total')
    close(summary['server_mean_s'], mean(x['server_s'] for x in rounds), tag+' timing total')
    close(summary['accuracy'], rounds[-1]['overall_pct']/100, tag+' Post')
    close(summary['mean_post_21_40'], mean(x['overall_pct'] for x in rounds[20:])/100, tag+' mean Post')
    return dict(dataset=dataset, rep=rep, arm=arm, onset=onset, config=config, accuracy=accuracy, drift=drift,
                rates=rates, r1=r1, rounds=rounds, raw_prefix=raw[:20], summary_sha256=digest(folder/'summary.json'),
                counters=dict(H=h, N=n, T=T, P=P, K=K, alarms_all=sum(x['alarms'] for x in rounds),
                              A=a, B=b, refresh_emd=h*n*math.ceil(T/P), extra_emd=h*(K*a-b),
                              predicted_emd=theory, actual_emd=actual, error=actual-theory))


def identity(cell):
    return {k: cell[k] for k in ('dataset','rep','arm','onset')}


def check_pair(cell, ref):
    for field in ('rep','dataset','drift','rates'):
        require(cell[field] == ref[field], 'pair '+field)
    fields = ['lock_sha256','initial_model_sha256','environment','files','runner_sha256',
              'local_epochs','optimizer','lr','batch_size','alpha','selection_sha256']
    if cell['arm'] == 'late':
        fields.extend(['r20_state_sha256','shared_clients_sha256'])
        require(cell['raw_prefix'] == ref['raw_prefix'], 'late timing fork')
    for field in fields:
        require(cell['config'][field] == ref['config'][field], 'pair '+field)
    if cell['config']['sar_lambda'] == ref['config']['sar_lambda']:
        require(cell['r1'] == ref['r1'], 'unmatched R1 upload')


def widths(cell, ref):
    for group in ('all','shift','control'):
        for tier, chosen in WIDTHS.items():
            ids = [i for i in IDS if cell['rates'][i] in chosen and
                   (group == 'all' or (i in cell['drift']) == (group == 'shift'))]
            stats = dict(**identity(cell), group=group, width=tier, clients=len(ids),
                         client_ids=' '.join(ids))
            for key, start in [('r40',40),('r21_40',21),('r22_40',22),('r21_25',21),('r22_26',22)]:
                stop = 25 if key == 'r21_25' else 26 if key == 'r22_26' else 40
                def value(run):
                    if not ids:
                        return None
                    return 100*mean(mean(run['accuracy'][i][start-1:stop]) for i in ids)
                x, y = value(cell), value(ref)
                stats[key+'_pct'] = x
                stats[key+'_full_pct'] = y
                stats[key+'_minus_full_pp'] = x-y if ids else None
            yield stats


def times(rows):
    values = [x['server_s'] for x in rows]
    ordered = sorted(values)
    p = (len(values)-1)*.95
    low = math.floor(p)
    q = ordered[low]+(p-low)*(ordered[math.ceil(p)]-ordered[low])
    return dict(mean_s=mean(values), dispatch_mean_s=mean(x['dispatch_s'] for x in rows),
                receive_mean_s=mean(x['receive_s'] for x in rows), peak_s=max(values), p95_s=q,
                peak_round=rows[values.index(max(values))]['round'])


def saving(x, y):
    return 100*(1-x/y) if y else None


def system(cell, ref):
    stats = times(cell['rounds'])
    base = times(ref['rounds'])
    e, e0 = cell['counters']['actual_emd'], ref['counters']['actual_emd']
    return dict(**identity(cell), sar_lambda=cell['config']['sar_lambda'], **cell['counters'], **stats,
                full_emd=e0, saved_emd=e0-e, saved_emd_pct=saving(e, e0),
                saved_time_pct=saving(stats['mean_s'], base['mean_s']),
                saved_peak_pct=saving(stats['peak_s'], base['peak_s']),
                speedup=base['mean_s']/stats['mean_s'])


def periods(cell, ref):
    for name, indices in {**TIMES, **EXTRA}.items():
        records, baseline = [[run['rounds'][t-1] for t in indices] for run in (cell, ref)]
        current, full = times(records), times(baseline)
        yield dict(**identity(cell), period=name, partition=name in TIMES, n_rounds=len(records),
                   **current, actual_emd=sum(x['actual_emd'] for x in records),
                   alarms=sum(x['alarms'] for x in records), A=sum(x['A'] for x in records),
                   B=sum(x['B'] for x in records), full_mean_s=full['mean_s'],
                   mean_minus_full_s=current['mean_s']-full['mean_s'],
                   saved_time_pct=saving(current['mean_s'], full['mean_s']))


def summary(rows, keys, fields):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    result = []
    for group, members in groups.items():
        require([m['rep'] for m in members] == [0,1,2], 'paired reps')
        for f in fields:
            values = [m[f] for m in members]
            used = [x for x in values if x is not None]
            result.append(dict(zip(keys,group), metric=f, **{f'rep{r}':v for r,v in enumerate(values)},
                               n=len(used), mean=mean(used) if used else None,
                               std=stdev(used) if len(used)>1 else None,
                               minimum=min(used,default=None),maximum=max(used,default=None)))
    return result


def event(cell, ref):
    onset = cell['onset']
    row = cell['rounds'][onset-1]
    current = cell['rounds'][onset-1:onset+4]
    baseline = ref['rounds'][20:25]
    def comparison(group):
        x = mean(r[group+'_pct'] for r in current)
        y = mean(r[group+'_pct'] for r in baseline)
        return {group+'_first5_pct':x,group+'_full_first5_pct':y,group+'_first5_minus_full_pp':x-y}
    return dict(**identity(cell), **row, **comparison('shift'), **comparison('overall'),
                first5_mean_s=times(current)['mean_s'], first5_peak_s=times(current)['peak_s'],
                first5_p95_s=times(current)['p95_s'], first5_emd=sum(r['actual_emd'] for r in current),
                onset_minus_full_onset_s=row['server_s']-baseline[0]['server_s'],
                onset_minus_full_onset_emd=row['actual_emd']-baseline[0]['actual_emd'])


def plot(out, dataset, cells):
    """Small multiples on one linear scale. No smoothing or overlapping series."""
    from html import escape
    names = ARMS[dataset]
    scale = max(x['server_s'] for c in cells if c['dataset']==dataset for x in c['rounds'])
    base = 10**math.floor(math.log10(scale))
    top = math.ceil(2*scale/base)*base/2
    w, h = 1460, 190+len(names)*202
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-labelledby="title info">',
           f'<title id="title">{DATASETS[dataset]} · Server time by round</title>',
           '<desc id="info">Each row is a protocol. The first three columns show independent paired designs. '
           'The fourth column is the mean at each round. Orange indicates drift onset, gray dashed lines mark scheduled refresh rounds.</desc>',
           '<rect width="100%" height="100%" fill="#ffffff"/>',
           '<g font-family="Arial, Helvetica, sans-serif" font-variant-numeric="tabular-nums">']
    ink, grey = '#172f45', '#466277'
    def text(x, y, value, size=14, weight=400, color=ink, align='start'):
        svg.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{align}">{escape(str(value))}</text>')
    def segment(x,y,u,v,color,stroke=1,dash=''):
        extra = f' stroke-dasharray="{dash}"' if dash else ''
        svg.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{u:.2f}" y2="{v:.2f}" stroke="{color}" stroke-width="{stroke}"{extra}/>')
    text(25,38,DATASETS[dataset]+'    /    Server time per round',27,700)
    text(26,68,'Seconds   ·   Dispatch + receive    /    30 clients, full participation    /    Common vertical scale',16,400,grey)
    segment(1000,62,1036,62,'#7e93a8',2,'5 4')
    text(1044,68,'Refresh schedule',15,400,grey)
    segment(1220,62,1255,62,'#cb5313',3)
    text(1264,68,'Drift onset',15,400,grey)
    segment(26,87,w-28,87,'#aabac8')
    svg.append(f'<rect x="1114" y="98" width="328" height="{h-158}" rx="10" fill="#f0f5f9"/>')
    for col, name in enumerate(('rep0','rep1','rep2','Mean of three')):
        text(304+col*326,124,name,18,700,ink,'middle')
    colors = {'clusflot':'#164e84', 'hybrid':'#007459', 'prefix':'#82539a', 'late':'#924321'}
    for j, arm in enumerate(names):
        y = 149+j*202
        protocol = [c for c in cells if c['dataset']==dataset and c['arm']==arm]
        onset = protocol[0]['onset']
        curves = [[x['server_s'] for x in c['rounds']] for c in protocol]
        curves.append([mean(s) for s in zip(*curves,strict=True)])
        color = colors[arm]
        text(26,y+55,'Full' if arm=='late' else LABEL[arm],20,700,color)
        text(26,y+78,f'Drift R{onset}',14,400,grey)
        if j:
            segment(24,y-14,w-25,y-14,'#e0e7ee')
        for col, series in enumerate(curves):
            left = 173+col*326
            x = lambda t: left+262*(t-1)/39
            v = lambda s: y+131-126*s/top
            for tick in (0,top/2,top):
                segment(x(1),v(tick),x(40),v(tick),'#ccdae5')
                text(left-10,v(tick)+5,f'{tick:.4g}',13,400,grey,'end')
            for t in range(1, 41, 5):
                segment(x(t),v(top),x(t),v(0),'#95a9ba',1,'3 4')
            segment(x(onset),v(top),x(onset),v(0),'#dc6729',1.8)
            points = ' '.join(f'{x(t):.2f},{v(s):.2f}' for t,s in enumerate(series,1))
            svg.append(f'<polyline points="{points}" stroke="{color}" stroke-width="2.35" fill="none" stroke-linejoin="round" stroke-linecap="round"/>')
            svg.append(f'<circle cx="{x(onset):.2f}" cy="{v(series[onset-1]):.2f}" r="4.2" stroke="#ffffff" stroke-width="1" fill="#cb5313"/>')
            for t in (1,10,20,30,40):
                text(x(t),y+152,str(t),13,400,grey,'middle')
            text(left,y+176,f'Mean {mean(series):.4f} s',13,700 if col==3 else 400,grey)
            text(x(40),y+176,f'Max {max(series):.4f} s',13,700 if col==3 else 400,grey,'end')
    text(26,h-20,'Round 1–40    /    Prefix has no OT calls. Gray lines mark the common calendar, not measured EMD activity.',15,400,grey)
    text(w-25,h-20,'Mean panel reports the maximum of the mean curve.',14,400,grey,'end')
    svg.extend(['</g>','</svg>',''])
    content = '\n'.join(svg)
    (out/f'server_timing_{dataset}.svg').write_text(content,encoding='utf8')


def render(systems, tiers, windows, events):
    def select(rows, dataset, arm, **kw):
        return [x for x in rows if x['dataset']==dataset and x['arm']==arm and
                all(x[k]==v for k,v in kw.items())]
    def avg(items, key):
        return mean(x[key] for x in items)
    def col(rows, metric, *, sign=False):
        values = [x[metric] for x in rows if x[metric] is not None]
        if not values:
            return '—'
        extra = f' (n={len(values)})' if len(values) != 3 else ''
        return (f'{mean(values):+.2f}' if sign else f'{mean(values):.2f}') + extra
    md = ['## Step 22　窄端 OT 与服务端耗时', '',
          'Full 对全部 30 人使用 OT，Hybrid 只对 7 名 ρ=0.75 的客户端使用 OT，Prefix 全部使用固定前缀。'
          'Hybrid 与 Full 共用 SAR 强度。HAR 的 Prefix 使用独立验证选出的强度。'
          '表中先在同一重复内对客户端等权平均，再对三次重复等权汇总。差值均以同一重复的 Full 为参照。',
          '', '### 各宽度的 Post 准确率', '',
          '每格按 R40 / R21–40 排列。Full 行给准确率（%），其余行给方法减 Full 的配对差（百分点）。',
          '', '| 数据 | 指标 | 全体 | ρ=0 | ρ=0.25 | ρ=0.50 | 前三档合计 | ρ=0.75 |',
          '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    def cells(ds, arm, group, tier):
        rows = select(tiers,ds,arm,group=group,width=tier)
        delta = arm != 'clusflot'
        return ' / '.join(col(rows,t+('_minus_full_pp' if delta else '_pct'),sign=delta)
                          for t in ('r40','r21_40'))
    for ds in DATASETS:
        for arm in ARMS['har']:
            values = [cells(ds,arm,'all',w) for w in ('all','rho=0','rho=0.25','rho=0.50','rho<0.75','rho=0.75')]
            md.append('| '+' | '.join([DATASETS[ds],LABEL[arm]+(' Δ' if arm!='clusflot' else ''),*values])+' |')
    md += ['', '前三档合计按 23 人等权。全体与各档细分、漂移和对照子集、逐重复差值及样本标准差见'
           ' [分层明细](server_widths.csv) 与 [配对汇总](server_width_summary.csv)。',
           '', '| 漂移子集 | 窄端人数 rep0 / 1 / 2 | Full 窄端（%） | Hybrid 窄端 Δ | Prefix 窄端 Δ | Hybrid 前三档 Δ |',
           '| --- | --- | ---: | ---: | ---: | ---: |']
    for ds in DATASETS:
        counts = select(tiers,ds,'clusflot',group='shift',width='rho=0.75')
        values = [cells(ds,arm,'shift','rho=0.75') for arm in ARMS['har']]
        values.append(cells(ds,'hybrid','shift','rho<0.75'))
        md.append('| '+ ' | '.join([DATASETS[ds],' / '.join(str(x['clients']) for x in counts),*values])+' |')
    md += ['', '遇到该档无漂移者时保留空值，汇总仅纳入非空的配对重复。括号 n 表示有效重复数。窄端漂移者人数有限，差值宜作描述性结果。',
           '', '### 求解次数与墙钟时间', '',
           '逐人核对每轮记录与实际 `ot.emd` 调用计数。40 轮总数为 `H × (N × ⌈T/P⌉ + K × A − B)`。'
           'H 为卷积层数（HAR 2、CIFAR-10 4），N 为启用 OT 的人数，T=40、P=5、K=3。'
           'A 仅计启用 OT 的客户端报警，B 是其中恰逢刷新轮的报警。该轮已计算源簇匹配，故每个重合事件扣除一次逐层匹配。'
           '21 组实测与公式全数吻合。', '',
           '| 数据 | 方法 | EMD 总数 rep0 / 1 / 2 | EMD 节省 | 服务端均时（秒） | 每次峰值的均值（秒） | 均时节省 |',
           '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for ds in DATASETS:
        for arm in ARMS[ds]:
            rows = select(systems,ds,arm)
            counts = ' / '.join(str(x['actual_emd']) for x in rows)
            emd = '—' if arm=='clusflot' else f"{avg(rows,'saved_emd_pct'):.2f}%"
            sec = '—' if arm=='clusflot' else f"{avg(rows,'saved_time_pct'):.2f}%"
            md.append(f"| {DATASETS[ds]} | {LABEL[arm]} | {counts} | {emd} | {avg(rows,'mean_s'):.4f} | {avg(rows,'peak_s'):.4f} | {sec} |")
    md += ['', '服务端耗时为 dispatch + receive，包含 R1，排除本地训练。节省率按每次配对的 1 − 方法值 / Full 值计算后取均值，负值表示增加。'
           '峰值先在每次运行的 40 轮内求最大值，再求三次平均。图中均值列展示逐轮均值，其峰值采用另一种汇总顺序。',
           '', '| 数据 | 方法 | R1 | R6、11、16 | R2–20 其余轮 | R21 | R22 | R23–40 |',
           '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for ds in DATASETS:
        for arm in ARMS[ds]:
            row = [f"{avg(select(windows,ds,arm,period=key),'mean_s'):.4f}" for key in TIMES]
            md.append('| '+' | '.join([DATASETS[ds],LABEL[arm],*row])+' |')
    md += ['', '上表单位为秒。R6、11、16 是计划刷新轮。R2–20 其余 16 轮中仍可能因报警重新求解。R23–40 含 R26、31、36 三个计划刷新轮。'
           'Prefix 使用相同轮次分组，全程无 OT。', '',
           '![UCI-HAR 逐轮服务端耗时，按方法与重复分面](server_timing_har.svg)', '',
           '![CIFAR-10 逐轮服务端耗时，含错开漂移](server_timing_cifar.svg)', '',
           '### CIFAR-10 漂移与计划刷新错开一轮', '',
           'R21 漂移与 R22 漂移从同一 R20 检查点分叉。三次配对的 R1–20 逐人记录和耗时均已核对，合并计算物理工作量时这段只计一次。'
           'R21 是计划刷新轮，R22 按需刷新。对齐至各自漂移起点后，前五轮分别为 R21–25 与 R22–26。',
           '', '| 漂移起点 | 首轮 EMD rep0 / 1 / 2 | 首轮秒数 | 首五轮均时 | 首五轮峰值 | 首五轮漂移组 Post | R40 漂移组 Post |',
           '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for arm in ('clusflot','late'):
        group = select(events,'cifar',arm)
        counts = ' / '.join(str(x['actual_emd']) for x in group)
        r40 = select(tiers,'cifar',arm,group='shift',width='all')
        md.append(f"| R{group[0]['onset']} | {counts} | {avg(group,'server_s'):.4f} | {avg(group,'first5_mean_s'):.4f} | "
                  f"{avg(group,'first5_peak_s'):.4f} | {avg(group,'shift_first5_pct'):.2f}% | {avg(r40,'r40_pct'):.2f}% |")
    md += ['', 'R22–26 包含下一次计划刷新 R26。错开一轮同时改变模型状态和剩余恢复轮数，不能将精度差完全归因于是否恰逢刷新。'
           ' [求解对账](server_system.csv) · [时段明细](server_periods.csv) · [事件窗口](server_onsets.csv) · '
           '[实际轮次](server_rounds.csv) · [审计](server_audit.json)', '']
    return '\n'.join(md)


def analyze(root: Path, out: Path):
    root, out = Path(root), Path(out)
    tiers, systems, windows, events, curves, cells = [], [], [], [], [], []
    evidence = {}
    for ds in DATASETS:
        for rep in range(3):
            for arm in ARMS[ds]:
                cell = load(root,ds,rep,arm)
                if arm == 'clusflot':
                    ref = cell
                check_pair(cell,ref)
                cells.append(cell)
                tiers.extend(widths(cell,ref))
                systems.append(system(cell,ref))
                windows.extend(periods(cell,ref))
                events.append(event(cell,ref))
                curves.extend(dict(**identity(cell), **r) for r in cell['rounds'])
                evidence[f'{ds}-r{rep}-{arm}'] = dict(
                    summary_sha256=cell['summary_sha256'], **cell['counters'],
                    shared_clients_sha256=cell['config']['shared_clients_sha256'],
                    r1_upload_matches_full=cell['r1']==ref['r1'])
    require(len(systems)==21 and len(curves)==840, 'coverage')
    tier_stats = summary(tiers,['dataset','arm','group','width'],
                         [k for k in tiers[0] if k.endswith(('_pct','_pp'))])
    time_stats = summary(systems,['dataset','arm'],['actual_emd','A','B','mean_s','dispatch_mean_s',
                         'receive_mean_s','peak_s','p95_s','speedup','saved_emd','saved_emd_pct',
                         'saved_time_pct','saved_peak_pct'])
    phase_stats = summary(windows,['dataset','arm','period'],['actual_emd','mean_s','peak_s','p95_s',
                          'mean_minus_full_s','saved_time_pct'])
    onset_stats = summary(events,['dataset','arm'],['actual_emd','A','B','server_s','shift_first5_pct',
                          'shift_first5_minus_full_pp','overall_first5_pct','first5_mean_s','first5_peak_s',
                          'first5_p95_s','first5_emd','onset_minus_full_onset_s','onset_minus_full_onset_emd'])
    audit = dict(passed=True, runs=len(cells), logical_rounds=len(curves), shared_prefix_rounds=60,
                 distinct_rounds=len(curves)-60, clients_per_round=30, solver_formula='H * (N * ceil(T/P) + K*A - B)',
                 A='alarm events among clients using OT', B='A events on scheduled rounds',
                 repeats=3, stdev='sample, ddof=1', p95='linear interpolation at 0.95*(n-1)',
                 main_phases={k:list(v) for k,v in TIMES.items()}, all_solver_errors_zero=True,
                 paired_at_r20_for_late=True, cells=evidence)
    out.mkdir(parents=True,exist_ok=True)
    for name, rows in [('widths',tiers),('width_summary',tier_stats),('system',systems),
                       ('system_summary',time_stats),('periods',windows),('period_summary',phase_stats),
                       ('onsets',events),('onset_summary',onset_stats),('rounds',curves)]:
        save(out,name,rows)
    for ds in DATASETS:
        plot(out,ds,cells)
    text = render(systems,tiers,windows,events)
    (out/'server_report.md').write_text(text,encoding='utf8')
    (out/'server_audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n',encoding='utf8')
    return text,audit


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=HERE/'results')
    parser.add_argument('--out',type=Path,default=HERE/'tables')
    opts=parser.parse_args()
    print(analyze(opts.root,opts.out)[0])
