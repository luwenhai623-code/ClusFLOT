"""Step 21B. Audit routing and detector decisions from training signals only.

Domains are used to score frozen assignments and injected events. No client test
statistics are read. Threshold replay fixes each actual training trajectory,
alarm history and eligibility. Its outcomes do not estimate counterfactual
updates, resets, future eligibility or model accuracy.
"""
import csv
import hashlib
import json
from collections import Counter
from itertools import permutations
from math import isclose, isfinite, nextafter, inf
from pathlib import Path
from statistics import mean, pstdev


IDS = tuple(str(i) for i in range(1, 31))
METHODS = ('clusflot', 'prefix')
ROUTES = ('base', 'min', 'stay')
SCORES = ('base', 'direction', 'residual')
DS = ('har', 'cifar')
NAMES = {'clusflot': 'Unified', 'prefix': 'Prefix', 'base': '复合',
         'direction': '方向', 'residual': '残差', 'har': 'HAR', 'cifar': 'CIFAR-10'}
PERIODS = {'r1_40': (1, 40, None), 'before': (1, 20, None), 'before_control': (1, 20, False),
           'before_shift': (1, 20, True), 'r21_shift': (21, 21, True),
           'r21_control': (21, 21, False), 'after_control': (21, 40, False),
           'after_shift': (21, 40, True), 'after': (21, 40, None)}
WIDTHS = ('all', 'rho=0', 'rho>0')


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _ratio(a, b):
    return a/b if b else None


def _csv(path, rows):
    with path.open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _mapping(people):
    """Exhaustive assignment, ties and weak modes treated as in Step 19."""
    table = [[sum(p['dst'] == c and p['domain'] == d for p in people.values())
              for d in range(3)] for c in range(3)]
    scores = {m: sum(table[c][m[c]] for c in range(3)) for m in permutations(range(3))}
    best = max(scores.values())
    optima = [m for m in scores if scores[m] == best]
    targets = [optima[0].index(d) for d in range(3)]
    candidates = [sorted({m.index(d) for m in optima}) for d in range(3)]
    ambiguous = []
    for d, c in enumerate(targets):
        row = table[c]
        modes = [j for j, n in enumerate(row) if n == max(row)]
        ambiguous.append(len(candidates[d]) > 1 or modes != [d])
    return dict(source_round=20, counts_cluster_by_domain=table, matched=best, optimal_count=len(optima),
                target_by_domain=targets, candidates_by_domain=candidates, ambiguous_by_domain=ambiguous)


def _check_destination(p, rule, alarm, t, where):
    src, dst = p['source_cluster'], p['cluster']
    _require(dst in (0, 1, 2) and p['migrated'] is (t > 1 and src != dst), where+' move')
    if not alarm:
        _require(t == 1 or src == dst, where+' unsignalled move')
        return
    if rule == 'stay':
        _require(src == dst, where+' stay')
        return
    choose, field = ((max, 'candidate_similarities') if rule == 'direction'
                     else (min, 'candidate_residuals'))
    scores = p[field]
    _require(set(scores) == {'0', '1', '2'} and all(map(isfinite, scores.values())), where+' candidates')
    order = [str(src)] + sorted(set(scores) - {str(src)})
    _require(choose(order, key=scores.get) == str(dst), where+' destination')


def _read(folder, var):
    cfg = json.loads((folder/'config.json').read_bytes())
    drift = set(map(str, cfg['shifted_subjects']))
    old = cfg['initial_label_offsets']
    new = cfg['post_shift_label_offsets']
    rates = cfg['pruning_rates']
    _require(Counter(old.values()) == {0: 10, 1: 10, 2: 10} and
             Counter(old[i] for i in drift) == {0: 3, 1: 3, 2: 3} and
             {i for i in IDS if old[i] != new[i]} == drift, folder.name+' drift')
    _require(Counter(rates.values()) == {0.: 8, .25: 8, .5: 7, .75: 7}, folder.name+' widths')
    rows = {}
    history = {i: [] for i in IDS}
    last = dict.fromkeys(IDS)
    kind = var if var in ('direction', 'residual') else 'composite'
    with (folder/'clients.jsonl').open(encoding='utf8') as f:
        for t, line in enumerate(f, 1):
            log = json.loads(line)
            people = log['clients']
            _require(log['round'] == t and set(people) == set(IDS), folder.name+' participants')
            if t == 21 and 'r21_inputs_sha256' in cfg:
                fields = ('r21_upload_sha256', 'triggered', 'threshold', 'cost', 'direction_cosine',
                          'source_cluster', 'candidate_similarities', 'candidate_residuals')
                frozen = {i: [p[k] for k in fields] for i, p in people.items()}
                raw = (json.dumps(frozen, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()
                _require(hashlib.sha256(raw).hexdigest() == cfg['r21_inputs_sha256'],
                         folder.name+' R21 signal digest')
            rows[t] = {}
            for i in IDS:
                p = people[i]
                where = f'{folder.name} R{t} client {i}'
                shifted = i in drift
                domain = (old if t <= 20 else new)[i]
                _require((p['rho'], p['label_offset'], p['in_shift_group'], p['shifted']) ==
                         (rates[i], domain, shifted, shifted and t >= 21), where+' cohort')
                _require(p['source_cluster'] == (0 if t == 1 else rows[t-1][i]['dst']), where+' state')
                cost, dist, cosine = p['cost'], p['transport_cost'], p['direction_cosine']
                expected = {'direction': 1.-cosine, 'residual': dist, 'composite': .5*(dist+1.-cosine)}[kind]
                _require(isfinite(cost) and isclose(cost, expected, abs_tol=1e-12)
                         and p.get('score_kind', kind) == kind, where+' score')
                previous = history[i]
                threshold, z = p['threshold'], None
                if len(previous) == 5:
                    mu = mean(previous)
                    scale = max(pstdev(previous), .08*mu, 1e-6)
                    _require(threshold is not None and isclose(threshold, mu+2*scale, rel_tol=1e-12, abs_tol=1e-12),
                             where+' threshold')
                    z = (cost-mu)/scale
                else:
                    _require(threshold is None, where+' incomplete window')
                age = 3 if last[i] is None else t-last[i]-1
                eligible = threshold is not None and age >= 3
                alarm = eligible and cost > threshold
                _require(p['migration_age'] == age and p.get('eligible', eligible) is eligible
                         and p['triggered'] is alarm, where+' alarm')
                rule = var if var in ('min', 'stay') and t > 20 else 'direction'
                _check_destination(p, rule, alarm, t, where)
                if alarm:
                    last[i] = t
                    history[i] = []
                else:
                    history[i] = (previous+[cost])[-5:]
                rows[t][i] = dict(round=t, client=int(i), shift=shifted, domain=domain, rho=rates[i],
                                  src=p['source_cluster'], dst=p['cluster'], eligible=eligible, alarm=alarm,
                                  cost=cost, threshold=threshold, z=z, residual=dist, cosine=cosine,
                                  upload_sha256=p.get(f'r{t}_upload_sha256'),
                                  fresh_cosines=json.dumps(p.get('candidate_similarities'), sort_keys=True),
                                  fresh_residuals=json.dumps(p.get('candidate_residuals'), sort_keys=True))
    _require(len(rows) == 40, folder.name+' incomplete')
    return rows


def _shared(reference, candidate, key):
    """The R21 decision is allowed to differ, the inputs to that decision are not."""
    for t in range(1, 22):
        for i, p in reference[t].items():
            q = candidate[t][i]
            for k in p:
                if t == 21 and k == 'dst':
                    continue
                _require(p[k] == q[k], f'{key} shared R{t} client {i} {k}')


def _track(rows, mapping, i):
    p = rows[21][i]
    d = p['domain']
    target = mapping['target_by_domain'][d]
    ambiguous = mapping['ambiguous_by_domain'][d]
    path = [rows[t][i]['dst'] for t in range(20, 41)]
    alarms = [t for t in range(21, 41) if rows[t][i]['alarm']]
    arrivals = [t for t in range(21, 41) if rows[t][i]['src'] != target and rows[t][i]['dst'] == target]
    exits = [t for t in range(21, 41) if rows[t][i]['src'] == target and rows[t][i]['dst'] != target]
    need = p['src'] != target
    reached = p['dst'] == target
    return dict(client=int(i), shift=p['shift'], rho=p['rho'], domain_after=d, target=target,
                ambiguous=ambiguous, r20_cluster=path[0], r21_cluster=path[1], r40_cluster=path[-1],
                eligible=p['eligible'], alarm=p['alarm'], need=need,
                r21_fresh_cosines=p['fresh_cosines'], r21_fresh_residuals=p['fresh_residuals'],
                arrived=need and reached, departed=not need and not reached,
                wrong_move=need and not reached and p['src'] != p['dst'],
                wrong_stay=need and p['alarm'] and p['src'] == p['dst'],
                missed=need and not p['alarm'], r40_target=path[-1] == target,
                first_arrival=arrivals[0] if arrivals else None,
                r21_40_arrivals=len(arrivals), r21_40_exits=len(exits),
                r21_40_alarms=len(alarms), r21_40_target_rounds=path[1:].count(target),
                r20_40_path=' '.join(map(str, path)), r21_40_alarm_rounds=' '.join(map(str, alarms)))


def _summary(group):
    def count(key):
        return sum(p[key] for p in group)
    n = len(group)
    need, alerts = count('need'), count('alarm')
    attempted = sum(p['need'] and p['alarm'] for p in group)
    _require(need == sum(count(k) for k in ('arrived', 'wrong_move', 'wrong_stay', 'missed')),
             'R21 outcome partition')
    return dict(n=n, ambiguous=count('ambiguous'), eligible=count('eligible'), alarms=alerts,
                need=need, need_alarm=attempted, arrived=count('arrived'), already=n-need,
                already_alarm=alerts-attempted, departed=count('departed'),
                arrival_rate=_ratio(count('arrived'), need),
                conditional_arrival_rate=_ratio(count('arrived'), attempted),
                departure_rate=_ratio(count('departed'), n-need),
                conditional_departure_rate=_ratio(count('departed'), alerts-attempted),
                wrong_move=count('wrong_move'), wrong_stay=count('wrong_stay'), missed=count('missed'),
                r21_40_arrivals=count('r21_40_arrivals'), r21_40_exits=count('r21_40_exits'),
                r21_40_unique_arrivals=sum(p['r21_40_arrivals'] > 0 for p in group),
                r21_40_unique_exits=sum(p['r21_40_exits'] > 0 for p in group),
                r40_target=count('r40_target'))


def _point(zs, budget):
    """Highest nonnegative binary64 threshold at the closest attainable count.

    Only eligible, injected, R21 scores are used. A block of equal z values
    stays intact. At equal miss distances prefer fewer hits. For zero hits
    use the largest observed z (or zero) as a finite endpoint.
    """
    attainable = [(0, max([0.] + list(zs)))]
    n = 0
    for z, size in sorted(Counter(zs).items(), reverse=True):
        if z <= 0:
            break
        n += size
        attainable.append((n, nextafter(z, -inf)))
    hits, k = min(attainable, key=lambda x: (abs(x[0]-budget), x[0]))
    _require(hits == sum(z > k for z in zs), 'threshold count')
    return k, hits


def _width(p, w):
    return w == 'all' or ((p['rho'] == 0) == (w == 'rho=0'))


def _period(rows, name, k):
    start, end, shift = PERIODS[name]
    result = []
    for i in IDS:
        p = rows[21][i]
        if shift is not None and p['shift'] != shift:
            continue
        events = [rows[t][i] for t in range(start, end+1) if rows[t][i]['eligible']]
        flags = [e['round'] for e in events if (e['alarm'] if k is None else e['z'] > k)]
        result.append(dict(client=int(i), shift=p['shift'], rho=p['rho'], eligible=len(events),
                           alarms=len(flags), alarm_rounds=' '.join(map(str, flags))))
    return result


def _alarms(group):
    n = len(group)
    active = sum(p['eligible'] > 0 for p in group)
    people = sum(p['alarms'] > 0 for p in group)
    den = sum(p['eligible'] for p in group)
    hits = sum(p['alarms'] for p in group)
    return dict(n=n, eligible_people=active, alarm_people=people, eligible=den, alarms=hits,
                event_rate=_ratio(hits, den), person_rate=_ratio(people, active),
                alarms_per_client=_ratio(hits, n), alarms_per_eligible=_ratio(hits, active),
                alarms_per_alerted=_ratio(hits, people))


def _detectors(series):
    summaries, clients, points, scores = [], [], [], []
    for ds in DS:
        budget = sum(p['alarm'] for p in series[ds, 0, 'clusflot', 'base'][21].values() if p['shift'])
        for var in SCORES:
            data = series[ds, 0, 'clusflot', var]
            zs = [p['z'] for p in data[21].values() if p['shift'] and p['eligible']]
            k, achieved = _point(zs, budget)
            meta = dict(dataset=ds, rep=0, method='clusflot', score=var)
            for row in data.values():
                for p in row.values():
                    scores.append(dict(**meta, **p, matched_all_alarm=p['eligible'] and p['z'] > k))
            for mode in ('default', 'matched_ref', 'matched_all'):
                threshold = None if mode == 'default' or (mode == 'matched_ref' and var == 'base') else k
                spec = dict(**meta, mode=mode, kappa=2. if threshold is None else threshold)
                sections = {}
                for period in PERIODS:
                    persons = _period(data, period, threshold)
                    clients.extend(dict(**spec, period=period, **p) for p in persons)
                    for w in WIDTHS:
                        group = _alarms([p for p in persons if _width(p, w)])
                        summaries.append(dict(**spec, period=period, width=w, **group))
                        sections[period, w] = group
                r21 = sections['r21_shift', 'all']
                if threshold is not None:
                    _require(r21['alarms'] == achieved, 'injection budget')
                point = dict(**spec, budget=budget, achieved=r21['alarms'], matched=budget == r21['alarms'],
                             r21_n=r21['n'], r21_eligible=r21['eligible'], tpr=_ratio(r21['alarms'], r21['n']))
                for period in ('before', 'after_control'):
                    for key in ('alarms', 'eligible', 'event_rate', 'alarm_people', 'alarms_per_client'):
                        point[period+'_'+key] = sections[period, 'all'][key]
                points.append(point)
    return summaries, clients, points, scores


def _common_points(series):
    """Exact common hit counts for nonnegative z thresholds; eligibility remains frozen."""
    exact, text, budget_by_ds = [], [], {}
    text += ['### 相同首轮命中数下的比较', '',
             '三种分数分别取非负门限，在不拆开并列的前提下，枚举三者共同可达的首轮命中数。'
             '表中报告最高共同命中数，完整曲线见[逐档匹配](detector_common.csv)。'
             '该比较仅改变离线读出，保留每种训练轨迹原来的合格机会。两阶段合计误报率按机会数合并。'
             'κ 显示值经过舍入，复核严格不等式请用 CSV 中的完整精度。', '',
             '| 数据 | 分数 | κ | 检出 | 前期误报 | 后期对照误报 | 合计 | ρ=0 | ρ>0 | 40 轮人均报警 |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for ds in DS:
        pts = {}
        for var in SCORES:
            group = series[ds,0,'clusflot',var][21]
            zs = [p['z'] for p in group.values() if p['shift'] and p['eligible']]
            pts[var] = {n:k for b in range(10) for k,n in [_point(zs,b)]}
        levels = sorted(set.intersection(*(set(p) for p in pts.values())))
        budget_by_ds[ds] = levels
        for n in levels:
            for var in SCORES:
                k = pts[var][n]
                ss = series[ds,0,'clusflot',var]
                _require(sum(p['alarms'] for p in _period(ss,'r21_shift',k)) == n, 'matched threshold')
                def fraction(u,v):
                    return f'{u}/{v} ({100*u/v:.2f}%)' if v else '—'
                bywidth = {}
                for w in WIDTHS:
                    def stats(period):
                        return _alarms([p for p in _period(ss,period,k) if _width(p,w)])
                    a,b,c = [stats(z) for z in ('before','after_control','r1_40')]
                    fp, den = a['alarms']+b['alarms'],a['eligible']+b['eligible']
                    bywidth[w] = fraction(fp,den)
                    exact.append(dict(dataset=ds,rep=0,score=var,kappa=k,r21_hits_all_widths=n,
                        r21_tpr=n/9,max_common=n==levels[-1],width=w,
                        pre_alarms=a['alarms'],pre_eligible=a['eligible'],post_control_alarms=b['alarms'],
                        post_control_eligible=b['eligible'],false_positives=fp,eligible=den,fpr=_ratio(fp,den),
                        all_alarms=c['alarms'],alarms_per_client=c['alarms_per_client']))
                    if w=='all':
                        pre=fraction(a['alarms'],a['eligible'])
                        post=fraction(b['alarms'],b['eligible'])
                        avg=c['alarms_per_client']
                if n==levels[-1]:
                    text.append('| '+' | '.join([NAMES[ds],NAMES[var],f'{k:.7g}',f'{n}/9',pre,post,
                           *(bywidth[w] for w in WIDTHS),f'{avg:.2f}'])+' |')
    return exact,'\n'.join(text),budget_by_ds

def _md(route, detectors, points):
    lines = ['## Step 21B · 目标簇去向与报警预算', '',
             '### R21 迁移', '',
             '每个数据集、重复和方法的三条分支共享 R1–20 历史及 R21 决策前信号。'
             '按 R20 簇与域的 3! 种对应关系最大化匹配人数。最优解并列时取字典序第一。'
             '若某域可指向多个最优簇，或该域并非所选簇唯一众数，则标为歧义。'
             '目标固定到 R40，仅用于追踪簇编号。', '',
             '下表分别列出三个重复的计数。到达以本需换簇者为分母，迁出以原已在目标者为分母。'
             '括号列仅对 R21 已报警者计算。0/0 表示没有对应机会。', '',
             '| 数据 | 方法 | 规则 | 歧义人数 | 检出/9 | 到达/需换 | 到达（已报） | 迁出/原对 | 迁出（已报） |',
             '|---|---|---|---|---|---|---|---|---|']
    rule = {'base': '方向最大', 'min': '残差最小', 'stay': '留原簇'}
    for ds in DS:
        for method in METHODS:
            for var in ROUTES:
                group = [p for p in route if p['dataset'] == ds and p['method'] == method
                         and p['variant'] == var and p['cohort'] == 'shift'
                         and p['scope'] == 'all' and p['width'] == 'all']
                def col(n, d=None):
                    return ' · '.join(str(p[n]) if d is None else f'{p[n]}/{p[d]}' for p in group)
                lines.append('| '+' | '.join([NAMES[ds], NAMES[method], rule[var], col('ambiguous'),
                             col('alarms', 'n'), col('arrived', 'need'), col('arrived', 'need_alarm'),
                             col('departed', 'already'), col('departed', 'already_alarm')])+' |')
    lines += ['', '各格按 rep0 · rep1 · rep2 排列。'
              '[逐人轨迹](route_clients.csv)保留 R20–40 的簇号与报警轮次。'
              '[到达和迁出明细](route_summary.csv)另列对照组、宽度分层及严格排歧口径。'
              '[目标簇映射](route_targets.json)给出各组 R20 的列联表。', '',
              '### 报警门限与检测分数', '',
              '仅用 Unified 的 rep0。每个客户端以过去 5 个有效分数计算 μ、总体标准差 σ。'
              '当历史满 5 个且冷却年龄至少为 3 时，才计一次机会。'
              '默认在线触发条件为 s > μ + 2·max(σ, 0.08μ, 10⁻⁶)，报警后清空历史。'
              '在已记录的轨迹上另算 z = (s − μ)/max(σ, 0.08μ, 10⁻⁶)。', '',
              '用复合分数在默认门限下对 R21 注入组的命中数作为预算，按严格 z > κ 回放。'
              '在合格的注入组分数中，选达到该命中数的最高非负双精度门限。'
              '并列分数整组处理，无法精确命中时先取最接近的人数，再优先人数较少者。'
              '零命中取最大非负观测值或 0。只用注入名单和训练侧信号，不使用测试指标。'
              '门限匹配固定各自在线轨迹及机会，属于同一批次上的描述性比较，不能推断更换门限后的训练结果。', '',
              '| 数据 | 分数 | 口径 | κ | 预算 | R21 命中/9 | R21 合格 | R1–20 报警/机会 | R21–40 对照报警/机会 |',
              '|---|---|---|---:|---:|---|---:|---|---|']
    for p in points:
        if p['mode'] == 'matched_ref':
            continue
        mode = '在线' if p['mode'] == 'default' else ('复合目标回放' if p['matched'] else '目标不可达')
        lines.append(f"| {NAMES[p['dataset']]} | {NAMES[p['score']]} | {mode} | {p['kappa']:.8g} | "
                     f"{p['budget']} | {p['achieved']}/{p['r21_n']} | {p['r21_eligible']} | "
                     f"{p['before_alarms']}/{p['before_eligible']} | "
                     f"{p['after_control_alarms']}/{p['after_control_eligible']} |")
    lines += ['', '完整门限见[操作点](detector_points.csv)。matched_ref 保持复合 κ=2，仅调整方向与残差。'
              'matched_all 对三种分数统一采用最高可行门限。', '',
              '#### 默认门限下的宽度分层', '',
              '报警人数按窗口去重。人均次数以该组全体为分母。漂移前取 R1–20 全体，漂移后取 R21–40 对照。', '',
              '| 数据 | 分数 | 宽度 | 漂移前报警/机会 | 人数/人数基数 | 人均 | R21 检出/漂移 | 对照报警/机会 | 人数/人数基数 | 人均 |',
              '|---|---|---|---|---|---:|---|---|---|---:|']
    online = {(p['dataset'], p['score'], p['width'], p['period']): p
              for p in detectors if p['mode'] == 'default'}
    for ds in DS:
        for var in SCORES:
            for width in WIDTHS[1:]:
                a, b, c = [online[ds, var, width, name] for name in ('before', 'r21_shift', 'after_control')]
                lines.append(f"| {NAMES[ds]} | {NAMES[var]} | {width} | {a['alarms']}/{a['eligible']} | "
                             f"{a['alarm_people']}/{a['n']} | {a['alarms_per_client']:.2f} | "
                             f"{b['alarms']}/{b['n']} | {c['alarms']}/{c['eligible']} | "
                             f"{c['alarm_people']}/{c['n']} | {c['alarms_per_client']:.2f} |")
    lines += ['', '### 在线 40 轮报警频次', '', '| 数据 | 分数 | 报警人次 | 至少报警一次的人数 | 人均 | ρ=0 人均 | ρ>0 人均 |', '|---|---|---:|---:|---:|---:|---:|']
    for ds in DS:
        for var in SCORES:
            a, b, c = [online[ds,var,w,'r1_40'] for w in WIDTHS]
            lines.append('| '+' | '.join([NAMES[ds],NAMES[var],str(a['alarms']),str(a['alarm_people']),*(format(z['alarms_per_client'],'.2f') for z in (a,b,c))])+' |')
    lines += ['', '[分层汇总](detector_summary.csv)含前后分组、机会数、报警人数和每人报警数。'
              '[个体记录](detector_clients.csv)列出每人各窗口的实际或回放报警轮次。'
              '[训练侧分数](detector_scores.csv)可独立核验每个门限。', '']
    return '\n'.join(lines)


def analyze(root: Path, out: Path):
    """Write audit tables and return Markdown and a JSON-serializable audit receipt."""
    root, out = Path(root), Path(out)
    series, route, clients, targets = {}, [], [], {}
    for ds in DS:
        for r in range(3):
            for method in METHODS:
                key = f'{ds}-r{r}-{method}'
                checkpoint = None
                for var in ROUTES + (SCORES[1:] if r == 0 and method == 'clusflot' else ()):
                    rows = _read(root/f'{key}-{var}', var)
                    series[ds, r, method, var] = rows
                    if var not in ROUTES:
                        continue
                    cfg = json.loads((root/f'{key}-{var}'/'config.json').read_bytes())
                    proof = {k: cfg.get(k) for k in ('r20_state_sha256', 'shared_clients_sha256',
                            'r21_inputs_sha256', 'initial_model_sha256', 'lock_sha256', 'sar_lambda')}
                    if var == 'base':
                        checkpoint = proof
                        targets[key] = _mapping(rows[20])
                    else:
                        _require(checkpoint == proof, key+' branch checkpoint')
                        _shared(series[ds, r, method, 'base'], rows, key+'-'+var)
                    meta = dict(dataset=ds, rep=r, method=method, variant=var)
                    records = [_track(rows, targets[key], i) for i in IDS]
                    clients.extend(dict(**meta, **p) for p in records)
                    for cohort, flag in (('shift', True), ('control', False)):
                        for scope in ('all', 'strict'):
                            for w in WIDTHS:
                                group = [p for p in records if p['shift'] == flag and _width(p, w)
                                         and (scope == 'all' or not p['ambiguous'])]
                                route.append(dict(**meta, cohort=cohort, scope=scope, width=w, **_summary(group)))
    detectors, persons, points, scores = _detectors(series)
    out.mkdir(parents=True, exist_ok=True)
    eq, description, levels = _common_points(series)
    tables = {'detector_common': eq, 'route_summary': route, 'route_clients': clients, 'detector_summary': detectors,
              'detector_clients': persons, 'detector_points': points, 'detector_scores': scores}
    for name, rows in tables.items():
        _csv(out/(name+'.csv'), rows)
    (out/'route_targets.json').write_text(json.dumps(targets, indent=2, sort_keys=True)+'\n', encoding='utf8')
    audit = dict(common_hits=levels, cells=len(series), shared_triplets=len(targets), shared_r21_alarm_sets=True,
                 rows={name: len(rows) for name, rows in tables.items()},
                 domain_ambiguities={k: v['ambiguous_by_domain'] for k, v in targets.items()},
                 offline_replay='Fixed history and eligible observations, z > kappa, injected training events only',
                 unmatched=[p for p in points if p['mode'] == 'matched_all' and not p['matched']])
    return _md(route, detectors, points)+'\n'+description, audit
