"""Step 22. Offline replay of partial-participation decisions, ages and exposure.

This module uses the standard library. The three frozen roster digests can be
regenerated with worker21.cohort(rep) and SHA256(run19.enc(roster)).
"""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean, pstdev, stdev
import csv
import json
import math


LOCKS = Path(__file__).resolve().parent / 'locks' / 'cifar'
ROSTERS = (
    '2cf7f07daaa9fb210a69388890c588eb67ba4d5d4502f3767f14fffa5891a598',
    'fa5e4287a7de0c42ccdd1c2cd8be9f86fc8f414fc0e977a59bd320e4cfa72ae2',
    '10043c91ad83964c3f73ece31d1504c1ecd5f08a1a14c8e85e7fd9ca46ef067f',
)
IDS = tuple(map(str, range(1, 31)))
CORE = ('clusflot', 'prefix', 'hybrid')
ARMS = [(m, 'partial') for m in (*CORE, 'mscfl', 'heterofl')] + [('clusflot', 'wall')]
NAMES = ('Unified', 'Prefix', 'Hybrid', 'MSCFL', 'HeteroFL', 'Unified 全局轮')
FILE_KEYS = ('clients.jsonl', 'rounds.csv', 'config.json')


def _check(value, label):
    if not value:
        raise ValueError('Step 22 '+label)


def _close(a, b, label):
    if a is None or b is None:
        _check(a is b, label)
    else:
        _check(math.isclose(float(a), float(b), abs_tol=1e-11, rel_tol=1e-11), label)


def _avg(values):
    vals = [v for v in values if v is not None]
    return mean(vals) if vals else None


def _divide(x, n):
    return x/n if n else None


def _p95(values):
    values = sorted(values)
    i = .95*(len(values)-1)
    j = math.floor(i)
    return values[j] + (i-j)*(values[math.ceil(i)]-values[j])


def _roster_digest(schedule):
    raw = (json.dumps(schedule, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()
    return sha256(raw).hexdigest()


def _save(path, rows):
    with path.open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _check_config(cfg, r, method, variant):
    key = f'r{r} {method} {variant}'
    path = LOCKS/f'rep{r}.json'
    lock = json.loads(path.read_bytes())
    expected = dict(dataset='cifar', arm=method, variant=variant, seed=42+r, rep=r,
                    q=.6, rounds=40, local_epochs=3, batch_size=128, optimizer='sgd', lr=.01,
                    drift_after=20, scenario='feature-drift', evaluation='test',
                    lock_sha256=sha256(path.read_bytes()).hexdigest(), cohort_sha256=ROSTERS[r])
    for name in ('initial_model_sha256', 'pruning_rates', 'initial_label_offsets',
                 'post_shift_label_offsets', 'shifted_subjects'):
        expected[name] = lock[name]
    if method in CORE:
        expected.update(clock='round' if variant == 'wall' else 'participation',
                        alpha=.7, sar_lambda=.01, score='composite', center=True)
    for field, value in expected.items():
        _check(cfg[field] == value, key+' '+field)


def _clock(p, seq, t, method, clock, where):
    """Rebuild state from prior attendances, independently of recorded ages."""
    count = len(seq)+1
    tick = t if clock == 'round' else count
    first = count == 1
    late = first and t > 1
    scheduled = (tick-1) % 5 == 0
    ot = method == 'clusflot' or (method == 'hybrid' and p['rho'] == .75)
    source = p['source_cluster']
    if late:
        d = p['late_distances']
        _check(set(d) == {'0', '1', '2'} and source == -1, where+' late')
        _check(int(min(d, key=d.get)) == p['score_cluster'] == p['cluster'], where+' first assignment')
    else:
        _check(source == p['score_cluster'] and not p['late_distances'], where+' score cluster')
    last_alarm = next((x for x in reversed(seq) if x['alarm']), None)
    age = 3 if last_alarm is None else tick-last_alarm['tick']-1
    reset = bool(seq and seq[-1]['alarm'])
    gamma = min(1., age/3)
    _close(p['dispatch_alpha'], .9 if reset else .7, where+' alpha')
    _close(p['training']['gamma_mig'], gamma, where+' gamma')
    _close(p['training']['sar_weight'], .01*gamma*p['rho'], where+' SAR')
    _check(p['training']['migration_age'] == p['migration_age'] == age, where+' age')
    cached = next((x for x in reversed(seq) if x['refresh']), None)
    history = seq[last_alarm['count']:] if last_alarm else seq
    recent = [x['score'] for x in history[-5:]]
    threshold = None
    if len(recent) == 5:
        mu = mean(recent)
        threshold = mu + 2*max(pstdev(recent), .08*mu, 1e-6)
    _close(p['threshold'], threshold, where+' threshold')
    score = .5*(p['transport_cost'] + 1. - p['direction_cosine'])
    _close(p['cost'], score, where+' score')
    eligible = threshold is not None and age >= 3
    alarm = eligible and score > p['threshold']
    for key, value in dict(clock=clock, clock_value=tick, participation=count,
                           first_seen=first, late_join=late, scheduled=scheduled,
                           reset_applied=reset, proxy_reset_queued=alarm, eligible=eligible,
                           triggered=alarm, ot_active=ot, rule='direction', score_kind='composite').items():
        _check(p[key] == value, where+' '+key)
    if alarm:
        sim = p['candidate_similarities']
        _check(set(sim) == set(p['candidate_residuals']) == {'0', '1', '2'}, where+' candidates')
        order = [str(source)] + sorted(set(sim)-{str(source)})
        _check(p['cluster'] == int(max(order, key=sim.get)), where+' direction')
    else:
        _check(not p['candidate_similarities'] and not p['candidate_residuals'] and not p['migrated'],
               where+' unflagged route')
    refresh = ot and (first or scheduled or alarm)
    emd = 12 if ot and alarm else 4 if refresh else 0
    _check(p['emd_solves'] == emd, where+' EMD')
    return dict(clock=clock, tick=tick, age=age, gamma=gamma, reset=reset, scheduled=scheduled,
                ot=ot, refresh=refresh, emd=emd, score=score,
                plan_age_rounds=t-cached['round'] if cached else None,
                plan_age_visits=count-cached['count'] if cached else None,
                alarm_age_rounds=t-last_alarm['round']-1 if last_alarm else None,
                alarm_age_visits=count-last_alarm['count']-1 if last_alarm else None)


def _baseline(p, seq, method, where):
    if method == 'mscfl':
        _check(p['previous_active_round'] == (seq[-1]['round'] if seq else None), where+' last visit')
        distance = p['hamming_distance']
        if seq:
            _check(0 <= distance <= p['mask_bits'] and distance % 2 == 0, where+' mask')
        else:
            _check(distance is None, where+' initial mask')
        threshold = 1.1*seq[-1]['score'] if len(seq) >= 2 else None
        _close(p['threshold'], threshold, where+' threshold')
        eligible = threshold is not None
        alarm = eligible and distance > threshold
        _check(p['cost'] == (0 if distance is None else distance), where+' Hamming')
    else:
        eligible, alarm = False, False
        _check(p['cluster'] == 0, where+' HeteroFL cluster')
    _check(p['eligible'] is eligible and p['triggered'] is alarm, where+' baseline alarm')
    _close(p['training']['sar_weight'], 0., where+' baseline SAR')
    return dict(clock=None, tick=None, age=None, gamma=None, reset=None, scheduled=None,
                ot=False, refresh=False, emd=0, score=p.get('cost'), plan_age_rounds=None,
                plan_age_visits=None, alarm_age_rounds=None, alarm_age_visits=None)


def _mscfl(entry, active, prior, where):
    """Replay persistence, including global HC moves of clients absent this round."""
    events = entry['partial']
    assignments = events['seen_assignments']
    ids = set(active)
    newcomers = ids - prior.keys()
    _check(assignments.keys() == prior.keys() | ids and set(assignments.values()) <= {0, 1, 2},
           where+' assignment scope')
    _check(set(events['first_seen']) == set(map(int, newcomers)), where+' first seen')
    cold = entry['round'] > 1 and bool(newcomers)
    changed = {i for i in prior if prior[i] != assignments[i]}
    alarm = any(p['alarm'] for p in active.values())
    _check((events['cold_recluster'], events['alarm_recluster']) == (cold, alarm), where+' HC cause')
    _check(not changed or alarm or cold, where+' move without HC')
    _check(all(assignments[i] == p['dst'] and p['move'] == (i in changed)
               for i, p in active.items()), where+' active moves')
    inactive = [dict(client=int(i), source_cluster=prior[i], cluster=assignments[i])
                for i in sorted(changed-ids, key=int)]
    _check(events['inactive_changes'] == inactive and events['inactive_moves'] == len(inactive),
           where+' inactive moves')
    prior.update(assignments)
    return dict(first_seen=len(newcomers), initial=entry['round'] == 1, recluster=cold or alarm,
                cold_only=cold and not alarm, alarm_only=alarm and not cold, both=cold and alarm,
                active_moves=len(changed & ids), inactive_moves=len(inactive),
                inactive_changes=json.dumps(inactive, sort_keys=True), seen=len(assignments))


def _phase(group, detector):
    eligible = sum(x['eligible'] for x in group) if detector else None
    alarms = sum(x['alarm'] for x in group) if detector else None
    return dict(active_events=len(group), active_people=len({x['client'] for x in group}),
                eligible=eligible, alarms=alarms, rate=_divide(alarms, eligible),
                alarm_people=len({x['client'] for x in group if x['alarm']}) if detector else None,
                active_moves=sum(x['move'] for x in group) if detector else None)


def _exposure(events, detector):
    first = {}
    for p in events:
        if p['round'] > 20 and p['shift']:
            first.setdefault(p['client'], p)
    return {name: _phase(rows, detector) for name, rows in (
        ('before', [p for p in events if p['round'] <= 20]),
        ('control', [p for p in events if p['round'] > 20 and not p['shift']]),
        ('r21_shift', [p for p in events if p['round'] == 21 and p['shift']]),
        ('first_shift_visit', list(first.values())),
        ('shift', [p for p in events if p['round'] > 20 and p['shift']]))}


def _round_values(active):
    values = list(active.values())
    groups = {'all': values, 'shift': [p for p in values if p['shift']],
              'control': [p for p in values if not p['shift']]}
    return {group+'_'+side: _avg(p[side] for p in cohort)
            for group, cohort in groups.items() for side in ('pre', 'post')}


def _one(folder, rep, method, variant):
    receipt = json.loads((folder/'summary.json').read_bytes())
    for f in FILE_KEYS:
        _check(sha256((folder/f).read_bytes()).hexdigest() == receipt['files'][f], folder.name+' '+f)
    cfg = json.loads((folder/'config.json').read_bytes())
    _check_config(cfg, rep, method, variant)
    with (folder/'rounds.csv').open(newline='', encoding='utf8') as f:
        raw = list(csv.DictReader(f))
    lines = (folder/'clients.jsonl').read_bytes().splitlines(keepends=True)
    _check(len(raw) == len(lines) == 40, folder.name+' rounds')
    _check(sha256(b''.join(lines[:20])).hexdigest() == cfg['shared_clients_sha256'], folder.name+' history')
    shift = set(map(str, cfg['shifted_subjects']))
    history, assigned = {i: [] for i in IDS}, {}
    rounds, events, hc, schedule = [], [], [], []
    for t, (r, line) in enumerate(zip(raw, lines, strict=True), 1):
        entry = json.loads(line)
        people = entry['clients']
        where = f'{folder.name} R{t}'
        _check(int(r['round']) == entry['round'] == t and len(people) == int(r['clients']) == 18, where+' active')
        schedule.append(sorted(map(int, people)))
        group = {}
        for i, p in people.items():
            seq = history[i]
            offset = cfg['initial_label_offsets' if t <= 20 else 'post_shift_label_offsets'][i]
            label = where+' client '+i
            _check((p['in_shift_group'], p['shifted'], p['label_offset'], p['rho']) ==
                   (i in shift, t > 20 and i in shift, offset, cfg['pruning_rates'][i]), label+' domain')
            _check(p['first_seen'] == (not seq), label+' first')
            src = assigned.get(i, -1 if t > 1 and method in CORE else 0)
            dst = p['cluster']
            _check(p['source_cluster'] == src and p['migrated'] == (bool(seq) and src != dst), label+' move')
            test_size = 334 if int(i) <= 10 else 333
            train_size = 1667 if int(i) <= 20 else 1666
            for key in ('pre', 'post'):
                result = p[key]
                _check(0 <= result['correct'] <= result['samples'] == test_size, label+' test size')
                _close(result['accuracy'], result['correct']/test_size, label+' accuracy')
            train = p['training']
            _check(train['examples_seen'] == train_size*3 and train['steps'] == 42, label+' training budget')
            if method == 'mscfl':
                _check(train['phase_examples'] == dict(full=train_size, pruned=train_size*2), label+' phases')
            detail = (_clock(p, seq, t, method, cfg['clock'], label)
                      if method in CORE else _baseline(p, seq, method, label))
            record = dict(round=t, client=int(i), count=len(seq)+1, first=not seq,
                          gap=t-seq[-1]['round'] if seq else None, shift=i in shift, rho=p['rho'],
                          src=src, dst=dst, move=p['migrated'], eligible=p['eligible'], alarm=p['triggered'],
                          pre=p['pre']['accuracy'], post=p['post']['accuracy'], **detail)
            seq.append(record)
            group[i] = record
            events.append(record)
        h = _mscfl(entry, group, assigned, where) if method == 'mscfl' else None
        if h:
            hc.append(dict(round=t, **h))
        else:
            assigned.update({i: p['dst'] for i, p in group.items()})
        _check(r['reclustered'] == str(bool(h and h['recluster'])), where+' HC')
        _check(Counter(p['dst'] for p in group.values()) ==
               Counter({int(k): v for k, v in json.loads(r['cluster_sizes']).items()}), where+' group sizes')
        values = _round_values(group)
        for k, column in [('all_pre', 'macro_accuracy_pre'), ('all_post', 'macro_accuracy'),
                          ('shift_pre', 'shift_group_accuracy_pre'), ('shift_post', 'shift_group_accuracy'),
                          ('control_post', 'control_accuracy')]:
            _close(values[k], float(r[column]) if r[column] else None, where+' '+column)
        for k, column in [('alarm', 'triggered'), ('move', 'migrated')]:
            for flag in (False, True):
                name = ('shift_group_' if flag else '')+column
                _check(int(r[name]) == sum(p[k] for p in group.values() if not flag or p['shift']), where+' '+name)
        emd = sum(p['emd'] for p in group.values())
        _check(emd == int(r['emd_solves']) == int(r['actual_emd']), where+' EMD')
        dispatch, receive = float(r['dispatch_s']), float(r['receive_s'])
        _check(min(dispatch, receive) >= 0 and math.isfinite(dispatch+receive), where+' time')
        _close(dispatch+receive, r['server_s'], where+' dispatch + receive')
        rounds.append(dict(round=t, ids=' '.join(map(str, schedule[-1])), shift_n=sum(p['shift'] for p in group.values()),
                           **values, dispatch_s=dispatch, receive_s=receive, server_s=dispatch+receive,
                           emd=emd, ot_refresh=sum(p['refresh'] for p in group.values()),
                           active_moves=int(r['migrated']), inactive_moves=h['inactive_moves'] if h else 0))
    _check(_roster_digest(schedule) == ROSTERS[rep], folder.name+' roster digest')
    _check(all(history.values()), folder.name+' incomplete participation')
    _close(receipt['accuracy'], rounds[-1]['all_post'], folder.name+' accuracy')
    _close(receipt['server_mean_s'], mean(r['server_s'] for r in rounds), folder.name+' time')
    _check(receipt['actual_emd'] == sum(r['emd'] for r in rounds), folder.name+' EMD total')
    return rounds, events, hc, history


def _latest(history):
    out = []
    for i in IDS:
        seq = history[i]
        p = seq[-1]
        after = next((x for x in seq if x['round'] > 20), None)
        out.append(dict(client=int(i), shift=p['shift'], rho=p['rho'], visits=len(seq),
                        first_round=seq[0]['round'], last_round=p['round'], staleness=40-p['round'],
                        latest_pre=p['pre'], latest_post=p['post'],
                        first_after_round=after['round'] if after else None,
                        first_after_eligible=after['eligible'] if after else None,
                        first_after_alarm=after['alarm'] if after else None,
                        first_after_delay=after['round']-21 if after else None,
                        alarms=sum(x['alarm'] for x in seq), active_moves=sum(x['move'] for x in seq)))
    return out


def _summarize(rounds, events, clients, phases, hc, core):
    result = {}
    for group in ('all', 'shift', 'control'):
        applies = lambda p: group == 'all' or p['shift'] == (group == 'shift')
        current = [x for x in events if x['round'] > 20 and applies(x)]
        last = [x for x in clients if applies(x)]
        result['r40_'+group+'_n'] = sum(x['round'] == 40 for x in current)
        result['r21_40_'+group+'_visits'] = len(current)
        for side in ('pre', 'post'):
            field = group+'_'+side
            result['r40_'+field] = rounds[-1][field]
            result['r21_40_'+field] = _avg(x[field] for x in rounds[20:])
            result['r21_40_visits_'+field] = _avg(x[side] for x in current)
            result['latest_'+field] = _avg(x['latest_'+side] for x in last)
        result['stale_'+group+'_mean'] = _avg(x['staleness'] for x in last)
        result['stale_'+group+'_max'] = max(x['staleness'] for x in last)
    result['stale_all_p95'] = _p95([x['staleness'] for x in clients])
    for phase, totals in phases.items():
        for name, value in totals.items():
            result[phase+'_'+name] = value
    result['active_moves'] = sum(p['move'] for p in events)
    for k in ('recluster', 'cold_only', 'alarm_only', 'both', 'inactive_moves'):
        result['mscfl_'+k] = sum(h[k] for h in hc) if hc else None
    result['server_s'] = mean(r['server_s'] for r in rounds)
    for name, subset in [('before', rounds[:20]), ('after', rounds[20:]), ('r21_25', rounds[20:25])]:
        times = [r['server_s'] for r in subset]
        result[name+'_server_s'] = mean(times)
        result[name+'_p95_s'] = _p95(times)
        result[name+'_peak_s'] = max(times)
    result['total_emd'] = sum(r['emd'] for r in rounds)
    result['ot_visits'] = sum(x['ot'] for x in events)
    result['ot_refresh'] = sum(x['refresh'] for x in events)
    result['ot_first'] = sum(x['ot'] and x['first'] for x in events)
    result['ot_alarm_after_first'] = sum(x['ot'] and x['alarm'] for x in events)
    result['ot_schedule_only'] = sum(x['ot'] and x['scheduled'] and not x['alarm'] and not x['first']
                                     for x in events)
    _check(result['ot_refresh'] == sum(result[k] for k in ('ot_first','ot_alarm_after_first','ot_schedule_only')),
           'refresh causes')
    result['ot_reused'] = result['ot_visits'] - result['ot_refresh']
    for field in ('plan_age_rounds', 'plan_age_visits'):
        vals = [x[field] for x in events if x[field] is not None]
        result[field+'_mean'] = _avg(vals)
        result[field+'_p95'] = _p95(vals) if vals else None
        result[field+'_max'] = max(vals, default=None)
    resets = [x for x in events if x['reset']]
    result['resets'] = len(resets) if core else None
    result['resets_after_absence'] = sum(x['gap'] > 1 for x in resets) if core else None
    result['resets_age_nonzero'] = sum(x['age'] > 0 for x in resets) if core else None
    result['age_lt_3'] = sum(x['age'] < 3 for x in events) if core else None
    result['pending_at_end'] = sum(x['alarm'] for x in events)-len(resets) if core else None
    return result


def _aggregate(results):
    aggregates = []
    for m, v in ARMS:
        group = [p for p in results if (p['method'], p['variant']) == (m, v)]
        for field in list(group[0])[3:]:
            vals = [row[field] for row in group if row[field] is not None]
            if vals:
                aggregates.append(dict(method=m, variant=v, metric=field, n=len(vals), mean=mean(vals),
                                       std=stdev(vals) if len(vals) > 1 else None,
                                       low=min(vals), high=max(vals)))
    return aggregates


def _markdown(summary):
    def pct(values):
        return f'{100*mean(values):.2f} ± {100*stdev(values):.2f}'
    rows = []
    counts, clock = [], []
    for (method, v), label in zip(ARMS, NAMES, strict=True):
        g = [p for p in summary if p['method'] == method and p['variant'] == v]
        def acc(field):
            return pct([p[field] for p in g])
        def ratio(phase):
            if method == 'heterofl':
                return '—'
            return f"{sum(p[phase+'_alarms'] for p in g)}/{sum(p[phase+'_eligible'] for p in g)}"
        def avg(field):
            return f"{mean(p[field] for p in g):.3f}"
        def trio(field):
            return ' / '.join(str(p[field]) for p in g)
        rows.append('| '+' | '.join([label]+[acc(k) for k in (
            'r40_all_pre','r40_all_post','r21_40_shift_pre','r21_40_shift_post',
            'r21_40_control_pre','r21_40_control_post','latest_all_post')])+' |')
        counts.append('| '+' | '.join([label, ratio('before'), ratio('control'), ratio('r21_shift'),
                                      ratio('first_shift_visit'), avg('before_server_s'), avg('after_server_s'),
                                      avg('server_s'), trio('total_emd')])+' |')
        if method in ('clusflot', 'hybrid'):
            clock.append('| '+' | '.join([label, trio('ot_refresh'), avg('plan_age_rounds_mean'),
                         avg('plan_age_visits_mean'), trio('resets'), trio('resets_after_absence'),
                         trio('resets_age_nonzero')])+' |')
        if method == 'mscfl':
            hc = [trio('mscfl_'+k) for k in ('recluster', 'cold_only', 'alarm_only', 'both')]
            moves = [trio('active_moves'), trio('mscfl_inactive_moves')]
        if method == 'clusflot' and v == 'partial':
            stale = f"{avg('stale_all_mean')} 轮，最大 {max(p['stale_all_max'] for p in g)} 轮"
            r40 = trio('r40_shift_n')
    return '\n'.join([
        '## Step 22 · CIFAR-10 部分参与', '',
        '每轮无放回抽取 18/30 人。三次重复内各方法逐轮名单相同。准确率为百分数，报告重复间均值 ± 样本标准差。'
        'R21–40 先对当轮参加的组员等权，再对轮次等权。', '',
        '| 方法 | R40 Pre | R40 Post | 漂移 Pre | 漂移 Post | 对照 Pre | 对照 Post | 30 人最近 Post |',
        '|---|---|---|---|---|---|---|---|', *rows, '',
        f'R40 实际参与的漂移人数依次为 {r40}。最近 Post 取每人最后一次参与的本地训练后记录，'
        f'与 R40 的平均间隔为 {stale}。该列混合不同轮次，不能作为 R40 同步全员测试。', '',
        '| 方法 | 漂移前报警/机会 | 漂移后对照报警/机会 | R21 漂移检出/机会 | 漂移后首次参与检出/机会 | 前期秒/轮 | 后期秒/轮 | 全程秒/轮 | EMD 总数 |',
        '|---|---|---|---|---|---:|---:|---:|---|', *counts, '',
        '报警和合格机会按三次重复合计，分母剔除缺席、历史不足和冷却中无资格的记录。'
        '服务端时间按 dispatch + receive 计，前后期为 R1–20 和 R21–40。斜线分隔的三项按 rep0、rep1、rep2 排列。', '',
        '| 方法 | OT 刷新人次 | 映射间隔（轮） | 映射间隔（次） | 代理重置 | 缺席后重置 | 重置时年龄 > 0 |',
        '|---|---|---:|---:|---|---|---|', *clock, '',
        '映射间隔在使用缓存时量到上次实际求解，包含本轮接收后即将刷新者，排除首访。'
        '常规时钟按个人参与次数计，另一版本按全局轮次计。报警后的首次参与均执行代理重置，'
        '全局时钟下缺席会消耗 SAR 冷却时间。Hybrid 只为 ρ=0.75 求解 OT。', '',
        f'MSCFL 在 R1 之后全局重聚类 {hc[0]} 次，其中仅冷启动 {hc[1]} 次，仅报警 {hc[2]} 次，'
        f'同轮两者兼有 {hc[3]} 次。参与者改簇 {moves[0]} 人次，缺席者改簇 {moves[1]} 人次。'
        '首次分配不计改簇。首次参与者从簇 0 下发，历史汉明距离按个人参与序列核对。', '',
        '[逐次汇总](partial_summary.csv) · [均值与范围](partial_aggregate.csv) · '
        '[逐轮指标](partial_rounds.csv) · [最近参与记录](partial_clients.csv) · '
        '[时钟与刷新](partial_clock.csv) · [告警分母](partial_alarm.csv) · [MSCFL 改簇](partial_mscfl.csv)', '',
    ])


def analyze(root: Path, out: Path):
    """Recompute six protocols × three replicates with the same 18/30 sample in every paired round."""
    root, out = Path(root), Path(out)
    files = defaultdict(list)
    for r in range(3):
        for method, v in ARMS:
            cell = root/f'cifar-r{r}-{method}-{v}'
            rounds, events, hc, history = _one(cell, r, method, v)
            people = _latest(history)
            phases = _exposure(events, method != 'heterofl')
            stats = _summarize(rounds, events, people, phases, hc, method in CORE)
            meta = dict(rep=r, method=method, variant=v)
            files['summary'].append(dict(**meta, **stats))
            files['alarm'].extend(dict(**meta, period=k, **p) for k, p in phases.items())
            for k, records in [('clients', people), ('rounds', rounds), ('clock', events), ('mscfl', hc)]:
                files[k].extend(dict(**meta, **p) for p in records)
    files['aggregate'] = _aggregate(files['summary'])
    out.mkdir(exist_ok=True, parents=True)
    for k, rows in files.items():
        _save(out/('partial_'+k+'.csv'), rows)
    receipt = dict(cells=len(files['summary']), rounds=len(files['rounds']), visits=len(files['clock']),
                   latest_observations=len(files['clients']), participation_per_round=18,
                   roster_sha256=list(ROSTERS), verified_ot_solves=sum(x['total_emd'] for x in files['summary']),
                   mscfl_inactive_moves=sum(x['inactive_moves'] for x in files['mscfl']),
                   all_rosters_and_clock_decisions_verified=True)
    return _markdown(files['summary']), receipt
