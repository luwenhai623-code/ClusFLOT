"""Step 23C. Pure-stdlib audit of the HAR fork and staggered shift trials.

Reporting only. Assignment locks define denominators. Policy replay uses the
server's observations, never domain membership or evaluation labels.
"""
import csv
import json
import math
import re
from hashlib import sha256
from pathlib import Path
from statistics import mean, pstdev, stdev

IDS = tuple(str(i) for i in range(1, 31))
RULES = {'base': 'direction', 'cross': 'confirm2_cross', 'margin': 'confirm2_margin005'}
FILES = ('config.json', 'clients.jsonl', 'rounds.csv')
OBS = ('r21_upload_sha256', 'triggered', 'threshold', 'cost', 'direction_cosine',
       'source_cluster', 'candidate_similarities', 'candidate_residuals')
CLEAN = '634a02ad6637be1aa72c0980a21512c2099b9b92a85da31c5576791096656e46'


def check(ok, msg):
    if not ok:
        raise ValueError('Step 23C ' + msg)


def near(a, b, msg):
    check(a == b if None in (a, b) else math.isclose(float(a), float(b), abs_tol=1e-11, rel_tol=1e-11),
          f'{msg} ({a}, {b})')


def read(path):
    return json.loads(path.read_bytes())


def digest(raw):
    return sha256(raw).hexdigest()


def write(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def encode(rows):
    return (json.dumps(rows, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()


def replay(p, t, prior, method, vision, name):
    """Rebuild each detector history, pending state, route, reset and solver count."""
    src, history, last_reset, pending = prior
    source, dst = p['source_cluster'], p['cluster']
    check(src == source and src == p['score_cluster'] and dst in range(3), name+' source')
    age = 3 if last_reset is None else t-last_reset-1
    check(p['migration_age'] == age and p['reset_applied'] == (age == 0), name+' reset clock')
    check(p['dispatch_alpha'] == (.9 if age == 0 else .7 if vision else .5), name+' alpha')
    eligible = len(history) == 5 and age >= 3
    threshold = None
    if len(history) == 5:
        mu = mean(history)
        threshold = mu + 2*max(pstdev(history), .08*mu, 1.e-6)
    near(p['threshold'], threshold, name+' threshold')
    near(p['cost'], .5*(p['transport_cost']+1-p['direction_cosine']), name+' composite')
    alarm = eligible and p['cost'] > p['threshold']
    check(p['eligible'] == eligible and p['triggered'] == alarm and p['score_kind'] == 'composite',
          name+' detector')
    check(p['rule'] == RULES[method], name+' rule')
    sims = {int(k): v for k,v in p['candidate_similarities'].items()}
    residuals = {int(k): v for k,v in p['candidate_residuals'].items()}
    check(set(sims) == set(residuals) == (set(range(3)) if alarm else set()), name+' candidates')
    check(all(math.isfinite(x) for x in (*sims.values(), *residuals.values())), name+' candidates finite')
    proposal = gap = None
    if alarm:
        # The original iteration puts the source first on ties. JSON sorting
        # loses this order, so never rely on the order of keys in a saved file.
        proposal = max([src]+sorted(set(sims)-{src}), key=sims.get)
        best, second, _ = sorted(sims.values(), reverse=True)
        gap = best-second
    cross = alarm and proposal != src
    delay = cross and pending is None and (method == 'cross' or (method == 'margin' and gap < .05))
    if method != 'base':
        near(p['margin'], gap, name+' margin')
        check((p['proposal'], p['previous_target'], p['pending_target'], p['deferred'], p['confirmed'])
              == (proposal, pending, proposal if delay else None, delay, cross and pending is not None),
              name+' confirmation')
    reset = alarm and not delay
    if t > 1:
        check(dst == (proposal if reset else src), name+' route')
    check(p['proxy_reset_queued'] == reset and p['migrated'] == (t > 1 and src != dst), name+' decision')
    scheduled = (t-1) % 5 == 0
    emd = (4 if vision else 2)*(3 if alarm else int(scheduled))
    check(p['emd_solves'] == emd and p['ot_active'] and p['scheduled'] == scheduled, name+' EMD')
    return (dst, [] if reset else (history+[p['cost']])[-5:], t if reset else last_reset,
            proposal if delay else None)


def macro(log, ids, side, lo, hi=None):
    return 100*mean(log[t][i][side]['correct']/log[t][i][side]['samples']
                    for t in range(lo, (lo if hi is None else hi)+1) for i in ids)


def events(log, ids, event, lo, hi):
    return sum(bool(log[t][i].get(event)) for t in range(lo,hi+1) for i in ids)


def names(log, ids, event, t):
    return ' '.join(i for i in IDS if i in ids and log[t][i].get(event))


def cohorts(cfg, wave):
    shifted = set(map(str,cfg['shifted_subjects']))
    check(len(shifted) == 9 and shifted <= set(IDS), 'shift roster')
    if wave:
        shifts = cfg['shifts']
        check(set(shifts) == {'16', '26'}, 'wave start')
        waves = {int(t):tuple(map(str, xs)) for t,xs in shifts.items()}
        check(len(waves[16]) == 4 and len(waves[26]) == 5
              and set(waves[16]+waves[26]) == shifted, 'wave partition')
    else:
        waves = {21:tuple(i for i in IDS if i in shifted)}
    return waves, tuple(i for i in IDS if i not in shifted)


def inspect_run(root, folder, ds, rep, policy, wave, archive=False):
    name = folder.name
    vision = ds == 'cifar'
    meta = read(folder/'summary.json')
    check(set(meta['files']) == set(FILES), name+' manifest')
    for f,h in meta['files'].items():
        check(h == digest((folder/f).read_bytes()), name+' checksum '+f)
    if archive:
        receipt = {line.split(maxsplit=1)[1]:line.split(maxsplit=1)[0] for line in
                   (root/'frozen/SHA256SUMS').read_text(encoding='utf-8').splitlines() if line}
        for f in (*FILES, 'summary.json'):
            check(receipt['results/'+name+'/'+f] == digest((folder/f).read_bytes()), name+' frozen '+f)
    cfg = read(folder/'config.json')
    lockpath = (root/'frozen' if rep < 3 else root)/'locks'/ds/f'rep{rep}.json'
    lock = read(lockpath)
    worker = read(root/'frozen/locks/cifar/worker.json')
    check(cfg['environment'] == dict(**worker['environment'], gpu_uuid_sha256=worker['gpu_uuid_sha256']),
          name+' environment')
    check(cfg['lock_sha256'] == digest(lockpath.read_bytes()), name+' assignment hash')
    for k in ('initial_label_offsets', 'post_shift_label_offsets', 'pruning_rates', 'shifted_subjects'):
        check(cfg[k] == lock[k], name+' lock '+k)
    if vision:
        check(cfg['initial_model_sha256'] == lock['initial_model_sha256'], name+' model')
    else:
        check(cfg['manifest_sha256'] == CLEAN and
              cfg['validation_sha256'] == lock['validation_manifest_sha256'], name+' HAR manifest')
    fixed = dict(rep=rep, dataset=ds, method='clusflot', arm='clusflot', score='composite',
                 seed=42+rep, rounds=40, local_epochs=3, q=1., center=True, evaluation='test',
                 scenario='feature-drift' if vision else 'drift', drift_after=15 if wave else 20,
                 batch_size=128 if vision else 64, optimizer='sgd' if vision else 'adam',
                 alpha=.7 if vision else .5, lr=.01 if vision else .002, sar_lambda=.01 if vision else 0.)
    for k, v in fixed.items():
        check(cfg[k] == v, name+' config '+k)
    waves, controls = cohorts(cfg, wave)
    onset = {i:t for t, ids in waves.items() for i in ids}
    with (folder/'rounds.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    lines = (folder/'clients.jsonl').read_bytes().splitlines(keepends=True)
    check(len(rows) == len(lines) == 40, name+' length')
    log, counts = {}, {}
    prior = {i:(0, [], None, None) for i in IDS}
    for t, (row,line) in enumerate(zip(rows, lines),1):
        tag = f'{name} R{t}'
        item = json.loads(line)
        log[t] = people = item['clients']
        check(t == item['round'] == int(row['round']) and int(row['clients']) == 30 and set(people) == set(IDS),
              tag+' participation')
        for i, p in people.items():
            key = tag+' #'+i
            shifted = t >= onset.get(i,41)
            offset = lock['post_shift_label_offsets' if shifted else 'initial_label_offsets'][i]
            check((p['shifted'],p['label_offset'],p['rho'],p['in_shift_group']) ==
                  (shifted,offset,lock['pruning_rates'][i],i in onset), key+' shift/rho')
            prior[i] = replay(p,t,prior[i],policy if wave or t>=22 else 'base',vision,key)
            n = p['pre']['samples']
            check(counts.setdefault(i,n) == n and n>0, key+' eval count')
            for side in ('pre','post'):
                x = p[side]
                check(x['samples'] == n and 0 <= x['correct'] <= n, key+' fraction')
                near(x['accuracy'],x['correct']/n,key+' accuracy')
            tr = p['training']
            check(tr['examples_seen'] == 3*tr['samples'] and tr['migration_age']==p['migration_age'],key+' training')
            near(tr['sar_weight'],cfg['sar_lambda']*p['rho']*min(1,p['migration_age']/3),key+' SAR')
        for field, ids, side in [('macro_accuracy', IDS, 'post'), ('macro_accuracy_pre', IDS, 'pre'),
                                 ('shift_group_accuracy',onset,'post'),('shift_group_accuracy_pre',onset,'pre'),
                                 ('control_accuracy',controls,'post')]:
            near(row[field], macro(log,ids,side,t)/100, tag+' '+field)
        for field in ('triggered','migrated','emd_solves'):
            check(int(row[field]) == sum(p[field] for p in people.values()), tag+' '+field)
        check(row['emd_solves'] == row['actual_emd'],tag+' actual EMD')
        near(row['server_s'],float(row['receive_s']) + float(row['dispatch_s']),tag+' wall time')
    check(sum(counts.values()) == (10000 if vision else 1985), name+' test denominator')
    check(meta['actual_emd'] == sum(int(row['actual_emd']) for row in rows),name+' EMD')
    near(meta['accuracy'],macro(log,IDS,'post',40)/100,name+' R40')
    near(meta['mean_post_21_40'],macro(log,IDS,'post',21,40)/100,name+' mean')
    receipt = dict(summary_sha256=digest((folder/'summary.json').read_bytes()),
                   clients_sha256=meta['files']['clients.jsonl'], actual_emd=meta['actual_emd'],
                   lock_sha256=cfg['lock_sha256'], initial_model_sha256=cfg['initial_model_sha256'],
                   r1_uploads_sha256=digest(encode({i:p['r1_upload_sha256'] for i,p in log[1].items()})),
                   r1_clusters_sha256=digest(encode({i:p['cluster'] for i,p in log[1].items()})))
    if not wave:
        r21 = digest(encode({i:[p[k] for k in OBS] for i,p in log[21].items()}))
        receipt.update(r21_clients_sha256=digest(b''.join(lines[:21])),r21_inputs_sha256=r21)
        if 'r21_inputs_sha256' in cfg:
            check(r21 == cfg['r21_inputs_sha256'],name+' R21 inputs')
        if 'shared_clients_sha256' in cfg:
            through = cfg.get('shared_through_round',20)
            check(cfg['shared_clients_sha256'] == digest(b''.join(lines[:through])),name+' shared clients')
        if policy!='base':
            check(cfg['r21_clients_sha256'] == receipt['r21_clients_sha256'], name+' R21 frozen records')
            check(cfg['r21_state_sha256'] == cfg['r21_replay_sha256'] and
                  re.fullmatch('[a-f0-9]{64}',cfg['r21_state_sha256']), name+' R21 fork hash')
            receipt['r21_state_sha256'] = cfg['r21_state_sha256']
    return log, cfg, receipt


def _group_metrics(log, ids, span, name, lo, hi):
    return {f'{span}_{name}_{side}_pct':macro(log,ids,side,lo,hi) for side in ('pre','post')}


def _controls(log, ids, span, lo, hi):
    alarms, eligible, moves, deferred, resets = [
        events(log,ids,k,lo,hi) for k in ('triggered','eligible','migrated','deferred','proxy_reset_queued')]
    return {f'{span}_control_{k}':v for k,v in dict(
        alarms=alarms,eligible=eligible,fpr_pct=100*alarms/eligible if eligible else None,
        moves=moves,deferred=deferred,resets=resets).items()}


def control_report(log,cfg,identity):
    waves, ctl = cohorts(cfg,False)
    shift = waves[21]
    row = dict(identity, **_controls(log,ctl,'r22',22,22), **_controls(log,ctl,'r22_40',22,40),
               r22_control_alarm_ids=names(log,ctl,'triggered',22),
               r22_control_move_ids=names(log,ctl,'migrated',22),
               r22_control_deferred_ids=names(log,ctl,'deferred',22),
               r22_control_pre_pct=macro(log,ctl,'pre',22),
               r23_control_pre_pct=macro(log,ctl,'pre',23))
    for name, ids in [('shift',shift), ('control',ctl), ('all',IDS)]:
        row.update(_group_metrics(log,ids,'r22_40',name,22,40))
    detail = []
    for i in ctl:
        p = log[22][i]
        sims = p['candidate_similarities']
        top = sorted(sims.values(), reverse=True)
        proposal = None
        if sims:
            i0 = str(p['source_cluster'])
            proposal = int(max([i0]+sorted(set(sims)-{i0}), key=sims.get))
        detail.append(dict(identity,client=int(i),rho=p['rho'],r22_eligible=p['eligible'],
                           r22_alarm=p['triggered'],r22_source=p['source_cluster'],r22_proposal=proposal,
                           r22_top_gap=top[0]-top[1] if sims else None,r22_cluster=p['cluster'],
                           r22_migrated=p['migrated'],r22_deferred=p.get('deferred',False),
                           r22_reset_queued=p['proxy_reset_queued'],r23_migrated=log[23][i]['migrated'],
                           r23_pre_pct=macro(log,[i],'pre',23),
                           r23_40_migrations=events(log,[i],'migrated',23,40)))
    curve = [dict(identity,round=t,control_pre_pct=macro(log,ctl,'pre',t),
                  control_post_pct=macro(log,ctl,'post',t),**_controls(log,ctl,'round',t,t))
             for t in range(20,41)]
    return row, curve, detail


def _delay_stats(values, event):
    # Censored observations stay in the recall denominator and never turn into zero-delay successes.
    delays = [v for v in values if v is not None]
    n = len(values)
    immediate = delays.count(0)
    two = immediate + delays.count(1)
    return {event+'_'+k:v for k,v in dict(
        first_n=immediate, first_pct=100*immediate/n,within2_n=two,within2_pct=100*two/n,
        ever_n=len(delays), censored_n=n-len(delays), mean_delay_detected=mean(delays) if delays else None,
        max_delay_detected=max(delays,default=None)).items()}


def wave_report(log,cfg,identity):
    waves,ctl = cohorts(cfg,True)
    endpoint = {}
    for name, ids in [('wave1',waves[16]),('wave2',waves[26]),('all',IDS),('control',ctl)]:
        endpoint.update(_group_metrics(log,ids,'r40',name,40,40))
    endpoint.update(_controls(log,ctl,'r1_40',1,40))
    endpoint.update(_controls(log,ctl,'r16_40',16,40))
    details, rows = [], []
    for onset, ids in sorted(waves.items()):
        # The client can belong to only one wave. Follow it through R40.
        last = 25 if onset == 16 else 40
        row = dict(identity,onset=onset,phase_end=last,wave_n=len(ids),
                   subjects=' '.join(sorted(ids,key=int)),
                   eligible_at_onset=events(log,ids,'eligible',onset,onset),
                   **_controls(log,ctl,'phase',onset,last),**endpoint)
        members = []
        for i in sorted(ids,key=int):
            x = dict(identity,onset=onset,client=int(i),rho=log[onset][i]['rho'],
                     eligible_at_onset=log[onset][i]['eligible'],
                     deferred_at_onset=log[onset][i].get('deferred',False),
                     r40_pre_pct=macro(log,[i],'pre',40),r40_post_pct=macro(log,[i],'post',40))
            for field,kind in [('triggered','alarm'),('proxy_reset_queued','reset'),('migrated','move')]:
                first = next((t for t in range(onset,41) if log[t][i][field]),None)
                x[kind+'_round'] = first
                x[kind+'_delay'] = None if first is None else first-onset
            members.append(x)
        for kind in ('alarm','reset','move'):
            row.update(_delay_stats([m[kind+'_delay'] for m in members],kind))
        rows.append(row)
        details.extend(members)
    return rows, details


def _groups(rows):
    grouped = {}
    for row in rows:
        key = (row['dataset'],row['scope'],row.get('onset'),row['rule'])
        grouped.setdefault(key,[]).append(row)
    return grouped


def _summary(rows):
    result=[]
    for (ds,scope,onset,rule), cells in _groups(rows).items():
        for field,value in cells[0].items():
            if field in ('rep','onset','phase_end') or isinstance(value,str):
                continue
            xs=[x[field] for x in cells if x[field] is not None]
            result.append(dict(dataset=ds,scope=scope,onset=onset,rule=rule,metric=field,
                               replicates=len(cells),n=len(xs),mean=mean(xs) if xs else None,
                               std=stdev(xs) if len(xs)>1 else None,min=min(xs,default=None),
                               max=max(xs,default=None)))
    return result


def _paired(rows):
    result = []
    for row in rows:
        if row['rule']=='direction':
            continue
        keys = ('dataset','scope','rep','onset')
        ref, = [r for r in rows if r['rule']=='direction' and all(r.get(k)==row.get(k) for k in keys)]
        diffs={}
        for k,v in row.items():
            if k in keys or k=='phase_end' or isinstance(v,str):
                continue
            label=k[:-4]+'_pp' if k.endswith('_pct') else k+'_diff'
            diffs[label] = None if v is None or ref[k] is None else v-ref[k]
        result.append(dict(dataset=row['dataset'],scope=row['scope'],rep=row['rep'],onset=row.get('onset'),
                           rule=row['rule']+' - direction',**diffs))
    return result


def _report(control, detail, waves):
    lines = ['## 23C　跨簇确认与双波漂移', '',
             '### HAR 的 R21 终态分叉', '',
             '两条保护分支从 R22 生效。首次跨簇建议保留报警，不重置代理，分数照常进入滚动窗。'
             '紧接着一轮再次报警时，按该轮方向执行。未重复报警则取消待确认状态，同簇报警照常复位。'
             'Margin 只延后第一、第二名差距小于 0.05 的跨簇建议，属于探索性对照。', '',
             '表中准确率单位为 %，均为等权客户端宏平均。先按每个重复计算，再在同一重复组内等权平均。'
             '报警和迁移为总人次。rep3–4 独立报告。', '',
             '|重复|策略|R22 对照报警/合格|R22 对照误迁|R23 对照 Pre|R22–40 漂移 Pre/Post|'
             'R22–40 对照 Pre/Post|R22–40 全体 Pre/Post|R22–40 对照误迁|',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    labels={'direction':'Base','confirm2_cross':'Cross','confirm2_margin005':'Margin'}
    def pair(cells,k):
        return '/'.join(f'{mean(x[k+"_"+side+"_pct"] for x in cells):.2f}' for side in ('pre','post'))
    for (_,scope,_,rule),cells in _groups(control).items():
        def total(k):
            return sum(x[k] for x in cells)
        fields=[scope,labels[rule],f"{total('r22_control_alarms')}/{total('r22_control_eligible')}",
                str(total('r22_control_moves')),f"{mean(x['r23_control_pre_pct'] for x in cells):.2f}"]
        fields += [pair(cells,'r22_40_'+k) for k in ('shift','control','all')]
        fields.append(str(total('r22_40_control_moves')))
        lines.append('|'+'|'.join(fields)+'|')
    lines.extend(['','rep0 对照组 #13、#17、#19 的 R22 实际迁移客户端如下。',''])
    for rule in labels:
        cells=[x for x in detail if x['rep']==0 and x['rule']==rule and x['client'] in (13,17,19)]
        moved='、'.join('#'+str(x['client']) for x in cells if x['r22_migrated']) or '无'
        later=sum(x['r23_40_migrations'] for x in cells)
        lines.append(f"- {labels[rule]} 在 R22 迁移的客户端为 {moved}，这三人在 R23–40 共迁移 {later} 人次。")
    lines.extend(['','[分叉逐次结果](tables/control_confirm2.csv) · [逐轮对照准确率](tables/control_confirm2_rounds.csv)'
                  ' · [R22 逐人明细](tables/control_confirm2_clients.csv) · [配对差值](tables/control_confirm2_paired.csv)',
                  '','### 全参与双波漂移','',
                  '每组 R16 有 4 人漂移，R26 另有 5 人。分母为该波全部漂移者，包括当轮尚不满足检测条件的人。'
                  '报警、触发重置与实际改簇分别计数。延迟从本人的漂移轮起算至 R40，'
                  '无事件者计入未检出人数，延迟均值仅计算有事件者。对照组固定为全程未漂移的 21 人。', '',
                  '|数据集|策略|漂移轮|首轮报警|两轮内报警|两轮内重置|两轮内迁移|平均报警延迟|未报警|'
                  '阶段对照误报/合格|阶段对照误迁|R40 本波 Pre/Post|R40 全体 Pre/Post|',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for (ds,scope,t,rule),cells in _groups(waves).items():
        def total(k):
            return sum(x[k] for x in cells)
        n=total('wave_n')
        freq=[f'{total(k)}/{n}' for k in ('alarm_first_n','alarm_within2_n','reset_within2_n','move_within2_n')]
        # Weight per-event delay by the number of observed events, not by the
        # number of client-round rows. The CSV also gives replicate summaries.
        d=sum((x['alarm_mean_delay_detected'] or 0)*x['alarm_ever_n'] for x in cells)
        delay=f"{d/total('alarm_ever_n'):.2f}" if total('alarm_ever_n') else '—'
        fields=[('HAR' if ds=='har' else 'CIFAR-10')+' '+scope,labels[rule],f'R{t}',*freq,delay,
                str(total('alarm_censored_n')),f"{total('phase_control_alarms')}/{total('phase_control_eligible')}",
                str(total('phase_control_moves')),pair(cells,'r40_wave1' if t==16 else 'r40_wave2'),pair(cells,'r40_all')]
        lines.append('|'+'|'.join(fields)+'|')
    lines.extend(['','阶段对照统计分别取 R16–25 和 R26–40。两行中的全体 R40 指标来自同一轨迹。'
                  '两轮内包括漂移当轮及其下一轮，平均报警延迟按检出人数加权。'
                  '迁移次数只反映动作，不判定是否迁入正确域。','',
                  '[双波逐次结果](tables/staggered_confirm2.csv) · [逐人延迟](tables/staggered_confirm2_clients.csv)'
                  ' · [配对差值](tables/staggered_confirm2_paired.csv)'])
    return '\n'.join(lines)


def _same_start(ref,receipt):
    for key in ('r1_uploads_sha256','r1_clusters_sha256','initial_model_sha256','lock_sha256'):
        check(ref[key] == receipt[key], 'paired assignment '+key)


def _fork(base, cfg, log, receipt, witness):
    # Full historical R21 checkpoints were not persisted by Step 21. Verify the
    # historical prefix bytes, then the replicated state fingerprints and R22
    # witness. The offline reader does not claim to reconstruct neural tensors.
    ref_log, ref_cfg, ref_receipt = base
    for k in ('r21_inputs_sha256', 'r21_clients_sha256'):
        check(receipt[k] == ref_receipt[k], 'changed '+k)
    check(cfg['r20_state_sha256'] == ref_cfg['r20_state_sha256'] and
          cfg['r20_clients_sha256'] == ref_cfg['shared_clients_sha256'], 'R20 reference')
    if 'r22_witness_sha256' in cfg:
        check(cfg['r22_witness_sha256'] == witness, 'R22 witness')
    if 'r21_state_sha256' in ref_cfg:
        check(ref_cfg['r21_state_sha256'] == cfg['r21_state_sha256'] == ref_cfg['r21_replay_sha256'],
              'holdout R21 hash')
    # R22 routing may differ but all local measurements up through the alarm
    # and candidate calculations must still be identical to the base.
    keys = ('pre','post','training','triggered','eligible','source_cluster','cost','threshold',
            'direction_cosine','candidate_similarities','candidate_residuals','transport_cost')
    for i, p in log[22].items():
        check(all(p[k] == ref_log[22][i][k] for k in keys),'changed R22 observation #'+i)


def analyze(root: Path, out: Path):
    root, out = Path(root), Path(out)
    controls, curves, persons, waves, delays = [], [], [], [], []
    receipts, forks, rosters = {}, {}, {}
    for rep in range(5):
        section = 'rep0–2' if rep<3 else 'rep3–4'
        stem = f'har-r{rep}-clusflot-'
        ref = (root/'frozen' if rep<3 else root)/'results'/(stem+'base')
        witness = digest((ref/'clients.jsonl').read_bytes().splitlines(keepends=True)[21])
        base = inspect_run(root,ref,'har',rep,'base',False,archive=rep<3)
        hashes=set()
        for v, rule in RULES.items():
            name = stem+v
            log,cfg,receipt = (base if v=='base' else
                               inspect_run(root,root/'results'/name,'har',rep,v,False))
            if v!='base':
                _same_start(base[2],receipt)
                check(cfg['guard']==rule and cfg['guard_start']==22 and cfg['variant']==v,
                      name+' fork settings')
                _fork(base,cfg,log,receipt,witness)
                hashes.add(receipt['r21_state_sha256'])
            identity=dict(dataset='har',scope=section,rep=rep,rule=rule,run=name)
            row, curve, detail = control_report(log,cfg,identity)
            controls.append(row)
            curves.extend(curve)
            persons.extend(detail)
            receipts[name]=receipt
        check(len(hashes)==1,stem+' common guarded R21 fork')
        forks[str(rep)]=dict(r21_state_sha256=hashes.pop(),r21_clients_sha256=base[2]['r21_clients_sha256'],
                             r22_directional_sha256=witness,
                             evidence='historical prefix + replay' if rep<3 else 'independent holdout + replay')
    for ds,rep in [('har',r) for r in range(3)]+[('cifar',0)]:
        stem=f'{ds}-r{rep}-clusflot-'
        if ds=='cifar':
            original = root/'frozen/results/cifar-r0-clusflot-two'
            _, prev_cfg, ref = inspect_run(root,original,ds,rep,'base',True,archive=True)
        else:
            ref = receipts[stem+'base']
        for v,rule in RULES.items():
            key = 'wave' if v=='base' else 'wave_'+v
            name = stem+key
            log,cfg,receipt = inspect_run(root,root/'results'/name,ds,rep,v,True)
            check(cfg['guard_start']==1 and cfg['variant']==key and
                  cfg['guard']==('base' if v=='base' else rule), name+' full guard settings')
            _same_start(ref,receipt)
            check(rosters.setdefault(stem+'wave',cfg['shifts'])==cfg['shifts'],name+' wave lock')
            if ds=='cifar':
                check(cfg['shifts']==prev_cfg['shifts'],name+' archived roster')
                if v=='base':
                    check(receipt['clients_sha256']==ref['clients_sha256'],name+' archived log')
            identity=dict(dataset=ds,scope='rep0' if ds=='cifar' else 'rep0–2',rep=rep,rule=rule,run=name)
            rows, details = wave_report(log,cfg,identity)
            waves.extend(rows)
            delays.extend(details)
            receipts[name]=receipt
    check(len(receipts)==27 and len(curves)==315 and len(persons)==315 and len(delays)==108, 'coverage')
    focal={rule:{str(x['client']):dict(migrated=x['r22_migrated'],deferred=x['r22_deferred'],
                                       subsequent_moves=x['r23_40_migrations'])
                 for x in persons if x['rep']==0 and x['rule']==rule and x['client'] in (13,17,19)}
           for rule in RULES.values()}
    check(all(x['migrated'] for x in focal['direction'].values()),'anchor clients')
    out.mkdir(exist_ok=True,parents=True)
    for name, rows, people in [('control_confirm2',controls,persons),('staggered_confirm2',waves,delays)]:
        pairs=_paired(rows)
        for suffix,data in [('',rows),('_clients',people),('_paired',pairs),
                            ('_summary',_summary(rows)),('_paired_summary',_summary(pairs))]:
            write(out/(name+suffix+'.csv'),data)
    write(out/'control_confirm2_rounds.csv',curves)
    audit=dict(passed=True,runs=receipts,participant_rounds=len(receipts)*40*30,
               control_runs=15,wave_runs=12,forks=forks,rep0_r22_focal=focal,
               wave_rosters=rosters,holdout_reps=[3,4],exploratory_rule=RULES['margin'],
               delay_definition='from onset through R40, conditional on observed event',
               checkpoint_proof='server replay SHA equality checked against immutable prefix and R22 witness')
    return _report(controls,persons,waves),audit
