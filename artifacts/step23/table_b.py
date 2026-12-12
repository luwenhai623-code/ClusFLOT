"""Step 23B. Audit R20 forks and score directional vs non-source residual routing.

Run offline with the standard library. Destination replay takes only the source,
routing rule and fresh scores. The domain permutation is for evaluation only.
"""
from __future__ import annotations

import csv
from hashlib import sha256
from itertools import combinations, permutations
import json
import math
from pathlib import Path
from statistics import mean, pstdev, stdev

if __package__:
    from .table_a import IDS, REPS, _load_checks, close, digest, read, signature, write
else:
    from table_a import IDS, REPS, _load_checks, close, digest, read, signature, write

MATCH = "min_nonsrc_matched"
ALL = "min_nonsrc_all"
RULES = ("base", MATCH, ALL, "stay")
LABELS = dict(zip(RULES, ("Directional", "Matched", "All", "Stay")))
METHODS = {"clusflot": "Unified", "prefix": "Prefix"}
DS = {"har": "HAR", "cifar": "CIFAR-10"}
SHARED = ("r20_state_sha256", "shared_clients_sha256", "r21_inputs_sha256")
INPUTS = ("r21_upload_sha256", "triggered", "threshold", "cost", "direction_cosine",
          "source_cluster", "candidate_similarities", "candidate_residuals")
GROUPS = ("shift", "control", "all")
ACC = tuple(f"{when}_{g}_{side}_pct" for when in ("r22", "r22_40", "r40")
            for g in GROUPS for side in ("pre", "post") if when != "r22" or side == "pre")
EVENTS = ("r21_shift_alarms", "r21_shift_moves", "r21_shift_need", "r21_shift_arrived",
          "r21_shift_wrong_exit", "r21_shift_at_target", "r21_shift_wrong_move",
          "r21_shift_wrong_stay", "r21_shift_missed", "r21_control_moves", "r21_control_wrong_exit",
          "r21_all_moves", "r21_all_wrong_exit", "r21_40_control_alarms", "r21_40_control_moves",
          "r21_40_control_unique_movers", "r21_40_control_wrong_exit")
METRICS = ACC + EVENTS


def check(ok, reason):
    if not ok:
        raise ValueError("23B " + reason)


def mapping(pairs):
    """R20 Hungarian-equivalent 3! search. Keep the Step 19 lexicographic tie rule."""
    table = [[pairs.count((c, d)) for d in range(3)] for c in range(3)]
    scores = {m: sum(table[c][m[c]] for c in range(3)) for m in permutations(range(3))}
    best = max(scores.values())
    optima = [m for m in scores if scores[m] == best]
    target = [optima[0].index(d) for d in range(3)]
    ambiguous = [len({m.index(d) for m in optima}) > 1 or
                 any(table[c][d] <= table[c][j] for j in range(3) if j != d)
                 for d, c in enumerate(target)]
    return dict(counts_cluster_by_domain=table, matched=best, optimal_count=len(optima),
                target_by_domain=target, ambiguous_by_domain=ambiguous)


def decide(rule, t, src, sims, residuals):
    """Recompute an alarm decision with source priority on directional ties."""
    check(rule in RULES and src in (0, 1, 2), "unknown policy / source")
    check(set(sims) == set(residuals) == {"0", "1", "2"} and
          all(math.isfinite(x) for x in (*sims.values(), *residuals.values())), "candidate scores")
    other = [k for k in range(3) if k != src]
    directional = max([src] + other, key=lambda k: sims[str(k)])
    if t <= 20 or rule == "base":
        return directional
    if rule == "stay" or (t == 21 and rule == MATCH and directional == src):
        return src
    return min(other, key=lambda k: residuals[str(k)])


def signal_hash(people):
    obj = {i: [p[k] for k in INPUTS] for i, p in people.items()}
    raw = (json.dumps(obj, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
    return sha256(raw).hexdigest()


def _event(p, t, rule, history, last, cluster, cfg, tag):
    src, dst = p["source_cluster"], p["cluster"]
    check(src == cluster and dst in (0, 1, 2), tag + " state continuity")
    score = .5 * (p["transport_cost"] + 1. - p["direction_cosine"])
    check(p["score_kind"] == "composite" and math.isfinite(score), tag + " score")
    close(p["cost"], score, tag + " cost")
    age = 3 if not last else t - last - 1
    check(p["migration_age"] == age and p["reset_applied"] is (age == 0), tag + " reset age")
    close(p["dispatch_alpha"], .9 if age == 0 else cfg["alpha"], tag + " dispatch")
    if len(history) < 5:
        check(p["threshold"] is None, tag + " short history")
    else:
        mu = mean(history)
        close(p["threshold"], mu + 2 * max(pstdev(history), .08*mu, 1.e-6), tag + " threshold")
    eligible = len(history) == 5 and age >= 3
    alarm = eligible and p["cost"] > p["threshold"]
    moved = t > 1 and src != dst
    check(p["triggered"] is alarm and p["proxy_reset_queued"] is alarm and
          p["eligible"] is eligible and p["migrated"] is moved, tag + " alarm/migration")
    expected_rule = "direction" if t <= 20 or rule == "base" else rule
    check(p["rule"] == expected_rule, tag + " routing rule")
    if alarm:
        selected = decide(rule, t, src, p["candidate_similarities"], p["candidate_residuals"])
        check(dst == selected, tag + " destination")
    else:
        check(not moved, tag + " movement without alarm")
    active = cfg["arm"] == "clusflot"
    periodic = (t - 1) % 5 == 0
    expected = (2 if cfg["dataset"] == "har" else 4) * (3 if alarm else int(periodic)) if active else 0
    check(p["ot_active"] is active and p["scheduled"] is periodic and p["emd_solves"] == expected,
          tag + " OT schedule")
    return ([], t, dst) if alarm else ((history + [p["cost"]])[-5:], last, dst)


def _client(p, i, t, cfg, sizes, tag):
    shift = int(i) in cfg["shifted_subjects"]
    domain = cfg["initial_label_offsets" if t <= 20 else "post_shift_label_offsets"][i]
    check(p["label_offset"] == domain and p["rho"] == cfg["pruning_rates"][i]
          and p["in_shift_group"] is shift and p["shifted"] is (shift and t >= 21), tag + " lock")
    tr = p["training"]
    n, k = tr["samples"], p["pre"]["samples"]
    if cfg["dataset"] == "har":
        check((n,k) == sizes[i], tag + " clean counts")
    check(tr["examples_seen"] == 3*n and tr["steps"] == 3*math.ceil(n/cfg["batch_size"]) and
          tr["rho"] == p["rho"] and tr["migration_age"] == p["migration_age"], tag + " budget")
    gamma = min(1., p["migration_age"]/3)
    close(tr["gamma_mig"], gamma, tag + " gamma")
    close(tr["sar_weight"], cfg["sar_lambda"]*gamma*p["rho"], tag + " SAR")
    for side in ("pre", "post"):
        v = p[side]
        check(v["samples"] == k and type(v["correct"]) is int and 0 <= v["correct"] <= k and
              math.isfinite(v["loss"]), tag + " counts")
        close(v["accuracy"], v["correct"]/k, tag + " accuracy")
    return dict(pre=p["pre"]["correct"]/k, post=p["post"]["correct"]/k,
                domain=domain, shift=shift, src=p["source_cluster"], dst=p["cluster"],
                moved=p["migrated"], alarm=p["triggered"], rho=p["rho"])


def _trajectory(root, meta, ds, m, rep, rule, reference):
    mod, receipt, env, code, _, sizes, _ = meta
    key = f"{ds}-r{rep}-{m}-{rule}"
    old = rule in ("base", "stay")
    folder = (root / "frozen" if old else root) / "results" / key
    cfg = read(folder / "config.json")
    summary = read(folder / "summary.json")
    files = {f: digest(folder/f) for f in ("config.json", "clients.jsonl", "rounds.csv")}
    check(files == summary["files"], key + " summary checksums")
    files["summary.json"] = digest(folder / "summary.json")
    if old:
        check(all(h == receipt[f"results/{key}/{f}"] for f,h in files.items()), key + " old log receipt")
    f = root / "frozen/locks" / ds / f"rep{rep}.json"
    lock = read(f)
    vision = ds == "cifar"
    expected = dict(dataset=ds, seed=rep+42, rep=rep, lock_sha256=digest(f), environment=env,
                    arm=m, variant=rule, files=code, alpha=.7 if vision else .5,
                    evaluation="test", center=True, scenario="feature-drift" if vision else "drift",
                    optimizer="sgd" if vision else "adam", lr=.01 if vision else .002,
                    batch_size=128 if vision else 64, rounds=40, local_epochs=3, drift_after=20,
                    sar_lambda=.01 if vision else 0., score="composite", q=1., method="clusflot")
    if not vision:
        expected.update(manifest_sha256=mod.CLEAN, validation_sha256=mod.VALID)
    if not old:
        expected.update(step="23B", rule_from_r21=rule,
                        intervention_sha256=digest(root / "mech23.py"),
                        selection_step23_sha256=digest(root / "results/selection/selection_step23.json"),
                        reference_sha256=digest(root / "reference23.json"),
                        base_departures=reference["departures"],
                        directional_r21_clients_sha256=reference["r21_clients_sha256"],
                        directional_r22_witness_sha256=reference["r22_row_sha256"])
        check(cfg["directional_r21_state_sha256"] == cfg["directional_r21_replay_sha256"] and
              len(cfg["directional_r21_state_sha256"]) == 64, key + " replay state")
    for k in ("pruning_rates", "initial_label_offsets", "post_shift_label_offsets", "shifted_subjects"):
        expected[k] = lock[k]
    for k, v in expected.items():
        check(cfg[k] == v, key + " " + k)
    fingerprints = {k:cfg[k] for k in (*SHARED, "initial_model_sha256", "lock_sha256")}
    check(all(len(h) == 64 and h == reference[k] for k,h in fingerprints.items()), key + " frozen inputs")
    raw = (folder/"clients.jsonl").read_bytes().splitlines(keepends=True)
    with (folder/"rounds.csv").open(newline="", encoding="utf-8-sig") as stream:
        csvrows = list(csv.DictReader(stream))
    check(len(raw) == len(csvrows) == 40 and sha256(b"".join(raw[:20])).hexdigest()
          == cfg["shared_clients_sha256"], key + " R1-20 record hash")
    state = {i: ([], 0, 0) for i in IDS}
    series = {}
    rounds = []
    for t, (line,row) in enumerate(zip(raw,csvrows), 1):
        log = json.loads(line)
        people = log["clients"]
        tag = f"{key} R{t}"
        check(log["round"] == t == int(row["round"]) and set(people) == set(IDS)
              and row["after_shift"] == str(t>20), tag + " roster")
        if t == 21:
            check(signal_hash(people) == cfg["r21_inputs_sha256"], tag + " inputs")
            fingerprints["r21_train_eval_sha256"] = signature({
                i:[p[k] for k in ("pre","post","training")] for i,p in people.items()})
        data = {}
        for i,p in people.items():
            here = tag + " #" + i
            data[i] = _client(p,i,t,cfg,sizes["test"],here)
            state[i] = _event(p,t,rule,*state[i],cfg,here)
        series[t] = data
        total = (sum(p["training"]["samples"] for p in people.values()),
                 sum(p["pre"]["samples"] for p in people.values()))
        check(total == ((50000,10000) if vision else (7954,1985)), tag + " pool size")
        check(sum(x["moved"] for x in data.values()) == int(row["migrated"]) and
              sum(x["alarm"] for x in data.values()) == int(row["triggered"]) and
              sum(p["emd_solves"] for p in people.values()) == int(row["actual_emd"]) == int(row["emd_solves"]),
              tag + " events")
        fractions = {f"{g}_{s}":mean(p[s] for p in data.values() if g=="all" or p["shift"] == (g=="shift"))
                     for g in GROUPS for s in ("pre","post")}
        for stat, col in (("all_pre","macro_accuracy_pre"), ("all_post","macro_accuracy"),
                          ("shift_pre","shift_group_accuracy_pre"), ("shift_post","shift_group_accuracy"),
                          ("control_post","control_accuracy")):
            close(fractions[stat],row[col],tag + " " + col)
        sec = float(row["dispatch_s"]) + float(row["receive_s"])
        close(sec,row["server_s"],tag + " clock")
        check(math.isfinite(sec) and sec > 0, tag + " timing")
        rounds.append(dict(round=t, **fractions, server_s=sec, emd=int(row["actual_emd"])))
    close(summary["accuracy"],rounds[-1]["all_post"],key + " summary accuracy")
    close(summary["mean_post_21_40"],mean(x["all_post"] for x in rounds[20:]),key + " summary mean")
    close(summary["server_mean_s"],mean(x["server_s"] for x in rounds),key + " server clock")
    check(sum(x["emd"] for x in rounds) == summary["actual_emd"], key + " summary EMD")
    return series, rounds, dict(fingerprints=fingerprints, files=files, source="Step21-22" if old else "Step23")


def _diagnose(series, rounds, target):
    """Keep correct arrivals, exits from the right cluster and all control changes distinct."""
    clients = []
    for i in IDS:
        p = series[21][i]
        d = p["domain"]
        k = target["target_by_domain"][d]
        need, hit = p["src"] != k, p["dst"] == k
        tail = [series[t][i] for t in range(21,41)]
        clients.append(dict(client=int(i), shift=p["shift"], rho=p["rho"], domain_after=d,
                            target=k, ambiguous=target["ambiguous_by_domain"][d],
                            source=p["src"], destination=p["dst"], alarm=p["alarm"], move=p["moved"],
                            need=need, at_target=hit, arrived=need and hit,
                            wrong_exit=not need and not hit, wrong_move=need and not hit and p["moved"],
                            wrong_stay=need and not hit and p["alarm"] and not p["moved"],
                            missed=need and not p["alarm"], r21_40_alarms=sum(x["alarm"] for x in tail),
                            r21_40_moves=sum(x["moved"] for x in tail),
                            r21_40_wrong_exit=sum(x["src"] == k and x["dst"] != k for x in tail)))
    stats = {}
    for k in ACC:
        prefix, group, side, _ = k.rsplit("_",3)
        xs = rounds[21:] if prefix == "r22_40" else [rounds[int(prefix[1:])-1]]
        stats[k] = 100*mean(x[group+"_"+side] for x in xs)
    shift = [x for x in clients if x["shift"]]
    control = [x for x in clients if not x["shift"]]
    check(len(shift) == 9 and len(control) == 21, "event denominator")
    for name, xset in (("all",clients),("control",control),("shift",shift)):
        stats[f"r21_{name}_moves"] = sum(x["move"] for x in xset)
        stats[f"r21_{name}_wrong_exit"] = sum(x["wrong_exit"] for x in xset)
    stats["r21_shift_alarms"] = sum(x["alarm"] for x in shift)
    for k in ("need","arrived","at_target","wrong_move","wrong_stay","missed"):
        stats["r21_shift_"+k] = sum(x[k] for x in shift)
    check(stats["r21_shift_need"] == sum(stats["r21_shift_"+k] for k in
          ("arrived","wrong_move","wrong_stay","missed")), "R21 outcome partition")
    for k in ("alarms","moves","wrong_exit"):
        stats["r21_40_control_"+k] = sum(x["r21_40_"+k] for x in control)
    stats["r21_40_control_unique_movers"] = sum(x["r21_40_moves"] > 0 for x in control)
    return {k:stats[k] for k in METRICS}, clients


def _departures(people):
    return [p["client"] for p in people if p["move"]]


def _same_fork(base, other, base_people, people, rule, key):
    check(base["fingerprints"] == other["fingerprints"], key + " shared hashes")
    check([x["client"] for x in people if x["alarm"]] == [x["client"] for x in base_people if x["alarm"]],
          key + " changed R21 alerts")
    if rule == MATCH:
        check(_departures(people) == _departures(base_people), key + " changed departure set")
    if rule == ALL:
        check(_departures(people) == [x["client"] for x in people if x["alarm"]], key + " missing exit")


def _delta(k):
    return k[:-4] + "_pp" if k in ACC else k + "_diff"


def _summaries(rows, paired=False):
    groups = {}
    for x in rows:
        k = x["dataset"], x["method"], x["policy"]
        group = groups.setdefault(k,{})
        check(x["rep"] not in group, "duplicate replicate")
        group[x["rep"]] = x
    out = []
    for (ds,m,policy), group in groups.items():
        check(set(group) == set(REPS), "incomplete triplet")
        for k in METRICS:
            field = _delta(k) if paired else k
            xs = [group[r][field] for r in REPS]
            out.append(dict(dataset=ds, method=m, policy=policy, metric=field, rep0=xs[0], rep1=xs[1],
                            rep2=xs[2], mean=mean(xs), std=stdev(xs), min=min(xs), max=max(xs)))
    return out


def _report(rows, pairs, mappings):
    def score(xs, k):
        return f"{mean(x[k] for x in xs):.2f}"

    def groups(xs, prefix, suffix):
        return " / ".join(score(xs, f"{prefix}_{g}_{suffix}_pct") for g in GROUPS)

    def total(xs, k):
        return sum(x[k] for x in xs)

    lines = ["## 23B · 目标簇选择对照", "",
             "两套数据、两种映射各做三次重复。12 组分叉均与冻结记录的 R20 状态、前 20 轮客户端日志及 R21 决策输入哈希一致。"
             "Matched 只在 R21 锁定 Directional 实际迁出的同一批人，随后每次报警都迁往残差最小的其他簇。"
             "All 从 R21 起每次报警均按非源最小残差迁移。Stay 只重置。", "",
             "各准确率单元格按漂移组 / 对照组 / 全体排列，单位为 %，取三次重复的等权均值。", "",
             "| 数据 | 映射 | 选簇 | R22 Pre | R22–40 Pre | R22–40 Post | R40 Pre | R40 Post |",
             "|---|---|---|---|---|---|---|---|"]
    summaries = []
    for ds in DS.values():
        for m in METHODS.values():
            for policy in RULES:
                xs = [x for x in rows if (x["dataset"],x["method"],x["policy"]) == (ds,m,policy)]
                k = f"| {ds} | {m} | {LABELS[policy]} |"
                cols = [(t,s) for t in ("r22","r22_40","r40") for s in ("pre","post")
                        if t != "r22" or s == "pre"]
                lines.append(k + " " + " | ".join(groups(xs,t,s) for t,s in cols) + " |")
                n = total(xs, "r21_shift_need")
                exits = f"{total(xs,'r21_shift_wrong_exit')}/{27-n}" if n < 27 else "0（无人已在目标簇）"
                summaries.append(f"{k} {total(xs,'r21_shift_arrived')}/{n} | {exits} | "
                                 f"{total(xs,'r21_shift_at_target')}/27 | {total(xs,'r21_all_moves')} | "
                                 f"{total(xs,'r21_40_control_moves')} | {total(xs,'r21_40_control_wrong_exit')} |")
    ambiguous = sum(any(v["ambiguous_by_domain"]) for v in mappings.values())
    lines.extend(["", "R20 用 3! 个排列做事后最优域匹配，固定至 R40。"
                  f"12 组中 {ambiguous} 组有并列最优映射或对应簇的唯一众数与分配域不一致，"
                  "详见 [域匹配记录](tables/routing_nonsrc_mapping.json)。"
                  "下表合计三次重复。正确到达只计原先需要换簇的漂移者，误迁出只计原先已在目标簇的漂移者。"
                  "对照组改簇按未注入漂移的全部改簇人次计，另列其中离开正确目标簇的人次。", "",
                  "| 数据 | 映射 | 选簇 | R21 正确到达/需迁 | R21 误迁出/无需迁 | R21 漂移组在目标簇 | "
                  "R21 全员改簇 | R21–40 对照改簇 | 其中离开正确簇 |", "|---|---|---|---:|---:|---:|---:|---:|---:|",
                  *summaries, "", "主对照为 Directional 减 Matched。差值按每次重复独立计算，单位为百分点。", "",
                  "| 数据 | 映射 | R22 漂移 Pre（rep0 / rep1 / rep2） | R22 漂移 Pre 平均 ± 样本标准差 | "
                  "R22–40 漂移 Post 平均 ± 样本标准差 | R40 全体 Post 平均 ± 样本标准差 |",
                  "|---|---|---:|---:|---:|---:|"])
    for ds in DS.values():
        for m in METHODS.values():
            xs = [x for x in pairs if (x["dataset"],x["method"],x["left"],x["right"]) == (ds,m,"base",MATCH)]
            vals = " / ".join(f"{x['r22_shift_pre_pp']:+.2f}" for x in xs)
            fmt = []
            for col in ("r22_shift_pre_pp","r22_40_shift_post_pp","r40_all_post_pp"):
                v = [x[col] for x in xs]
                fmt.append(f"{mean(v):+.2f} ± {stdev(v):.2f}")
            lines.append(f"| {ds} | {m} | {vals} | " + " | ".join(fmt) + " |")
    lines.extend(["", "[逐重复表](tables/routing_nonsrc.csv) · [六组配对差值](tables/routing_nonsrc_paired.csv) · "
                  "[逐人去向](tables/routing_nonsrc_r21.csv)。仅 R21 的迁出集合受约束，后续差值也包含后续路由、报警与重置的累积影响。"])
    return "\n".join(lines)


def analyze(root: Path, out: Path):
    root, out = Path(root), Path(out)
    meta = _load_checks(root)
    references = read(root/"reference23.json")
    rows, pairs, clients, runs, mappings = [], [], [], {}, {}
    for ds in DS:
        for m in METHODS:
            for rep in REPS:
                stem = f"{ds}-r{rep}-{m}"
                ref = references[stem+"-base"]
                common = dict(dataset=DS[ds], method=METHODS[m], rep=rep, seed=rep+42)
                cells = {}
                for rule in RULES:
                    key = stem+"-"+rule
                    series, rounds, rec = _trajectory(root, meta, ds, m, rep, rule, ref)
                    target = mapping([(p["dst"],p["domain"]) for p in series[20].values()])
                    check(mappings.setdefault(stem,target) == target, key + " R20 target mismatch")
                    stats, people = _diagnose(series,rounds,target)
                    if rule == "base":
                        base_people = people
                        check(_departures(people) == ref["departures"], key + " reference exits")
                    else:
                        _same_fork(runs[stem+"-base"],rec,base_people,people,rule,key)
                    rec["r21_departures"] = _departures(people)
                    runs[key] = rec
                    info = dict(**common, policy=rule, label=LABELS[rule], run=key)
                    rows.append(dict(**info, **stats, **rec["fingerprints"]))
                    clients.extend(dict(**info,**p) for p in people)
                    cells[rule] = stats
                for a,b in combinations(RULES,2):
                    pairs.append(dict(**common, policy=f"{a} - {b}", left=a, right=b,
                                      **{_delta(k):cells[a][k]-cells[b][k] for k in METRICS}))
    out.mkdir(parents=True,exist_ok=True)
    for name, data in (("",rows),("_summary",_summaries(rows)),("_paired",pairs),
                       ("_paired_summary",_summaries(pairs,True)),("_r21",clients)):
        write(out/("routing_nonsrc"+name+".csv"), data)
    (out/"routing_nonsrc_mapping.json").write_bytes((json.dumps(mappings,sort_keys=True,indent=2)+"\n").encode())
    return _report(rows,pairs,mappings), dict(passed=True, branches=12, reused=24, new=24,
              participant_rounds=1200*len(runs), three_frozen_hashes_equal=True, matched_departures_identical=True,
              all_alarms_depart_all_policy=True, paired_contrasts=len(pairs), runs=runs)
