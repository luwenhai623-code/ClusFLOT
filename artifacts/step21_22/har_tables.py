"""Step 21C. Offline, train-only SAR selection replay and paired UCI-HAR tables.

Only the frozen index files and the worker's saved logs are read. No network,
dataset, torch, device or external Python packages are needed for this report.
"""
from __future__ import annotations

import csv
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, pstdev, stdev

BASE = Path(__file__).resolve().parent
LOCKS = BASE / "locks" / "har"
IDS = tuple(str(i) for i in range(1, 31))
REPS = range(3)
GRID = {"val00": 0., "val01": .01, "val10": .1, "val100": 1.}
TUNED = ("clusflot", "prefix")
NAMES = {"heterofl": "HeteroFL", "fedrolex": "FedRolex", "mscfl": "MSCFL",
         "subflot": "SubFLOT", "prefix": "Clustered-Prefix", "clusflot": "ClusFLOT-Unified"}
CLEAN = "634a02ad6637be1aa72c0980a21512c2099b9b92a85da31c5576791096656e46"
VALID = "9229cf4864c84187e7421494c1284ba6baa448417449d020c2735e97e406366d"
PROOF = "cba1b4002685b706a163172fa5ad74822424f59ee6cfaaaf3dc78c643ca8d8ea"


def require(cond, why):
    if not cond:
        raise ValueError("HAR 21C: " + why)


def close(a, b, where):
    require(math.isclose(float(a), float(b), abs_tol=1e-11, rel_tol=1e-11),
            f"{where}: {a} vs {b}")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def csv_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def frozen_inputs():
    outer, inner, audit = BASE / "har_split_clean.json", LOCKS / "validation.json", LOCKS / "audit.json"
    require([digest(p) for p in (outer, inner, audit)] == [CLEAN, VALID, PROOF], "manifest or audit hash")
    proof = read(audit)
    require(proof["passed"] and proof["subjects_all_six_both"] == 30 and
            proof["parsed_outer_test_rows"] == proof["parsed_outer_gap_rows"] == 0 and
            not any(proof["global_exact_match_check"].values()), "train-only audit")
    clean, validation = read(outer)["clients"], read(inner)["clients"]
    sizes = {"val": {}, "test": {}}
    for i in IDS:
        tr, va = clean[i], validation[i]
        require(sorted(va["train_indices"] + va["validation_indices"] + va["gap_indices"])
                == tr["train_indices"] and len(va["gap_indices"]) == 12, f"validation roster {i}")
        require(set(tr["train_indices"]).isdisjoint(tr["gap_indices"] + tr["test_indices"]),
                f"held-out indices {i}")
        sizes["val"][i] = (len(va["train_indices"]), len(va["validation_indices"]))
        sizes["test"][i] = (len(tr["train_indices"]), len(tr["test_indices"]))
    require([tuple(map(sum, zip(*pool.values()))) for pool in sizes.values()] ==
            [(6164, 1430), (7954, 1985)], "split counts")
    plans = []
    for r in REPS:
        p = LOCKS / f"rep{r}.json"
        lock = read(p)
        rec = proof["replicates"][r]
        require(digest(p) == rec["assignment_sha256"] and lock["seed"] == 42 + r and
                lock["rep"] == r and lock["manifest_sha256"] == CLEAN and
                lock["validation_manifest_sha256"] == VALID, f"lock {r}")
        rates = lock["pruning_rates"]
        before = lock["initial_label_offsets"]
        after = lock["post_shift_label_offsets"]
        group = set(map(str, lock["shifted_subjects"]))
        require(set(rates) == set(before) == set(after) == set(IDS) and
                Counter(rates.values()) == {0: 8, .25: 8, .5: 7, .75: 7} and
                Counter(before.values()) == {0: 10, 1: 10, 2: 10} and
                Counter(before[i] for i in group) == {0: 3, 1: 3, 2: 3} and
                all(after[i] == (before[i] + int(i in group)) % 3 for i in IDS) and
                sum(rates[i] == .75 for i in group) == rec["shifted_narrow"], f"assignment {r}")
        plans.append(lock)
    require(len({s for p in plans for s in p["streams"].values()}) == 9, "stream collision")
    for k in ("pruning_rates", "initial_label_offsets", "shifted_subjects"):
        require(len({json.dumps(p[k], sort_keys=True) for p in plans}) == 3, "no redraw " + k)
    return plans, sizes, proof


def event(method, p, t, state, where):
    """Reconstruct the risk set. Initial assignment (MSCFL R2, others R1) is not a move."""
    alarm, eligible = False, False
    if method in TUNED:
        age = 3 if not state["last"] else t - state["last"] - 1
        require(p["migration_age"] == age, where + " age")
        close(p["dispatch_alpha"], .9 if age == 0 else .5, where + " alpha")
        history = state["history"]
        score = .5 * (p["transport_cost"] + 1. - p["direction_cosine"])
        close(p["cost"], score, where + " score")
        if len(history) == 5:
            mu = mean(history)
            threshold = mu + 2. * max(pstdev(history), .08 * mu, 1e-6)
            close(p["threshold"], threshold, where + " threshold")
            eligible = age >= 3
            alarm = eligible and score > p["threshold"]
        else:
            require(p["threshold"] is None, where + " early threshold")
        if alarm:
            state["last"] = t
            history.clear()
        else:
            history.append(score)
            del history[:-5]
    elif method == "mscfl":
        eligible = state["distance"] is not None
        if eligible:
            close(p["threshold"], 1.1 * state["distance"], where + " Hamming threshold")
            alarm = p["hamming_distance"] > p["threshold"]
        state["distance"] = p["hamming_distance"]
    moved = t > (2 if method == 'mscfl' else 1) and p["cluster"] != state["cluster"]
    require(p["triggered"] is alarm and p.get("eligible", eligible) is eligible and
            p["migrated"] is moved and (t == 1 or p["source_cluster"] == state["cluster"]),
            where + " alarm/migration")
    state["cluster"] = p["cluster"]
    return int(eligible), int(alarm), int(moved)


def cell(folder, lock, sizes, method, variant, expected_lambda):
    """Check all 1,200 client records and recompute round means from integer counts."""
    cfg = read(folder / "config.json")
    key = folder.name
    val, drift = variant in GRID, variant != "static"
    for k in ("seed", "pruning_rates", "initial_label_offsets", "post_shift_label_offsets", "shifted_subjects"):
        require(cfg[k] == lock[k], key + " " + k)
    for k in ("rep", "streams", "manifest_sha256", "archive_sha256", "validation_manifest_sha256"):
        if k in cfg:
            require(cfg[k] == lock[k], key + " " + k)
    settings = dict(optimizer="adam", batch_size=64, local_epochs=3, lr=.002, rounds=40, drift_after=20)
    for k, v in settings.items():
        if k in cfg:
            require(cfg[k] == v, key + " " + k)
    if method in TUNED:
        require(cfg["sar_lambda"] == expected_lambda, key + " selected lambda")
    lam = cfg["sar_lambda"] if method in (*TUNED, "subflot") else 0.
    with (folder / "rounds.csv").open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))
    require(len(rows) == 40, key + " rounds.csv")
    shifted = set(map(str, lock["shifted_subjects"]))
    narrow = [i for i in IDS if lock["pruning_rates"][i] == .75]
    groups = {"all": IDS, "shift": [i for i in IDS if i in shifted],
              "control": [i for i in IDS if i not in shifted], "narrow": narrow}
    state = {i: dict(last=0, history=[], distance=None, cluster=0) for i in IDS}
    series = {i: [] for i in narrow}
    curves, first, counts = [], {}, []
    active = method in (*TUNED, "mscfl")
    base = dict(rep=lock["rep"], seed=lock["seed"], method=method,
                scenario="validation" if val else "abrupt" if drift else "static",
                sar_lambda=lam, run=key)
    with (folder / "clients.jsonl").open(encoding="utf-8") as src:
        for t, (row, line) in enumerate(zip(rows, src, strict=True), 1):
            obj = json.loads(line)
            people = obj["clients"]
            tag = f"{key} R{t}"
            after = drift and t > 20
            require(obj["round"] == int(row["round"]) == t and set(people) == set(IDS)
                    and int(row["clients"]) == 30 and row["after_shift"] == str(after), tag + " roster")
            offsets = lock["post_shift_label_offsets" if after else "initial_label_offsets"]
            totals = Counter()
            for i, p in people.items():
                where = tag + " client " + i
                require(p["rho"] == lock["pruning_rates"][i] and p["label_offset"] == offsets[i]
                        and p["in_shift_group"] is (i in shifted)
                        and p["shifted"] is (after and i in shifted), where + " allocation")
                n, m = sizes[i]
                training = p["training"]
                require(training["samples"] == n and training["examples_seen"] == 3*n
                        and training["steps"] == 3*math.ceil(n/64) and
                        all(math.isfinite(training[k]) for k in ("loss", "ce_loss", "sar_loss")),
                        where + " training budget")
                if method == "mscfl" and t > 1:
                    require(training["phase_examples"] == {"full": n, "pruned": 2*n}, where + " 1+2")
                gamma = min(1., p["migration_age"]/3.) if method in TUNED else 1.
                close(training["gamma_mig"], gamma, where + " gamma")
                close(training["sar_weight"], lam*p["rho"]*gamma, where + " SAR")
                for side in ("pre", "post"):
                    v = p[side]
                    require(v["samples"] == m and type(v["correct"]) is int and 0 <= v["correct"] <= m
                            and math.isfinite(v["loss"]), where + " evaluation")
                    close(v["accuracy"], v["correct"]/m, where + " correct/n")
                eligible, alarm, moved = event(method, p, t, state[i], where)
                totals.update(eligible=eligible, alarms=alarm, moves=moved)
                if i in shifted:
                    totals.update(shift_eligible=eligible, shift_alarms=alarm, shift_moves=moved)
                if i in narrow:
                    series[i].append(p["post"]["correct"]/m)
            if t == 1:
                first = {side: [people[i][side]["correct"] for i in IDS] for side in ("pre", "post")}
                if method in TUNED:
                    first["cluster"] = [people[i]["cluster"] for i in IDS]
                    first["upload"] = [people[i].get("r1_upload_sha256") for i in IDS]
            if t <= 20:
                counts.append([(people[i]["pre"]["correct"], people[i]["post"]["correct"]) for i in IDS])
            rec = dict(base, round=t)
            for side in ("post", "pre"):
                for g, ids in groups.items():
                    rec[side + "_" + g] = mean(people[i][side]["correct"]/sizes[i][1] for i in ids)
            for col, field in (("post_all", "macro_accuracy"), ("pre_all", "macro_accuracy_pre"),
                               ("post_control", "control_accuracy"), ("post_shift", "shift_group_accuracy"),
                               ("pre_shift", "shift_group_accuracy_pre")):
                close(rec[col], row[field], tag + " " + field)
            for col, field in (("alarms", "triggered"), ("moves", "migrated"),
                               ("shift_alarms", "shift_group_triggered"), ("shift_moves", "shift_group_migrated")):
                require(totals[col] == int(row[field]), tag + " " + field)
            emd = int(row["emd_solves"])
            require(row["reclustered"] == str(method == "mscfl" and totals["alarms"] > 0), tag + " reclusters")
            if "environment" in cfg:
                require(int(row["actual_emd"]) == emd, tag + " solver calls")
            if method == "clusflot":
                n = totals["alarms"]
                require(emd == 2*(3*n + (30-n)*int((t-1) % 5 == 0)), tag + " OT schedule")
            elif method == "subflot":
                require(emd == (60 if t == 1 else 120), tag + " SubFLOT OT")
            else:
                require(emd == 0, tag + " unexpected EMD")
            sec = float(row["dispatch_s"]) + float(row["receive_s"])
            require(math.isfinite(sec) and sec > 0, tag + " server clock")
            close(row["server_s"], sec, tag + " clock sum")
            rec.update(emd=emd, server_s=sec, reclusters=int(row["reclustered"] == "True"), **totals)
            curves.append(rec)
    stats = dict(base, shifted_narrow=len(shifted.intersection(narrow)) if drift else 0)
    for side in ("pre", "post"):
        for g in groups:
            if not drift and g in ("shift", "control"):
                continue
            k = side + "_" + g
            stats[side + "_r40_" + g] = curves[-1][k]
            for end in (25, 40):
                stats[f"{side}_r21_{end}_{g}"] = mean(x[k] for x in curves[20:end])
    stats["gain_all_pp"] = 100*mean(x["post_all"] - x["pre_all"] for x in curves[20:])
    stats["narrow_r22_40"] = mean(x["post_narrow"] for x in curves[21:])
    stats["narrow_mad_pp"] = 100*mean(abs(x[j] - x[j-1]) for x in series.values() for j in range(22, 40))
    stats["total_emd"] = sum(x["emd"] for x in curves)
    stats["server_s"] = mean(x["server_s"] for x in curves)
    for k in ("eligible", "alarms", "moves"):
        stats["before_" + k] = sum(x[k] for x in curves[:20]) if active else None
        stats["total_" + k] = sum(x[k] for x in curves) if active else None
        if drift:
            stats["control_" + k] = sum(x[k]-x["shift_" + k] for x in curves[20:]) if active else None
            stats["r21_shift_" + k] = curves[20]["shift_" + k] if active else None
    stats["reclusters"] = sum(x["reclusters"] for x in curves) if method == "mscfl" else None
    signature = dict(first=first, first20=sha256(json.dumps(counts).encode()).hexdigest(),
                     initial=cfg.get("initial_model_sha256"))
    receipt = dict(files={fn: digest(folder / fn) for fn in ("config.json", "rounds.csv", "clients.jsonl")},
                   rounds=40, participant_rounds=1200, initial_sha256=signature["initial"],
                   first20_pre_post_sha256=signature["first20"])
    return stats, curves, receipt, signature


def values3(xs):
    a, b, c = xs
    require(all(math.isfinite(n) for n in (a, b, c)), "invalid scalar")
    return dict(rep0=a, rep1=b, rep2=c, mean=mean(xs), std=stdev(xs), min=min(xs), max=max(xs))


def choose(cells):
    grid, selected = [], {}
    for m in TUNED:
        options = []
        for v, lam in GRID.items():
            values = [cells[r, m, v]["post_r21_40_all"] for r in REPS]
            row = dict(method=m, variant=v, sar_lambda=lam, **values3(values))
            options.append(row)
        best = min(options, key=lambda d: (-d["mean"], d["sar_lambda"]))
        selected[m] = best["sar_lambda"]
        for row in options:
            row["selected"] = row is best
        grid.extend(options)
    return grid, selected


def summarize(tests):
    """Subtract within each replicate, then compute sample statistics on n=3."""
    agg, pairs = [], []
    for scenario in ("static", "abrupt"):
        for m in NAMES:
            runs = sorted((x for x in tests if x["scenario"] == scenario and x["method"] == m),
                          key=lambda x: x["rep"])
            require([x["rep"] for x in runs] == list(REPS), "missing replicate")
            for k, v in runs[0].items():
                if k in ("run", "rep", "seed", "scenario", "method", "sar_lambda", "shifted_narrow") or v is None:
                    continue
                agg.append(dict(scenario=scenario, method=m, metric=k, **values3([x[k] for x in runs])))
        idx = {(x["method"], x["rep"]): x for x in tests if x["scenario"] == scenario}
        for rhs in ("prefix", "mscfl"):
            for k in idx["clusflot", 0]:
                if not (k.startswith(("pre_", "post_", "narrow_")) or k == "gain_all_pp"):
                    continue
                scale = 1 if k.endswith("_pp") else 100
                delta = [(idx["clusflot", r][k] - idx[rhs, r][k])*scale for r in REPS]
                pairs.append(dict(scenario=scenario, left="clusflot", right=rhs, metric=k, unit="pp",
                                  **values3(delta)))
    return agg, pairs


def table(header, rows):
    def line(fields):
        return "| " + " | ".join(map(str, fields)) + " |"
    return "\n".join(line(r) for r in [header, [":---"] + ["---:"]*(len(header)-1), *rows])


def render(grid, selected, agg, pairs, proof):
    idx = {(s["scenario"], s["method"], s["metric"]): s for s in agg}
    def fmt(v, scale=100, signed=False):
        a, b = scale*v["mean"], scale*v["std"]
        return (f"{a:+.2f}" if signed else f"{a:.2f}") + f" ± {b:.2f}"
    def group(scenario, method, *keys):
        return [fmt(idx[scenario, method, k], 1 if k.endswith("_pp") else 100) for k in keys]
    def repeats(v, scale=100, signed=False):
        values = [scale*v["rep" + str(r)] for r in REPS]
        return [(f"{x:+.2f}" if signed else f"{x:.2f}") for x in values]
    label = {"static": "静态", "abrupt": "突变"}
    roster = [[f"rep{p['rep']}", p["seed"], "、".join(map(str, p["shifted_subjects"])),
               f"{p['shifted_narrow']}/9"] for p in proof["replicates"]]
    grid_rows = [[NAMES[g["method"]], f"{g['sar_lambda']:g}", *repeats(g), fmt(g),
                  "入选" if g["selected"] else ""] for g in grid]
    static, abrupt, effects, stability = [], [], [], []
    for m in NAMES:
        s = idx["static", m, "post_r40_all"]
        static.append([NAMES[m], *repeats(s), fmt(s), *group("static", m, "pre_r40_all", "post_r40_narrow")])
        abrupt.append([NAMES[m], *group("abrupt", m, "post_r21_25_shift", "post_r21_40_shift",
                       "post_r40_shift", "post_r40_control", "post_r40_all", "pre_r40_all")])
        stability.append([NAMES[m], *group("abrupt", m, "post_r40_narrow", "narrow_r22_40", "narrow_mad_pp",
                          "gain_all_pp"), fmt(idx["abrupt", m, "total_emd"], 1)])
    names = {"post_r40_all": "R40 全体", "post_r21_25_shift": "R21–25 漂移",
             "post_r21_40_shift": "R21–40 漂移", "post_r40_shift": "R40 漂移",
             "post_r40_control": "R40 对照", "post_r40_narrow": "R40 窄端"}
    for row in pairs:
        if row["metric"] in names:
            effects.append([label[row["scenario"]], "Unified − " + ("Prefix" if row["right"] == "prefix" else "MSCFL"),
                            names[row["metric"]], *repeats(row, 1, True), fmt(row, 1, True)])
    narrow = "、".join(str(x["shifted_narrow"]) for x in proof["replicates"])
    return f"""## Step 21C　UCI-HAR 训练内选择 SAR 强度与三次配对复核

### 训练内选参

Unified 选中 λ = {selected['clusflot']:g}，Prefix 选中 λ = {selected['prefix']:g}。两种方法分别选择三次重复的 R21–40 全体 Post 宏平均最高的 λ，精确同分取较小值。先由验证日志的逐人正确数复算，再核对冻结选择，最后读取正式测试日志。

在原训练池 7,954 窗内，按每人每活动的时间顺序留末尾约 18% 作验证，交界前丢弃两窗。内部训练 6,164 窗、隔离 360 窗、验证 1,430 窗。冻结审计中，双向半窗和整窗均无逐字节重叠。正式评估恢复全部 7,954 个训练窗，另用原测试池 1,985 窗。验证和突变测试均于 R21 开始标签偏移。

{table(["方法", "λ", "rep0 (%)", "rep1 (%)", "rep2 (%)", "均值 ± 样本标准差 (%)", "选择"], grid_rows)}

### 三次配对与窄端覆盖

每次独立抽取宽度、初始标签域和漂移名单，每个初始域 10 人、其中 3 人漂移。每次重复内所有方法共享分配和初始权重。每种方法的静态与突变轨迹共享 R1–20 日志及 R20 状态，从 R21 分支。四档宽度人数依次为 8、8、7、7。三次的 9 名漂移者中，ρ = 0.75 的人数分别为 {narrow}。窄端统计固定覆盖各次全部 7 名窄端受试者，未限定其是否漂移。

{table(["重复", "种子", "突变漂移受试者编号", "其中窄端"], roster)}

### 静态对照

按人等权。下表逐次列出 R40 全体 Post（%），其余列为三次独立分配与训练的均值 ± 样本标准差（%）。静态与突变测试均沿用验证选出的 λ。

{table(["方法", "rep0", "rep1", "rep2", "全体 Post", "全体 Pre", "窄端 Post"], static)}

### 突变对照

准确率单位为 %，除最后一列外均为 Post。区间先在每轮对客户端等权平均，再对指定轮次等权平均。

{table(["方法", "R21–25 漂移", "R21–40 漂移", "R40 漂移", "R40 对照", "R40 全体", "R40 全体 Pre"], abrupt)}

窄端波动按人计算 R22–40 内相邻两轮 Post 绝对差，再对 7 人等权平均。全体增益为 R21–40 的平均 Post − Pre。EMD 为每次 40 轮总调用次数。

{table(["方法", "R40 窄端 (%)", "R22–40 窄端 (%)", "窄端波动 (pp)", "全体增益 (pp)", "EMD (次)"], stability)}

### Unified 相对 Prefix 和 MSCFL 的逐次配对差

同一次重复内先用未舍入 Post 计算左减右，单位为百分点。样本标准差只沿三次配对差计算。受试者池和时间划分相同，重复反映分配与训练随机性。

{table(["场景", "配对", "指标", "rep0", "rep1", "rep2", "均值 ± 样本标准差"], effects)}

逐次 Pre、Post、配对差、报警机会和耗时见 har_test.csv、har_summary.csv 和 har_pairs.csv。CSV 准确率使用 0–1，带 pp 的列及配对表使用百分点。无检测器的方法不计报警与机会。MSCFL 在共同前缀轮后于 R2 建立初始分簇，该次分簇不计改簇。静态日志中的组别仅标记同一名单，未施加标签偏移。"""


def analyze(root: Path, out: Path):
    """Verify the selection before reading any hold-out result, then emit tables."""
    root, out = Path(root), Path(out)
    plans, sizes, proof = frozen_inputs()
    hardware = read(BASE / "locks" / "cifar" / "worker.json")
    env = dict(**hardware["environment"], gpu_uuid_sha256=hardware["gpu_uuid_sha256"])
    grid_cells, tests, curves, receipts, signatures = {}, [], [], {}, {}
    files = ["common21.py", "mechanism.py", "har_data.py", "worker21.py", "partial_baselines.py", "run19.py"]
    worker = {f: digest(BASE / f) for f in files}
    runner_sha256 = digest(BASE / "run21.py")
    selection = root / "selection" / "selection.json"

    def check_run(r, m, v, lam):
        k = f"har-r{r}-{m}-{v}"
        dest = root / k
        c = read(dest / "config.json")
        is_val = v in GRID
        fixed = dict(arm=m, rep=r, variant=v, dataset="har", q=1., device="cuda",
                     method="clusflot" if m in TUNED else m,
                     scenario="static" if v == "static" else "drift",
                     evaluation="validation" if is_val else "test", manifest_sha256=CLEAN,
                     validation_sha256=VALID, environment=env, lock_sha256=proof["replicates"][r]["assignment_sha256"],
                     optimizer="adam", lr=.002, batch_size=64, local_epochs=3, rounds=40, drift_after=20)
        for name, value in fixed.items():
            require(c[name] == value, k + " " + name)
        require(all(c["files"].get(name) == value for name, value in worker.items()), k + " worker")
        if not is_val:
            require(c["selection_sha256"] == digest(selection) and c["runner_sha256"] == runner_sha256,
                    k + " frozen selection or runner")
            with (dest / "clients.jsonl").open("rb") as src:
                first20 = sha256(b"".join(src.readline() for _ in range(20))).hexdigest()
            require(c["shared_through_round"] == 20 and first20 == c["shared_clients_sha256"]
                    and len(c["r20_state_sha256"]) == 64, k + " R20 fork")
            if m not in TUNED:
                require(c["sar_lambda"] == float(m == "subflot"), k + " baseline SAR")
        if m in TUNED:
            require(c["score"] == "composite" and c["center"] and c["alpha"] == .5, k + " mechanism")
            if not is_val:
                require(c["rule_from_r21"] == "direction", k + " routing")
        stats, trace, receipt, signature = cell(dest, plans[r], sizes["val" if is_val else "test"], m, v, lam)
        if m in TUNED:
            require(all(isinstance(h, str) and len(h) == 64 for h in signature["first"]["upload"]),
                    k + " R1 uploads")
        summary = read(dest / "summary.json")
        require(summary["files"] == receipt["files"] and summary["actual_emd"] == stats["total_emd"],
                k + " result manifest")
        close(summary["mean_post_21_40"], stats["post_r21_40_all"], k + " mean validation endpoint")
        close(summary["accuracy"], stats["post_r40_all"], k + " R40 Post")
        close(summary["server_mean_s"], stats["server_s"], k + " server mean")
        receipt["summary_sha256"] = digest(dest / "summary.json")
        if not is_val:
            receipt.update(r20_state_sha256=c["r20_state_sha256"], shared_clients_sha256=first20)
        receipts[k] = receipt
        signatures[r, m, v] = signature
        curves.extend(trace)
        return stats

    for r in REPS:
        for v, lam in GRID.items():
            for m in TUNED:
                grid_cells[r, m, v] = check_run(r, m, v, lam)
            require(signatures[r, "clusflot", v]["first"] == signatures[r, "prefix", v]["first"],
                    f"same lambda R1 mismatch {r}, {v}")
    grid, selected = choose(grid_cells)
    saved = read(selection)
    require(saved["selected"] == selected and saved["grid"] == GRID and saved["validation_sha256"] == VALID,
            "frozen SAR selection")
    require(saved["validation_hashes"] == {k: v["summary_sha256"] for k, v in receipts.items()},
            "validation summary hashes")
    for item in grid:
        require(saved["validation_scores"][item["method"]][item["variant"]] ==
                [item[f"rep{r}"] for r in REPS], "validation score mismatch")

    for r in REPS:
        for v in ("static", "base"):
            for m in NAMES:
                tests.append(check_run(r, m, v, selected.get(m)))
            reference = signatures[r, "heterofl", v]["first"]["pre"]
            require(all(signatures[r, m, v]["first"]["pre"] == reference for m in NAMES),
                    f"common R1 Pre {r} {v}")
            if selected["clusflot"] == selected["prefix"]:
                require(signatures[r, "clusflot", v]["first"] == signatures[r, "prefix", v]["first"],
                        f"common R1 same lambda {r} {v}")
    for r in REPS:
        hashes = {s["initial"] for (i, _, _), s in signatures.items() if i == r}
        require(len(hashes) == 1 and len(next(iter(hashes))) == 64, f"initial weights rep{r}")
    require(len({s["initial"] for s in signatures.values()}) == 3, "initial weights redraw")
    first20 = {f"rep{r}-{m}": signatures[r, m, "static"]["first20"] == signatures[r, m, "base"]["first20"]
               for r in REPS for m in NAMES}
    require(all(first20.values()), "static vs abrupt R1–20 counts")
    for r in REPS:
        for m in NAMES:
            s, a = [receipts[f"har-r{r}-{m}-{v}"] for v in ("static", "base")]
            require(s["r20_state_sha256"] == a["r20_state_sha256"] and
                    s["shared_clients_sha256"] == a["shared_clients_sha256"], f"rep{r} {m} R20 fork")
    require(len(grid_cells) == 24 and len(tests) == 36 and len(curves) == 2400, "matrix completeness")
    agg, pairs = summarize(tests)
    audit = dict(passed=True, validation_runs=24, test_runs=36, rounds=len(curves),
                 participant_rounds=len(curves)*30, selected=selected, selection_sha256=digest(selection),
                 distinct_executed_rounds=24*40+18*60, runner_sha256=runner_sha256,
                 environment=env, runtime=worker, clean_manifest_sha256=CLEAN, validation_manifest_sha256=VALID,
                 split_audit_sha256=PROOF, rosters=proof["replicates"], validation_grid=grid,
                 first20_static_abrupt_pre_post_correct_counts_identical=first20, receipts=receipts)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("har_grid", grid), ("har_validation", list(grid_cells.values())),
                       ("har_test", tests), ("har_summary", agg), ("har_pairs", pairs), ("har_rounds", curves)):
        # Static cells omit the shift/control-only endpoints, so take a stable union.
        cols = dict.fromkeys(key for d in data for key in d)
        csv_table(out / (name + ".csv"), [{**cols, **d} for d in data])
    (out / "har_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                         encoding="utf-8")
    return render(grid, selected, agg, pairs, proof), audit


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE / "results")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    md, _ = analyze(args.root, args.out)
    (args.out / "har_report.md").write_text(md + "\n", encoding="utf-8")
