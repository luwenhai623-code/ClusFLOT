"""Step 23A. Independent, offline HAR replay from counts and the frozen locks.

No ML dependency or dataset is needed. The selector has no test-data argument.
Only the two validation grids are read until their selection receipt is verified.
"""
from __future__ import annotations

import csv
from hashlib import sha256
import importlib.util
import json
import math
from pathlib import Path
from statistics import mean, stdev

GRID = {"val00": 0., "val01": .01, "val10": .1, "val100": 1.}
TUNED = ("subflot", "hybrid")
NAMES = dict(subflot="PrefixFirstSubFLOT", hybrid="Hybrid-NarrowOT",
             dense="Dense-OT", clusflot="Unified", prefix="Prefix")
REPS = range(3)
IDS = tuple(map(str, range(1, 31)))
OLD_CODE = ("common21.py", "mechanism.py", "har_data.py", "worker21.py",
            "partial_baselines.py", "run19.py")
LABELS = {"default": "原设定", "zero": "零正则", "selected": "验证选中"}
ACC = tuple(f"{time}_{who}_{side}_pct" for time in ("r40", "r21_40")
            for who in ("all", "shift", "control", "narrow") for side in ("pre", "post"))
METRICS = (*ACC, "r40_ce_loss", "sar_weight_nonzero", "sar_weight_nonzero_r40",
           "total_emd", "server_mean_s", "server_mean_excl_r1_s", "alarm_count", "migration_count")


def check(ok, message):
    if not ok:
        raise ValueError("23A " + message)


def close(a, b, where):
    check(math.isclose(float(a), float(b), rel_tol=1.e-11, abs_tol=1.e-11),
          f"{where} ({a} vs {b})")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def signature(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def select(scores):
    """Run on unrounded validation fractions. Average each replicate once."""
    check(set(scores) == set(TUNED), "validation methods")
    selected = {}
    for method, grid in scores.items():
        check(set(grid) == set(GRID), "validation grid")
        for xs in grid.values():
            check(len(xs) == 3 and all(0 <= x <= 1 for x in xs), "validation repetitions")
        selected[method] = GRID[min(grid, key=lambda v: (-mean(grid[v]), GRID[v]))]
    return selected


def verify_selection(obj, scores, ledger):
    expected = select(scores)
    check(obj["grid"] == GRID and obj["selected"] == expected, "selected lambda or tie break")
    check(obj["ledger"] == ledger and obj["validation_hashes"] ==
          {k: h["summary.json"] for k, h in ledger.items()}, "validation hashes")
    check(set(obj["validation_scores"]) == set(TUNED) and len(ledger) == 24, "grid size")
    for m in TUNED:
        for v in GRID:
            for actual, saved in zip(scores[m][v], obj["validation_scores"][m][v], strict=True):
                close(actual, saved, "selection score")
    return expected


def _load_checks(root):
    # Reuse the frozen, stdlib-only detector replay and manifest checks. Verify
    # the source against the archived receipt before executing it.
    frozen = root / "frozen"
    receipt = {name: h for h, name in
               (s.split(maxsplit=1) for s in (frozen / "SHA256SUMS").read_text().splitlines() if s)}
    worker = read(frozen / "locks/cifar/worker.json")
    code = {f: digest(frozen / f) for f in OLD_CODE}
    for f in (*OLD_CODE, "har_tables.py", "locks/cifar/worker.json"):
        check(digest(frozen / f) == receipt[f], "frozen " + f)
    for f, h in worker["runtime"].items():
        check(digest(frozen / "runtime" / f) == h, "runtime " + f)
    env = dict(**worker["environment"], gpu_uuid_sha256=worker["gpu_uuid_sha256"])
    check(env["gpu"] == "NVIDIA GeForce RTX 5060 Ti" and env["pot"] == "0.9.7.post1" and
          env["torch"] == "2.9.1+cu128" and env["threads"] == 1 and worker["deterministic_cudnn"],
          "environment")
    spec = importlib.util.spec_from_file_location("frozen_har23", frozen / "har_tables.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    check(digest(frozen / "locks/har/validation.json") == mod.VALID, "validation SHA")
    plans, sizes, proof = mod.frozen_inputs()
    return mod, receipt, env, code, plans, sizes, [r["assignment_sha256"] for r in proof["replicates"]]


def _training(p, lam, n, tag):
    tr = p["training"]
    check(tr["samples"] == n and tr["examples_seen"] == n * 3 and
          tr["steps"] == 3 * math.ceil(n / 64) and tr["rho"] == p["rho"], tag + " training")
    check(all(math.isfinite(tr[k]) and tr[k] >= 0 for k in ("loss", "ce_loss", "sar_loss")),
          tag + " loss")
    age = p.get("migration_age", 3)
    gamma = min(1., age / 3)
    check(tr["migration_age"] == age, tag + " age")
    close(tr["gamma_mig"], gamma, tag + " gamma")
    expected = lam * p["rho"] * gamma
    close(tr["sar_weight"], expected, tag + " SAR")
    if expected == 0:
        check(tr["sar_weight"] == tr["sar_loss"] == 0, tag + " zero SAR")
    return int(tr["sar_weight"] != 0)


def _replay(mod, folder, lock, sizes, method, lam, static):
    """Recompute macro fractions from integers, independent of logs' accuracy fields."""
    raw = (folder / "clients.jsonl").read_bytes().splitlines(keepends=True)
    with (folder / "rounds.csv").open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    check(len(raw) == len(rows) == 40, folder.name + " round count")
    shifted = {str(i) for i in lock["shifted_subjects"]}
    groups = dict(all=IDS, shift=[i for i in IDS if i in shifted],
                  control=[i for i in IDS if i not in shifted],
                  narrow=[i for i in IDS if lock["pruning_rates"][i] == .75])
    state = {i: dict(last=0, history=[], cluster=0) for i in IDS}
    curves = []
    for t, (line, row) in enumerate(zip(raw, rows), 1):
        obj = json.loads(line)
        people = obj["clients"]
        tag = f"{folder.name} R{t}"
        after = t > 20 and not static
        check(obj["round"] == t == int(row["round"]) and int(row["clients"]) == 30 and
              set(people) == set(IDS) and row["after_shift"] == str(after), tag + " roster")
        offsets = lock["post_shift_label_offsets" if after else "initial_label_offsets"]
        alarms = moves = calls = nz = 0
        for i, p in people.items():
            here = tag + " #" + i
            n, m = sizes[i]
            check(p["rho"] == lock["pruning_rates"][i] and p["label_offset"] == offsets[i] and
                  p["in_shift_group"] is (i in shifted) and p["shifted"] is (after and i in shifted),
                  here + " allocation")
            nz += _training(p, lam, n, here)
            for side in ("pre", "post"):
                v = p[side]
                check(v["samples"] == m and type(v["correct"]) is int and
                      0 <= v["correct"] <= m and math.isfinite(v["loss"]), here + " evaluation")
                close(v["accuracy"], v["correct"] / m, here + " " + side)
            # All clustered arms use the same score and threshold under this protocol.
            _, alarm, moved = mod.event("subflot" if method == "subflot" else "clusflot",
                                        p, t, state[i], here)
            alarms += alarm
            moves += moved
            if method == "subflot":
                calls += 2 if t == 1 else 4
            else:
                active = method in ("dense", "clusflot") or (method == "hybrid" and p["rho"] == .75)
                refresh = (t - 1) % 5 == 0
                expected = 2 * (3 if alarm else int(refresh)) if active else 0
                check(p["ot_active"] is active and p["scheduled"] is refresh and
                      p["emd_solves"] == expected and p["score_kind"] == "composite"
                      and p["rule"] == "direction", here + " schedule / rule")
                calls += expected
        if t == 1:
            first = dict(pre=signature([people[i]["pre"]["correct"] for i in IDS]),
                         post=signature([people[i]["post"]["correct"] for i in IDS]))
            if method != "subflot":
                clusters = [people[i]["cluster"] for i in IDS]
                hashes = [people[i]["r1_upload_sha256"] for i in IDS]
                check(set(clusters) == {0, 1, 2} and all(len(h) == 64 for h in hashes), tag + " R1")
                assignments = {i: [people[i]["r1_upload_sha256"], people[i]["cluster"]] for i in IDS}
                canonical = (json.dumps(assignments, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
                first.update(uploads=signature(hashes), clusters=signature(clusters),
                             assignments=sha256(canonical).hexdigest())
        sec = float(row["dispatch_s"]) + float(row["receive_s"])
        check(math.isfinite(sec) and sec > 0 and int(row["emd_solves"]) ==
              int(row["actual_emd"]) == calls and int(row["triggered"]) == alarms and
              int(row["migrated"]) == moves, tag + " EMD / events / clock")
        close(sec, row["server_s"], tag + " dispatch + receive")
        c = dict(round=t, sar_weight_nonzero=nz, total_emd=calls, server_s=sec,
                 alarm_count=alarms, migration_count=moves,
                 ce_loss=mean(p["training"]["ce_loss"] for p in people.values()))
        for g, ids in groups.items():
            for side in ("pre", "post"):
                c[g + "_" + side] = mean(people[i][side]["correct"] / sizes[i][1] for i in ids)
        for k, field in (("all_pre", "macro_accuracy_pre"), ("all_post", "macro_accuracy"),
                         ("control_post", "control_accuracy"), ("shift_pre", "shift_group_accuracy_pre"),
                         ("shift_post", "shift_group_accuracy")):
            close(c[k], row[field], tag + " " + field)
        curves.append(c)
    stats = {k: sum(x[k] for x in curves) for k in
             ("total_emd", "alarm_count", "migration_count", "sar_weight_nonzero")}
    stats.update(server_mean_s=mean(x["server_s"] for x in curves),
                 server_mean_excl_r1_s=mean(x["server_s"] for x in curves[1:]),
                 sar_weight_nonzero_r40=curves[-1]["sar_weight_nonzero"],
                 r40_ce_loss=curves[-1]["ce_loss"])
    for g in groups:
        for side in ("pre", "post"):
            k = g + "_" + side
            stats["r40_" + k + "_pct"] = 100 * curves[-1][k]
            stats["r21_40_" + k + "_pct"] = 100 * mean(x[k] for x in curves[20:])
    return stats, first, sha256(b"".join(raw[:20])).hexdigest(), mean(x["all_post"] for x in curves[20:])


class Replay:
    """Maintain one receipt per physical trajectory, including reused controls."""

    def __init__(self, root):
        self.root = Path(root)
        (self.mod, self.receipt, self.env, self.code, self.plans,
         self.sizes, self.hashes) = _load_checks(self.root)
        self.common = dict(environment=self.env, files=self.code, manifest_sha256=self.mod.CLEAN,
                           validation_sha256=self.mod.VALID)
        self.cells = {}
        self.runs = {}
        self.initial = {}
        self.first = {}
        self.selection_hash = None

    def cell(self, r, m, variant, lam, old=False):
        validation = variant in GRID
        static = variant in ("static", "zstatic", "cstatic")
        check(validation or self.selection_hash, "test read before validation receipt")
        key = f"har-r{r}-{m}-{variant}"
        if key in self.cells:
            cached = self.cells[key]
            check(cached["sar_lambda"] == lam and cached["reused_step21_22"] == old,
                  f"{key} alias mismatch")
            return cached
        prefix = self.root / "frozen" if old else self.root
        folder = prefix / "results" / key
        lock = self.plans[r]
        cfg = read(folder / "config.json")
        totals = read(folder / "summary.json")
        files = {name: digest(folder / name) for name in ("config.json", "rounds.csv", "clients.jsonl")}
        check(totals["files"] == files, key + " summary hashes")
        files["summary.json"] = digest(folder / "summary.json")
        expected = dict(**self.common, dataset="har", rep=r, seed=42+r, device="cuda", q=1.,
                        evaluation="validation" if validation else "test", rounds=40, alpha=.5,
                        drift_after=20, sar_lambda=lam, optimizer="adam", lr=.002, local_epochs=3,
                        batch_size=64, lock_sha256=self.hashes[r], scenario="static" if static else "drift",
                        method="subflot" if m == "subflot" else "clusflot")
        expected.update(arm=m, variant=variant)
        if m != "subflot":
            expected.update(center=True, score="composite", clock="participation")
        for k in ("pruning_rates", "initial_label_offsets", "post_shift_label_offsets", "shifted_subjects"):
            expected[k] = lock[k]
        if old:
            check(all(self.receipt[f"results/{key}/{f}"] == h for f, h in files.items()),
                  key + " archived SHA256SUMS")
        elif validation:
            expected.update(runner_sha256=digest(self.root / "validate23.py"), step="23A",
                            optimizer_selection="train_nested_only")
        else:
            expected.update(step="23A", selection_step23_sha256=self.selection_hash,
                            intervention_sha256=digest(self.root / "mech23.py"),
                            reference_sha256=digest(self.root / "reference23.json"))
            check(len(cfg["runner_sha256"]) == 64, key + " runner hash")
            if m != "subflot":
                expected.update(mapping=m)
        for k, v in expected.items():
            check(cfg[k] == v, key + " " + k)
        initial = cfg["initial_model_sha256"]
        check(len(initial) == 64 and self.initial.setdefault(r, initial) == initial, key + " paired R1 init")
        stats, first, first20, objective = _replay(
            self.mod, folder, lock, self.sizes["val" if validation else "test"], m, lam, static)
        close(stats["r40_all_post_pct"] / 100, totals["accuracy"], key + " final")
        close(stats["server_mean_s"], totals["server_mean_s"], key + " timing")
        close(objective, totals["mean_post_21_40"], key + " selection metric")
        check(totals["actual_emd"] == stats["total_emd"], key + " total EMD")
        for field, h in first.items():
            # The common R1 upload depends on lambda, the common pre prediction does not.
            k = (r, validation, field, None if field == "pre" else lam)
            check(self.first.setdefault(k, h) == h, key + " R1 mismatch " + field)
        if not old and not validation and m != "subflot":
            check(first["assignments"] == cfg["r1_sha256"], key + " R1 receipt")
        if m == "subflot" and not validation:
            check(cfg["shared_clients_sha256"] == first20 and len(cfg["r20_state_sha256"]) == 64,
                  key + " R1-20 hash")
        self.runs[key] = dict(files=files, source="Step21-22" if old else "Step23", r1=first,
                              initial_model_sha256=initial, first20_clients_sha256=first20,
                              r20_state_sha256=cfg.get("r20_state_sha256"), rows=1200)
        self.cells[key] = dict(rep=r, seed=42+r, method=NAMES[m], sar_lambda=lam,
                               scenario="validation" if validation else "static" if static else "abrupt",
                               run=key, reused_step21_22=old, lock_sha256=self.hashes[r],
                               initial_model_sha256=initial, r1_uploads_sha256=first.get("uploads", ""),
                               r1_clusters_sha256=first.get("clusters", ""),
                               mean_post_21_40=objective, **stats)
        return self.cells[key]

    def grid(self):
        scores = {}
        raw = []
        for method in TUNED:
            scores[method] = {}
            for v, lam in GRID.items():
                cells = [self.cell(r, method, v, lam) for r in REPS]
                scores[method][v] = [x["mean_post_21_40"] for x in cells]
                raw.extend(cells)
        path = self.root / "results/selection/selection_step23.json"
        saved = read(path)
        for field, value in dict(**self.common, assignment_locks=self.hashes,
                                 runner_sha256=digest(self.root / "validate23.py")).items():
            check(saved[field] == value, "selection " + field)
        chosen = verify_selection(saved, scores, {x["run"]: self.runs[x["run"]]["files"] for x in raw})
        self.selection_hash = digest(path)
        grid = []
        for m in TUNED:
            for v, lam in GRID.items():
                grid.append(dict(method=NAMES[m], sar_lambda=lam, selected=lam == chosen[m],
                                 **self.mod.values3([100*x for x in scores[m][v]])))
        return raw, grid, chosen

    def test_runs(self, chosen):
        sub, dense, hybrids = [], [], []
        for r in REPS:
            for role, lam in zip(LABELS, [1., 0., chosen["subflot"]]):
                variants = {0.: ("zero", "zstatic"), 1.: ("base", "static")}.get(lam, ("chosen", "cstatic"))
                a, b = [self.cell(r, "subflot", v, lam, lam == 1) for v in variants]
                for k in ("first20_clients_sha256", "r20_state_sha256"):
                    check(self.runs[a["run"]][k] == self.runs[b["run"]][k], a["run"] + " prefix " + k)
                alias = role == "selected" and lam in (0., 1.)
                sub.extend(dict(setting=role, alias=alias, **x) for x in (a, b))
            for method in ("dense", "clusflot", "prefix"):
                dense.append(dict(setting=NAMES[method], alias=False,
                                  **self.cell(r, method, "base", 0., method != "dense")))
            hybrids.append(dict(setting="zero", alias=False, **self.cell(r, "hybrid", "base", 0., True)))
            lam = chosen["hybrid"]
            hybrids.append(dict(setting="selected", alias=lam == 0.,
                                **self.cell(r, "hybrid", "chosen" if lam else "base", lam, not lam)))
        return sub, dense, hybrids


def _pair_field(k):
    return k[:-4] + "_pp" if k.endswith("_pct") else k + "_diff"


def pairs(records, contrasts):
    indexed = {(x["scenario"], x["setting"], x["rep"]): x for x in records}
    check(len(records) == len(indexed), "duplicate replicate in pair table")
    result = []
    for scenario in sorted({x["scenario"] for x in records}):
        for left, right in contrasts:
            for rep in REPS:
                a, b = (indexed[scenario, setting, rep] for setting in (left, right))
                check(a["lock_sha256"] == b["lock_sha256"] and
                      a["initial_model_sha256"] == b["initial_model_sha256"], "unpaired replicate")
                result.append(dict(rep=rep, scenario=scenario, setting=f"{left} - {right}",
                                   left_run=a["run"], right_run=b["run"], same_run=a["run"] == b["run"],
                                   **{_pair_field(k): a[k] - b[k] for k in METRICS}))
    return result


def summarize(records, paired=False):
    groups = {}
    for row in records:
        rows = groups.setdefault((row["scenario"], row["setting"]), {})
        check(row["rep"] not in rows, "duplicate replicate")
        rows[row["rep"]] = row
    result = []
    for (scenario, setting), cells in groups.items():
        check(set(cells) == set(REPS), "incomplete replicate")
        for k in METRICS:
            field = _pair_field(k) if paired else k
            a, b, c = xs = [cells[r][field] for r in REPS]
            result.append(dict(scenario=scenario, setting=setting, metric=field,
                               rep0=a, rep1=b, rep2=c, mean=mean(xs), std=stdev(xs),
                               min=min(xs), max=max(xs)))
    return result


def _report(grid, chosen, sub, dense, hybrids, deltas):
    def avg(group, k, decimals=2):
        return f"{mean(x[k] for x in group):.{decimals}f}"

    def triplet(group, k):
        xs = [x[k] for x in group]
        return f"{mean(xs):.2f} ± {stdev(xs):.2f}"

    def post(group):
        return (f"{avg(group, 'r40_all_pre_pct')} | {triplet(group, 'r40_all_post_pct')} | "
                f"{avg(group, 'r40_shift_post_pct')} | {avg(group, 'r40_control_post_pct')} | "
                f"{avg(group, 'r21_40_shift_post_pct')}")

    lines = ["## 23A · HAR 验证选参与稠密映射", "",
             "从每名受试者的训练窗中划出验证片段。两种方法各用 6,164 个训练窗和 1,430 个验证窗，隔离 360 个边界窗。"
             "先按客户端等权计算各轮 Post，取 R21–40 均值，再对三次重复等权平均。按未舍入的均值选最高，平手取较小 λ。", "",
             "| 方法 | λ | rep0 % | rep1 % | rep2 % | 验证 Post 均值 ± 样本标准差 % | 选中 |",
             "|---|---:|---:|---:|---:|---:|---|"]
    for x in grid:
        mark = "是" if x["selected"] else ""
        lines.append(f"| {x['method']} | {x['sar_lambda']:g} | {x['rep0']:.2f} | {x['rep1']:.2f} | "
                     f"{x['rep2']:.2f} | {x['mean']:.2f} ± {x['std']:.2f} | {mark} |")
    lines.extend(["", f"验证选中 PrefixFirstSubFLOT λ* = {chosen['subflot']:g}，"
                  f"Hybrid-NarrowOT λ* = {chosen['hybrid']:g}。选择记录见 "
                  "[selection_step23.json](results/selection/selection_step23.json)。", "",
                  "### PrefixFirstSubFLOT 主实验", "",
                  "每种设置的突变与静态在 R20 终态分叉。静态按突变名单对应的 9 人和其余 21 人分别统计，全员均未漂移。"
                  "准确率以 % 计。CE 为 R40 各客户端训练交叉熵的等权均值。SAR 列依次给出 rep0、rep1、rep2 "
                  "每次 1,200 条客户端轮次中权重非零的条数。", "",
                  "| 场景 | 设置 | λ | R40 全体 Pre | R40 全体 Post | R40 9人 Post | R40 对照 Post | "
                  "R21–40 9人 Post | R40 CE | 非零 SAR | 秒/轮（含 / 去 R1） |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|"])
    for scenario, name in (("abrupt", "突变"), ("static", "静态")):
        for label, title in LABELS.items():
            xs = [x for x in sub if x["scenario"] == scenario and x["setting"] == label]
            nz = " / ".join(str(x["sar_weight_nonzero"]) for x in xs)
            reused = "（复用）" if xs[0]["alias"] else ""
            lines.append(f"| {name} | {title}{reused} | {xs[0]['sar_lambda']:g} | {post(xs)} | "
                         f"{avg(xs, 'r40_ce_loss', 4)} | {nz} | {avg(xs, 'server_mean_s', 4)} / "
                         f"{avg(xs, 'server_mean_excl_r1_s', 4)} |")
    lines.extend(["", "λ=1 的突变与静态复用 Step 21–22。若选中已有 λ，复用相同轨迹，每项仍按三次重复计。"
                  "秒数为每轮 dispatch 与 receive 之和，同机跨批次耗时仅作描述。", "",
                  "### 突变场景的映射对照", "",
                  "λ=0 的各行共享 R1 初始权重、上传张量、分簇、宽度和漂移名单。稠密路径同时改变下发、上行与方向坐标。"
                  "Hybrid 的验证设置单列。", "",
                  "| 方法 | λ | R40 全体 Pre | R40 全体 Post | R40 漂移 Post | R40 对照 Post | "
                  "R21–40 漂移 Post | 平均 EMD 总数 | 秒/轮（含 / 去 R1） |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---|"])
    for name, rows in [(n, [x for x in dense if x["method"] == n]) for n in ("Dense-OT", "Unified", "Prefix")] + [
        ("Hybrid-NarrowOT", [x for x in hybrids if x["setting"] == "zero"]),
        ("Hybrid-NarrowOT λ*（复用）" if not chosen["hybrid"] else "Hybrid-NarrowOT λ*",
         [x for x in hybrids if x["setting"] == "selected"])]:
        lines.append(f"| {name} | {rows[0]['sar_lambda']:g} | {post(rows)} | {avg(rows, 'total_emd', 1)} | "
                     f"{avg(rows, 'server_mean_s', 4)} / {avg(rows, 'server_mean_excl_r1_s', 4)} |")
    lines.extend(["", "下表以重复为配对单位，差值方向为左减右，单位为百分点。", "",
                  "| 配对 | R40 全体 Post（rep0 / rep1 / rep2） | 平均 ± 样本标准差 | "
                  "R40 漂移 Post 平均 ± 样本标准差 | R21–40 漂移 Post 平均 ± 样本标准差 |",
                  "|---|---|---:|---:|---:|"])
    for pair in dict.fromkeys(x["setting"] for x in deltas):
        xs = [x for x in deltas if x["setting"] == pair]
        vals = " / ".join(f"{x['r40_all_post_pp']:+.2f}" for x in xs)
        lines.append(f"| {pair} | {vals} | {triplet(xs, 'r40_all_post_pp')} | "
                     f"{triplet(xs, 'r40_shift_post_pp')} | {triplet(xs, 'r21_40_shift_post_pp')} |")
    lines.extend(["", "逐重复详见 [SubFLOT 对照](tables/subflot_har_main.csv)、"
                  "[Hybrid 对照](tables/hybrid_har_main.csv)、[稠密路径](tables/dense_lam0_har.csv) 和 "
                  "[配对差值](tables/dense_lam0_har_paired.csv)。CSV 中 pct 为百分数，pp 为百分点，"
                  "mean_post_21_40 保留原始 0–1 比例。"])
    return "\n".join(lines)


def analyze(root: Path, out: Path):
    audit = Replay(root)
    raw, grid, chosen = audit.grid()
    sub, dense, hybrids = audit.test_runs(chosen)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for m in TUNED:
        rows = [dict(selected=x["sar_lambda"] == chosen[m], **x) for x in raw if x["method"] == NAMES[m]]
        write(out / (m + "_validation.csv"), rows)
    write(out / "har23_validation_grid.csv", grid)
    contrasts = (("zero", "default"), ("selected", "default"), ("selected", "zero"))
    methods = (("Unified", "Dense-OT"), ("Prefix", "Dense-OT"), ("Unified", "Prefix"))
    outputs = {}
    for name, rows, comps in (("subflot_har_main", sub, contrasts),
                              ("hybrid_har_main", hybrids, [("selected", "zero")]),
                              ("dense_lam0_har", dense, methods)):
        outputs[name] = pairs(rows, comps)
        write(out / (name + ".csv"), rows)
        write(out / (name + "_summary.csv"), summarize(rows))
        write(out / (name + "_paired.csv"), outputs[name])
        write(out / (name + "_paired_summary.csv"), summarize(outputs[name], paired=True))
    md = _report(grid, chosen, sub, dense, hybrids, outputs["dense_lam0_har"])
    old = sum(x["source"] == "Step21-22" for x in audit.runs.values())
    return md, dict(passed=True, selection_step23_sha256=audit.selection_hash,
                    selected=chosen, environment=audit.env, assignment_locks=audit.hashes,
                    validation_manifest_sha256=audit.mod.VALID, manifest_sha256=audit.mod.CLEAN,
                    validation_rows=1430, validation_runs=24, reused_runs=old,
                    new_test_runs=len(audit.runs) - 24 - old, participant_rounds=1200*len(audit.runs),
                    paired_init=True, shared_static_abrupt_r20=True, dense_r1_uploads_and_clusters_equal=True,
                    observations="Client-round counts include paired, shared R1-20 records in both branches.",
                    runs=audit.runs)
