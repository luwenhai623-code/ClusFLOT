"""Audit Step13 GroupNorm drift and classifier-only ablation; no training or tuning."""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import runpy
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev
from zipfile import ZipFile

PREVIOUS = runpy.run_path(str(Path(__file__).with_name("clusflot_groupnorm_r1_compare_audit.py")))
BASE, HEALTH = PREVIOUS["BASE"], PREVIOUS["HEALTH"]
COMMON = HEALTH["COMMON"]
ROOT = Path("artifacts/day4/hotfix/step13/groupnorm-drift-head")
REFERENCE = Path("artifacts/day4/hotfix/step12/groupnorm-r1-40")
RATES, ROUND_COUNT = PREVIOUS["RATES"], 40
DIAG_KEY, R1_SOLVES = "embedding_diagnostic", 120
CELLS = (("feature-drift", "clusflot"), ("feature-drift", "heterofl"), ("label-static", "clusflot"))
HEAD_SETTINGS = dict(PREVIOUS["C_SETTINGS"], embedding_c=False, embedding_classifier_only=True,
    warmup_embedding="round1_embedding_classifier_only",
    warmup_embedding_definition="unit_global_centered_full_ot_classifier",
    warmup_embedding_ablation="remove_only_embedding_c_conv_branch",
    warmup_embedding_selected_dimensions=2570)
BUDGET_KEYS = ("download_bytes", "upload_bytes", "upload_mask_bytes", "train_conv_linear_flops", "peak_model_params")
DEPENDENCIES = ("clusflot_groupnorm_r1_compare_audit.py", "clusflot_groupnorm_health_audit.py",
    "clusflot_bias_rms_warmup_audit.py", "clusflot_layerwise_warmup_audit.py",
    "clusflot_centered_warmup_audit.py", "clusflot_common_prefix_audit.py",
    "clusflot_sparse_validation_audit.py", "clusflot_sparse_audit.py")


def rate(n, total):
    return n / total if total else None


def check_config(config, scenario, method):
    static = "feature-static" if scenario == "feature-drift" else scenario
    reference = dict(config, scenario=static)
    if scenario == "label-static" and method == "clusflot":
        BASE["parity"](config["method_settings"], HEAD_SETTINGS, HEAD_SETTINGS, "classifier-only C-head metadata")
        settings = dict(config["method_settings"])
        for key in ("embedding_classifier_only", "warmup_embedding_ablation", "warmup_embedding_selected_dimensions"):
            settings.pop(key)
        settings.update(PREVIOUS["C_SETTINGS"])
        reference["method_settings"] = settings
    PREVIOUS["check_config"](reference, static, method)
    assert config["scenario"] == scenario and config["drift_after"] == 20
    assert config["partition"]["normalization_mean"] == [0.4914, 0.4822, 0.4465]
    assert config["partition"]["normalization_std"] == [0.247, 0.2435, 0.2616]
    if scenario == "feature-drift":
        shifted = set(map(str, config["shifted_subjects"]))
        assert shifted == {"2", "7", "9", "11", "18", "22", "27", "28", "29"}
        for i, domain in config["initial_label_offsets"].items():
            assert config["post_shift_label_offsets"][i] == ((domain + 1) % 3 if i in shifted else domain)


def check_readings(row, people, designated, scenario, step):
    assert (row["after_shift"].lower() == "true") == (scenario == "feature-drift" and step > 20)
    assert all(math.isfinite(float(row[k])) and float(row[k]) >= 0 for k in BASE["TIMING"])
    assert BASE["close"](row["server_s"], float(row["dispatch_s"]) + float(row["receive_s"]))
    for key in ("download_bytes", "upload_bytes", "train_conv_linear_flops"):
        assert int(row[key]) >= 0 and int(row[key]) == sum(p[key] for p in people.values()), (scenario, step, key)
    for phase, column in (("pre", "macro_accuracy_pre"), ("post", "macro_accuracy")):
        assert BASE["close"](row[column], mean(p[phase]["accuracy"] for p in people.values()))
    control = [p["post"]["accuracy"] for i, p in people.items() if i not in designated]
    assert BASE["close"](row["control_accuracy"], mean(control))
    for phase, column in (("pre", "shift_group_accuracy_pre"), ("post", "shift_group_accuracy")):
        if designated:
            assert BASE["close"](row[column], mean(people[i][phase]["accuracy"] for i in designated))
        else:
            assert row[column] == ""
    assert int(row["shift_group_triggered"]) == sum(bool(people[i]["triggered"]) for i in designated)
    assert int(row["shift_group_migrated"]) == sum(bool(people[i]["migrated"]) for i in designated)


def verify_summary_last_round(data):
    _, rows, _, summary = data
    actual, expected = summary["last_round"], rows[-1]
    assert actual.keys() == expected.keys(), "summary.last_round and rounds.csv fields differ"
    for key, value in actual.items():
        text = expected[key]
        if value is None:
            equal = text == ""
        elif isinstance(value, bool):
            equal = text.lower() == str(value).lower()
        elif isinstance(value, (int, float)):
            equal = BASE["close"](value, text)
        elif key == "cluster_sizes":
            parsed = json.loads(value) if isinstance(value, str) else value
            equal = parsed == json.loads(text)
        else:
            equal = value == text
        assert equal, ("summary.last_round differs from rounds.csv", key, value, text)
    return {"all_last_round_fields_match_csv": True, "fields_verified": len(actual)}


def check_cell(data, scenario, method):
    config, rows, records, summary = data
    check_config(config, scenario, method)
    verify_summary_last_round(data)
    assert len(rows) == len(records) == summary["rounds_completed"] == ROUND_COUNT
    rhos = config["pruning_rates"]
    domains = config["initial_label_offsets"]
    designated = set(map(str, config["shifted_subjects"]))
    hist = config["partition"]["class_counts_by_client"]
    train_n = {i: sum(hist["train"][i]) for i in hist["train"]}
    test_n = {i: sum(hist["test"][i]) for i in hist["test"]}
    assert rhos.keys() == domains.keys() == train_n.keys() == test_n.keys()
    assert sum(train_n.values()) == 50000 and sum(test_n.values()) == 10000
    adaptive = method == "clusflot"
    tuning = config["method_settings"]
    history = {i: [] for i in rhos}
    last_reset = dict.fromkeys(rhos)
    current_cluster = dict.fromkeys(rhos, 0)
    per_rho = defaultdict(Counter)
    rounds = []
    detector_initial_scores = []
    for number, (row, record) in enumerate(zip(rows, records, strict=True), 1):
        people = record["clients"]
        assert number == int(row["round"]) == record["round"]
        assert len(people) == int(row["clients"]) == 30 and people.keys() == rhos.keys()
        check_readings(row, people, designated, scenario, number)
        sizes = Counter(str(p["cluster"]) for p in people.values())
        assert sizes == {k: v for k, v in BASE["read_json"](row["cluster_sizes"]).items() if v}
        flags = sum(bool(p["triggered"]) for p in people.values())
        moves = sum(bool(p["migrated"]) for p in people.values())
        assert flags == int(row["triggered"]) and moves == int(row["migrated"])
        if adaptive:
            if number == 1:
                expected_solves = R1_SOLVES
            elif (number - 1) % tuning["cache_period"] == 0:
                expected_solves = 4 * (30 + 2 * flags)
            else:
                expected_solves = 4 * (3 * flags)
        else:
            expected_solves = 0
        assert int(row["emd_solves"]) == expected_solves, (scenario, method, number, row["emd_solves"], expected_solves)
        if adaptive:
            scheduled = (number - 1) % tuning["cache_period"] == 0
            assert row["strategy"] == ("full_refresh" if scheduled else ("drift_refresh" if expected_solves else "cache_only"))
        else:
            assert row["strategy"] == "position_average"
        assert row["reclustered"].lower() == "false"
        opportunities = 0
        threshold_count = 0
        for client_id, p in people.items():
            rho = rhos[client_id]
            group = per_rho[rho]
            group["client_rounds"] += 1
            group["triggered"] += p["triggered"]
            group["migrated"] += p["migrated"]
            assert p["source_cluster"] == current_cluster[client_id]
            shifted = scenario == "feature-drift" and number > 20 and client_id in designated
            expected_domain = config["post_shift_label_offsets"][client_id] if shifted else domains[client_id]
            assert p["rho"] == rho and p["label_offset"] == expected_domain
            assert p["shifted"] == shifted and p["in_shift_group"] == (client_id in designated)
            for phase in ("pre", "post"):
                acc = p[phase]
                assert 0 <= acc["correct"] <= acc["samples"] == test_n[client_id] and test_n[client_id] > 0
                assert BASE["close"](acc["accuracy"], acc["correct"] / acc["samples"])
            tr = p["training"]
            assert "conv1_gradients" not in tr
            assert tr["samples"] == train_n[client_id] > 0 and tr["examples_seen"] == train_n[client_id] * config["local_epochs"]
            assert tr["steps"] == config["local_epochs"] * math.ceil(train_n[client_id] / config["batch_size"])
            assert BASE["close"](tr["loss"], tr["ce_loss"] + tr["sar_loss"])
            expected_age = (3 if last_reset[client_id] is None else number - last_reset[client_id])
            assert p["migration_age"] == expected_age, (scenario, method, number, client_id)
            gamma = min(1.0, expected_age / 3.0)
            assert tr["rho"] == rho and tr["migration_age"] == p["migration_age"]
            assert BASE["close"](tr["gamma_mig"], gamma)
            assert BASE["close"](tr["sar_weight"], (0.01 if adaptive else 0.0) * gamma * rho)
            if not adaptive or rho == 0:
                assert tr["sar_loss"] == 0.0
            if not adaptive:
                assert p["cluster"] == 0 and p["dispatch_alpha"] == 1.0 and not p["triggered"] and not p["migrated"]
                assert p.get("threshold") is None
                continue

            assert bool(p["migrated"]) == (p["migration_reason"] == "directional_drift")
            if number > 1:
                candidates = p["candidate_similarities"]
                assert bool(candidates) == bool(p["triggered"])
                if candidates:
                    assert set(map(int, candidates)) == {0, 1, 2}
                    labels = [p["source_cluster"], *[c for c in range(3) if c != p["source_cluster"]]]
                    assert p["cluster"] == max(labels, key=lambda c: candidates[str(c)])
                else:
                    assert p["cluster"] == p["source_cluster"]
            current_cluster[client_id] = p["cluster"]
            alpha = tuning["alpha_reset"] if expected_age == 0 else tuning["alpha"]
            assert BASE["close"](p["dispatch_alpha"], alpha)
            old = history[client_id]
            threshold = p["threshold"]
            if len(old) == tuning["window"]:
                avg = mean(old)
                floor = max(pstdev(old), 0.08 * avg, 1e-6)
                assert BASE["close"](threshold, avg + tuning["kappa"] * floor), (number, client_id, threshold)
            else:
                assert threshold is None
            eligible = threshold is not None and expected_age >= 3
            threshold_count += threshold is not None
            opportunities += eligible
            group["eligible"] += eligible
            score = 0.5 * (p["transport_cost"] + 1.0 - p["direction_cosine"])
            assert BASE["close"](p["cost"], score)
            assert bool(p["triggered"]) == bool(eligible and p["cost"] > threshold), (number, client_id)
            if number == 1:
                detector_initial_scores.append(p["cost"])
                assert p["source_cluster"] == 0 and BASE["close"](p["direction_cosine"], 0.0)
                d = p[DIAG_KEY]
                head_only = scenario == "label-static"
                assert p["cluster"] == d["cluster"] and d["applied"] is True
                assert d["embedding"] == ("classifier_only" if head_only else "C")
                if head_only:
                    assert d["embedding_definition"] == "unit_global_centered_full_ot_classifier"
                    assert d["selected_dimensions"] == 2570
                assert not p["triggered"] and not p["migrated"]
                assert d["conv_prefix_width"] == 8 and d["head_reference_width"] == 256
                assert d["vector_dimensions"] == {"A": 2570, "B": 224, "C": 2794}
                for key in ("raw_l2", "centered_l2", "c_unit_l2"):
                    assert len(d[key]) == 2 and all(math.isfinite(v) and v >= 0 for v in d[key])
                for centered, unit in zip(d["centered_l2"], d["c_unit_l2"], strict=True):
                    assert math.isclose(unit, centered / max(centered, 1e-12), abs_tol=1e-8)
                assert 0 <= d["head_global_centered_mean_l2"] <= 1e-11
                assert 0 <= d["conv_group_centered_mean_l2"] <= 1e-11
                assert d["rho_group_size"] == sum(r == rho for r in rhos.values())
                digest = d["input_sha256"]
                assert len(digest) == 64 and all(char in "0123456789abcdef" for char in digest)
            else:
                assert p.get(DIAG_KEY) is None
                assert bool(p["migrated"]) == (p["cluster"] != p["source_cluster"])
            if p["triggered"] or p["migrated"]:
                history[client_id] = []
                last_reset[client_id] = number + 1
            else:
                history[client_id] = (old + [p["cost"]])[-tuning["window"]:]
        rounds.append({
            "round": number, "macro_pre": float(row["macro_accuracy_pre"]), "macro_post": float(row["macro_accuracy"]),
            "flags": flags, "moves": moves, "cluster_sizes": dict(sizes), "emd_solves": expected_solves,
            "threshold_available": threshold_count if adaptive else None, "eligible": opportunities if adaptive else None,
        })
    assert summary["total_emd_solves"] == sum(x["emd_solves"] for x in rounds)
    assert int(summary["last_round"]["round"]) == ROUND_COUNT
    assert BASE["close"](summary["last_round"]["macro_accuracy"], rows[-1]["macro_accuracy"])
    assert sum(v["client_rounds"] for v in per_rho.values()) == 1200
    expected_slots = sum(x["eligible"] for x in rounds) if adaptive else None
    flags = sum(x["flags"] for x in rounds)
    moves = sum(x["moves"] for x in rounds)
    detector = {
        "status": (("drift_detection_and_control_false_alarm_audit" if scenario == "feature-drift" else "static_false_alarm_audit") if adaptive else "not_applicable_no_detector"),
        "total_client_rounds": 1200, "threshold_available": sum(x["threshold_available"] for x in rounds) if adaptive else None,
        "eligible_opportunities": expected_slots, "trigger_events": flags, "migration_events": moves,
        "trigger_event_rate_all_client_rounds": rate(flags, 1200) if adaptive else None,
        "trigger_event_rate_per_eligible_opportunity": rate(flags, expected_slots) if adaptive else None,
        "eligible_rule": "threshold exists and migration_age >= 3" if adaptive else None,
        "rounds_with_flags": [[x["round"], x["flags"]] for x in rounds if x["flags"]],
        "rounds_with_moves": [[x["round"], x["moves"]] for x in rounds if x["moves"]],
        "first_round_with_eligible_clients": next((x["round"] for x in rounds if x["eligible"]), None),
        "initial_round_scores_in_history": len(detector_initial_scores) if adaptive else None,
    }
    return {"verified_rounds": ROUND_COUNT, "verified_clients": 1200, "detector": detector,
            "per_rho_events": {str(r): dict(per_rho[r]) for r in RATES}, "round_rows": rounds, "emd_solves": summary["total_emd_solves"]}



def exact_reference_config(current, previous, scenario, method):
    expected = dict(previous[0], scenario=scenario)
    if scenario == "label-static":
        expected["method_settings"] = dict(expected["method_settings"], **HEAD_SETTINGS)
    BASE["parity"](current[0], expected, current[0].keys() | expected.keys(),
                   f"{scenario}/{method}: only declared Step13 change")
    return {key: [previous[0].get(key), current[0].get(key)]
            for key in current[0].keys() | previous[0].keys() if current[0].get(key) != previous[0].get(key)}


def exact_prefix(current, previous, rounds=20):
    mismatches = []
    for n in range(rounds):
        a, b = current[1][n], previous[1][n]
        fields = sorted(k for k in a.keys() | b.keys() if k not in BASE["TIMING"] and a.get(k) != b.get(k))
        if fields:
            mismatches.append({"round": n + 1, "csv_fields": fields})
        a, b = current[2][n], previous[2][n]
        if a != b:
            client_fields = {i: sorted(k for k in a["clients"][i].keys() | b["clients"][i].keys()
                if a["clients"][i].get(k) != b["clients"][i].get(k)) for i in a["clients"]
                if a["clients"][i] != b["clients"][i]}
            mismatches.append({"round": n + 1, "client_fields": client_fields})
    assert not mismatches, ("R1-R20 exact static prefix failed", mismatches)
    return {"matches_exactly": True, "round_rows": rounds, "client_rows": rounds * 30,
            "excluded_round_csv_fields": list(BASE["TIMING"]), "excluded_client_json_fields": [], "mismatches": mismatches}


def exact_budget(current, previous):
    for n, record in enumerate(current[2]):
        reference = previous[2][n]["clients"]
        for i, p in record["clients"].items():
            BASE["parity"](p, reference[i], BUDGET_KEYS, f"R{n+1} client {i} matched resource accounting")
        peaks = [p["peak_model_params"] for p in record["clients"].values()]
        row = current[1][n]
        assert int(row["peak_model_params"]) == max(peaks)
        assert BASE["close"](row["peak_model_params_mean"], mean(peaks))
    return {"all_1200_client_round_budgets_exactly_equal_step12": True,
            "fields": list(BUDGET_KEYS), "all_clients_all_rounds_participate": True}


def label_first_round(current, previous):
    a, b = current[2][0]["clients"], previous[2][0]["clients"]
    excluded = {"cluster", DIAG_KEY}
    digest_fields = ("input_sha256", "raw_l2", "centered_l2", "c_unit_l2", "rho_group_size",
                     "conv_group_centered_mean_l2", "head_global_centered_mean_l2", "vector_dimensions")
    for i in a:
        fields = (a[i].keys() | b[i].keys()) - excluded
        BASE["parity"](a[i], b[i], fields, f"label R1 exact shared local computation {i}")
        BASE["parity"](a[i][DIAG_KEY], b[i][DIAG_KEY], digest_fields, f"label R1 exact C input/head {i}")
    return {"same_input_sha256_clients": len(a), "same_all_raw_and_C_normalized_branch_diagnostics_clients": len(a),
            "same_pre_post_training_detector_and_budgets_clients": len(a),
            "changed_cluster_assignments": sum(a[i]["cluster"] != b[i]["cluster"] for i in a),
            "classifier_only_is_step11_panel_A": False,
            "definition": "Only C's conv branch is removed; global head centering and per-client L2 normalization are retained"}


def group_at(run, number, ids):
    people = run[2][number - 1]["clients"]
    return {"round": number, "clients": len(ids),
            "macro_pre": mean(people[i]["pre"]["accuracy"] for i in ids),
            "macro_post": mean(people[i]["post"]["accuracy"] for i in ids),
            "trigger_events": sum(bool(people[i]["triggered"]) for i in ids),
            "migration_events": sum(bool(people[i]["migrated"]) for i in ids),
            "train_ce": mean(people[i]["training"]["ce_loss"] for i in ids),
            "train_sar": mean(people[i]["training"]["sar_loss"] for i in ids)}


def events(run, ids, start, stop, detector=True):
    records = [(n, i, p) for n in range(start, stop + 1)
               for i, p in run[2][n - 1]["clients"].items() if i in ids]
    n = len(records)
    eligible = sum(p["threshold"] is not None and p["migration_age"] >= 3 for _, _, p in records) if detector else None
    flags = sum(bool(p["triggered"]) for _, _, p in records)
    moves = sum(bool(p["migrated"]) for _, _, p in records)
    return {"start_round": start, "end_round": stop, "clients": len(ids), "client_rounds": n,
            "eligible_opportunities": eligible, "trigger_events": flags, "migration_events": moves,
            "trigger_rate_per_client_round": rate(flags, n) if detector else None,
            "trigger_rate_per_eligible_opportunity": rate(flags, eligible) if detector else None,
            "unique_triggered_clients": len({i for _, i, p in records if p["triggered"]}),
            "unique_migrated_clients": len({i for _, i, p in records if p["migrated"]})}


def recovery_metrics(run, static):
    cfg = run[0]
    shifted = sorted(map(str, cfg["shifted_subjects"]), key=int)
    control = sorted(set(cfg["pruning_rates"]) - set(shifted), key=int)
    output = {"cohorts_fixed_before_drift": {"drift": shifted, "control": control}, "groups": {}}
    for name, ids in (("drift", shifted), ("control", control), ("all", sorted(cfg["pruning_rates"], key=int))):
        checkpoints = {str(n): group_at(run, n, ids) for n in (20, 21, 40)}
        static21 = group_at(static, 21, ids)
        r20, r21, r40 = (checkpoints[str(n)] for n in (20, 21, 40))
        matching_pre = sum(run[2][20]["clients"][i]["pre"] == static[2][20]["clients"][i]["pre"] for i in ids)
        if name == "control":
            assert matching_pre == len(ids), "R21 unchanged control test evaluation must exactly match static"
            assert all(run[2][20]["clients"][i]["post"] == static[2][20]["clients"][i]["post"]
                       and run[2][20]["clients"][i]["training"] == static[2][20]["clients"][i]["training"] for i in ids)
        drop = r20["macro_post"] - r21["macro_pre"]
        series = [group_at(run, n, ids) for n in range(21, 41)]
        recovered = [item["round"] for item in series if item["macro_post"] >= r20["macro_post"]]
        output["groups"][name] = {
            "checkpoints": checkpoints, "matched_static_r21": static21,
            "r20post_to_r21pre_drop_pp": 100 * drop,
            "matched_static_r21pre_minus_drift_r21pre_pp": 100 * (static21["macro_pre"] - r21["macro_pre"]),
            "matched_static_r21pre_exactly_equal_clients": matching_pre,
            "r21_local_gain_pp": 100 * (r21["macro_post"] - r21["macro_pre"]),
            "r40post_minus_r20post_pp": 100 * (r40["macro_post"] - r20["macro_post"]),
            "r40post_minus_r21pre_pp": 100 * (r40["macro_post"] - r21["macro_pre"]),
            "fraction_r20post_to_r21pre_drop_recovered_by_r40post": (r40["macro_post"] - r21["macro_pre"]) / drop if drop > 0 else None,
            "first_post_round_at_or_above_r20post": recovered[0] if recovered else None,
            "r40post_at_or_above_r20post": r40["macro_post"] >= r20["macro_post"],
            "r21_to_r40_series": series,
        }
    output["interpretation"] = "R21 pre evaluates the switched test domain before local training. R21 post is measured after local training and before the server's R21 migration; same-round post gain is not evidence of benefit from that migration."
    return output


def frozen_mapping(people):
    clusters = list(range(3))
    domains = list(range(3))
    table = [[sum(p["cluster"] == c and p["label_offset"] == d for p in people.values()) for d in domains] for c in clusters]
    assignments = [(sum(table[c][mapping[c]] for c in clusters), mapping) for mapping in itertools.permutations(domains)]
    best = max(n for n, _ in assignments)
    optimal = [mapping for n, mapping in assignments if n == best]
    chosen = optimal[0]
    target_candidates = {str(d): sorted({m.index(d) for m in optimal}) for d in domains}
    target = {str(d): chosen.index(d) for d in domains}
    ambiguous = {}
    for d in domains:
        c = target[str(d)]
        modes = [j for j, n in enumerate(table[c]) if n == max(table[c])]
        ambiguous[str(d)] = len(target_candidates[str(d)]) > 1 or modes != [d] or max(table[c]) == 0
    return {"mapping_source_round": 20, "cluster_ids": clusters, "rotation_quarters": domains,
            "cluster_by_rotation_counts": table, "hungarian_matched_clients": best,
            "algorithm": "exhaustive 3! assignment, exactly equivalent to Hungarian maximum matching; lexicographic choice for ties",
            "number_of_optimal_assignments": len(optimal), "cluster_to_rotation": dict(enumerate(chosen)),
            "rotation_to_target_cluster": target, "target_candidates_across_optimal_assignments": target_candidates,
            "target_ambiguous": ambiguous,
            "ambiguity_rule": "multiple optimal target labels or assigned cluster has no unique modal rotation equal to target domain",
            "mapping_is_frozen_after_r20": True}


def drift_detection_migration(run):
    cfg = run[0]
    shifted = sorted(map(str, cfg["shifted_subjects"]), key=int)
    controls = sorted(set(cfg["pruning_rates"]) - set(shifted), key=int)
    mapping = frozen_mapping(run[2][19]["clients"])
    target = mapping["rotation_to_target_cluster"]
    per_client = []
    for i in shifted:
        p20 = run[2][19]["clients"][i]
        p21 = run[2][20]["clients"][i]
        new_domain = cfg["post_shift_label_offsets"][i]
        wanted = target[str(new_domain)]
        assert p21["source_cluster"] == p20["cluster"]
        ambiguous = mapping["target_ambiguous"][str(new_domain)]
        eligible = not ambiguous and p21["source_cluster"] != wanted
        detected = [n for n in range(21, 41) if run[2][n-1]["clients"][i]["triggered"]]
        migrated = [n for n in range(21, 41) if run[2][n-1]["clients"][i]["migrated"]]
        reached = [n for n in range(21, 41) if run[2][n-1]["clients"][i]["cluster"] == wanted]
        correct_moves = [n for n in migrated if run[2][n-1]["clients"][i]["cluster"] == wanted]
        per_client.append({"client": i, "rho": p20["rho"], "old_rotation": cfg["initial_label_offsets"][i],
            "new_rotation": new_domain, "r20_cluster": p20["cluster"], "r21_source_cluster": p21["source_cluster"],
            "target_cluster_frozen_r20": wanted, "target_ambiguous": ambiguous,
            "old_domain_already_misassigned_at_r20": p20["cluster"] != target[str(cfg["initial_label_offsets"][i])],
            "already_in_new_target_before_switch": p21["source_cluster"] == wanted,
            "eligible_requires_cluster_change": eligible, "r21_cluster": p21["cluster"],
            "r21_triggered": p21["triggered"], "r21_migrated": p21["migrated"],
            "r21_detector_eligible": p21["threshold"] is not None and p21["migration_age"] >= 3,
            "r21_cost": p21["cost"], "r21_threshold": p21["threshold"],
            "r21_migration_age": p21["migration_age"],
            "r21_departed_preexisting_correct_target": p21["source_cluster"] == wanted and p21["cluster"] != wanted and not ambiguous,
            "r21_target_reached": p21["cluster"] == wanted and not ambiguous,
            "r21_correct_migration_event": p21["migrated"] and p21["cluster"] == wanted and not ambiguous,
            "first_detection_round": detected[0] if detected else None,
            "first_detection_delay_rounds_after_r21": detected[0] - 21 if detected else None,
            "detection_rounds": detected, "migration_rounds": migrated,
            "target_arrival_status": ("ambiguous_target" if ambiguous else
                "already_present_before_switch" if p21["source_cluster"] == wanted else
                "reached_after_switch" if reached else "not_reached_by_r40"),
            "first_target_arrival_round_frozen_r20": reached[0] if reached and eligible else None,
            "first_observed_in_target_after_switch_round": reached[0] if reached and not ambiguous else None,
            "first_correct_migration_round_frozen_r20": correct_moves[0] if correct_moves and not ambiguous else None,
            "r40_cluster": run[2][39]["clients"][i]["cluster"],
            "r40_in_frozen_target": run[2][39]["clients"][i]["cluster"] == wanted and not ambiguous})
    eligible = [p for p in per_client if p["eligible_requires_cluster_change"]]
    first_delays = [p["first_detection_delay_rounds_after_r21"] for p in per_client if p["first_detection_round"] is not None]
    by_round = []
    for n in range(21, 41):
        by_round.append({"round": n, "rounds_since_switch": n-21,
            "detected_unique_clients_by_round": sum(p["first_detection_round"] is not None and p["first_detection_round"] <= n for p in per_client),
            "detected_this_round": sum(run[2][n-1]["clients"][i]["triggered"] for i in shifted),
            "migrated_this_round": sum(run[2][n-1]["clients"][i]["migrated"] for i in shifted),
            "all_drift_in_frozen_target_after_round": sum(not p["target_ambiguous"] and run[2][n-1]["clients"][p["client"]]["cluster"] == p["target_cluster_frozen_r20"] for p in per_client),
            "eligible_in_frozen_target_after_round": sum(run[2][n-1]["clients"][p["client"]]["cluster"] == p["target_cluster_frozen_r20"] for p in eligible)})
    r40 = run[2][39]["clients"]
    return {"fixed_r20_cluster_semantics": mapping, "per_drift_client": per_client,
            "summary": {"drift_clients": 9, "ambiguous_target_clients": sum(p["target_ambiguous"] for p in per_client),
                "old_domain_already_misassigned_r20": sum(p["old_domain_already_misassigned_at_r20"] for p in per_client),
                "already_in_new_target_r21_source": sum(p["already_in_new_target_before_switch"] for p in per_client),
                "eligible_needs_cluster_change": len(eligible), "r21_detected_all9": sum(p["r21_triggered"] for p in per_client),
                "r21_target_reached_all9": sum(p["r21_target_reached"] for p in per_client),
                "r21_target_reached_eligible": sum(p["r21_target_reached"] for p in eligible),
                "r21_migration_events_all9": sum(p["r21_migrated"] for p in per_client),
                "r21_correct_migration_events": sum(p["r21_correct_migration_event"] for p in per_client),
                "r21_departed_preexisting_correct_target": sum(p["r21_departed_preexisting_correct_target"] for p in per_client),
                "r21_departed_preexisting_correct_target_client_ids": [p["client"] for p in per_client if p["r21_departed_preexisting_correct_target"]],
                "r21_detector_eligible_all9": sum(p["r21_detector_eligible"] for p in per_client),
                "r21_detected_among_needs_cluster_change": sum(p["r21_triggered"] for p in eligible),
                "detected_by_r40": len(first_delays), "not_detected_by_r40": 9-len(first_delays),
                "mean_first_detection_delay_among_detected": mean(first_delays) if first_delays else None,
                "maximum_first_detection_delay_among_detected": max(first_delays) if first_delays else None,
                "r40_target_reached_all9_frozen_semantics": sum(p["r40_in_frozen_target"] for p in per_client),
                "r40_target_reached_eligible_frozen_semantics": sum(p["r40_in_frozen_target"] for p in eligible)},
            "cumulative_detection_and_arrival": by_round,
            "static_pre20_all_clients_false_alarms": events(run, set(cfg["pruning_rates"]), 1, 20),
            "static_pre20_drift_designated_false_alarms": events(run, set(shifted), 1, 20),
            "post_switch_drift_detection_events": events(run, set(shifted), 21, 40),
            "post_switch_control_false_alarms": events(run, set(controls), 21, 40),
            "full40_control_false_alarms": events(run, set(controls), 1, 40),
            "r40_cluster_by_current_rotation_counts": [[sum(p["cluster"] == c and p["label_offset"] == d for p in r40.values()) for d in range(3)] for c in range(3)],
            "r40_mapping_caveat": "R40 target arrival uses R20-frozen cluster labels. Cluster contents and model semantics may evolve after drift, so this is not a fresh R40 semantic assignment or evidence that an individual move caused recovery."}

def source_integrity(root):
    directory = root / "reproducibility"
    archive, manifest_path = directory / "source.zip", directory / "source-manifest.json"
    if not archive.exists() or not manifest_path.exists():
        return {"status": "pending_source_artifacts", "verified": False}
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    manifest = json.loads(manifest_path.read_text())
    with ZipFile(archive) as zipped:
        contents = {name: hashlib.sha256(zipped.read(name)).hexdigest() for name in zipped.namelist() if not name.endswith("/")}
    assert contents == manifest, "source archive contents mismatch manifest"
    result = {"status": "archive_manifest_verified", "verified": True,
              "archive_sha256": digest, "source_files": len(manifest), "all_archive_files_match_manifest": True}
    sha_path = directory / "source.sha256"
    if sha_path.exists():
        assert sha_path.read_text().split()[0] == digest
        result["source_sha256_file_matches"] = True
    provenance_path = directory / "source-provenance.json"
    if provenance_path.exists():
        provenance = json.loads(provenance_path.read_text())
        if "runtime_archive_sha256" in provenance:
            assert provenance["runtime_archive_sha256"] == digest
        observed = provenance.get("observed_start_source_sha256", {})
        assert all(value == digest for value in observed.values())
        result["runtime_observed_source_sha256"] = observed
        log_path = directory / "run.log"
        if log_path.exists():
            log_digest = hashlib.sha256(log_path.read_bytes()).hexdigest()
            assert log_digest == provenance["run_log_sha256"]
            lines = log_path.read_text().splitlines()
            logged = {}
            for action, name in (("START", "observed_start_source_sha256"), ("DONE", "observed_done_archive_sha256")):
                matches = [line.split() for line in lines if line.startswith(action + " groupnorm-drift-head ")]
                assert all(len(parts) == 4 for parts in matches)
                assert len({parts[2] for parts in matches}) == len(matches), "duplicate worker trial records"
                logged[name] = {parts[2]: parts[3] for parts in matches}
                assert logged[name] == provenance.get(name, {})
            if provenance.get("run_complete"):
                assert set(logged["observed_start_source_sha256"]) == set(logged["observed_done_archive_sha256"]) == {"drift-clusflot", "drift-heterofl", "label-head"}
            result["run_log_sha256_verified"] = log_digest
            result["worker_start_and_done_records_match_provenance"] = True
            result["runtime_worker_overlay_verification_line_seen"] = "Verified baseline and patched runtime source" in lines
            result["run_complete"] = provenance.get("run_complete", False)
            result["observed_done_archive_sha256"] = logged["observed_done_archive_sha256"]
        result["source_provenance_sha256"] = hashlib.sha256(provenance_path.read_bytes()).hexdigest()
    return result


def archive_dependencies(root):
    dest = root / "reproducibility"
    dest.mkdir(parents=True, exist_ok=True)
    names = (Path(__file__).name, *DEPENDENCIES)
    output = {}
    for name in names:
        source = Path(__file__).with_name(name)
        target = dest / name
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)
        output[name] = hashlib.sha256(target.read_bytes()).hexdigest()
    (dest / "audit-dependencies.sha256.json").write_text(json.dumps(output, indent=2) + "\n")
    return output


def check_one(root, reference_root, scenario, method):
    run = BASE["read"](root, scenario, method)
    old_scenario = "feature-static" if scenario == "feature-drift" else scenario
    previous = BASE["read"](reference_root, old_scenario, method)
    changes = exact_reference_config(run, previous, scenario, method)
    checked = check_cell(run, scenario, method)
    checked["config_changes_vs_step12"] = changes
    checked["budget_parity"] = exact_budget(run, previous)
    checked["summary_last_round"] = verify_summary_last_round(run)
    if scenario == "feature-drift":
        reference_checked = PREVIOUS["check_cell"](previous, old_scenario, method)
        checked["step12_reference_full_integrity"] = {
            "verified_rounds": reference_checked["verified_rounds"],
            "verified_clients": reference_checked["verified_clients"],
            "summary_last_round": verify_summary_last_round(previous),
            "includes_r21_pre_matched_control": True,
        }
        checked["static_first20_exact_replay"] = exact_prefix(run, previous)
    else:
        checked["r1_same_input_and_local_computation"] = label_first_round(run, previous)
    return run, previous, checked


def json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def csv_text(rows):
    output = io.StringIO(newline="")
    keys = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(output, fieldnames=keys, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT)
    parser.add_argument("--step12", type=Path, default=REFERENCE)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--cell", choices=["/".join(c) for c in CELLS], help="audit one completed raw cell")
    args = parser.parse_args()
    selected = [tuple(args.cell.split("/"))] if args.cell else list(CELLS)
    results = {cell: check_one(args.results, args.step12, *cell) for cell in selected}
    integrity = {"seed": 42, "verified_new_round_rows": len(selected) * 40,
                 "verified_new_client_rows": len(selected) * 40 * 30,
                 "expected_full_new_client_rows": 3600,
                 "partial": args.cell is not None, "cells": {"/".join(c): data[2] for c, data in results.items()},
                 "source": source_integrity(args.results)}
    if args.write:
        integrity["audit_dependency_sha256"] = archive_dependencies(args.results)
    if args.cell:
        scenario, method = selected[0]
        run, static, checked = results[selected[0]]
        partial = {"integrity": integrity, "metrics": PREVIOUS["final_metrics"](run, checked)}
        if scenario == "feature-drift":
            partial["recovery"] = recovery_metrics(run, static)
            if method == "clusflot":
                partial["detection_and_migration"] = drift_detection_migration(run)
        else:
            partial["r1_label_association"] = COMMON["label_association"](run[0], run[2][0]["clients"])
            partial["r1_pruning_contingency"] = COMMON["pruning_report"](run[2][0]["clients"])
        if args.write:
            path = args.results / f"partial-{scenario}-{method}-audit.json"
            path.write_text(json_text(partial))
            print(json_text({"written": str(path), "verified_new_client_rows": 1200}))
        else:
            print(json_text(partial))
        return

    drift = {m: results[("feature-drift", m)] for m in ("clusflot", "heterofl")}
    BASE["parity"](drift["clusflot"][0][0], drift["heterofl"][0][0], PREVIOUS["SHARED_CONFIG"], "drift C/H exact shared config")
    metrics = {m: PREVIOUS["final_metrics"](d[0], d[2]) for m, d in drift.items()}
    recoveries = {m: recovery_metrics(d[0], d[1]) for m, d in drift.items()}
    margins = {}
    for group in ("drift", "control", "all"):
        margins[group] = {str(n): {phase + "_pp": 100 * (
            recoveries["clusflot"]["groups"][group]["checkpoints"][str(n)]["macro_" + phase] -
            recoveries["heterofl"]["groups"][group]["checkpoints"][str(n)]["macro_" + phase])
            for phase in ("pre", "post")} for n in (20, 21, 40)}
    detection = drift_detection_migration(drift["clusflot"][0])
    current, old_c, current_checked = results[("label-static", "clusflot")]
    old_h = BASE["read"](args.step12, "label-static", "heterofl")
    label_runs = {"classifier_only": current, "step12_C": old_c, "step12_heterofl": old_h}
    label_checks = {"classifier_only": current_checked,
                    "step12_C": PREVIOUS["check_cell"](old_c, "label-static", "clusflot"),
                    "step12_heterofl": PREVIOUS["check_cell"](old_h, "label-static", "heterofl")}
    for key, run in label_runs.items():
        label_checks[key]["summary_last_round"] = verify_summary_last_round(run)
    label_metrics = {m: PREVIOUS["final_metrics"](r, label_checks[m]) for m, r in label_runs.items()}
    label_assoc = {m: {"label_association": COMMON["label_association"](r[0], r[2][0]["clients"]),
                       "pruning_contingency": COMMON["pruning_report"](r[2][0]["clients"])}
                   for m, r in label_runs.items() if m != "step12_heterofl"}
    label_margins = {reference: {phase + "_pp": 100 * (
        label_metrics["classifier_only"]["r40_overall"]["macro_" + phase] -
        label_metrics[reference]["r40_overall"]["macro_" + phase]) for phase in ("pre", "post")}
        for reference in ("step12_C", "step12_heterofl")}
    comparison = {"seed": 42, "rounds": 40, "accuracy_scope": "equal-client macro",
        "new_training_cells": 3, "new_training_client_records": 3600,
        "feature_drift": {"methods": metrics, "fixed_cohort_recovery": recoveries,
                          "clusflot_minus_heterofl": margins, "detection_and_migration": detection},
        "label_static": {"methods": label_metrics, "classifier_only_minus_reference": label_margins,
                         "r1_same_input_audit": current_checked["r1_same_input_and_local_computation"],
                         "r1_conditioned_label_association": label_assoc,
                         "label_histograms_use": "post-hoc evaluation on fixed training histograms only; not a training/clustering input",
                         "conditional_p_scope": "fresh 9999-permutation within-rho test, seed 42; no Step11 A p-value is imported"},
        "limitations": ["One fixed seed and three new cells; descriptive differences do not establish unique causal attribution.",
                        "Post-training accuracy is measured before that round's server migration.",
                        "Migration targets use the R20-frozen cluster semantics, not a retrospectively optimized R40 mapping."]}
    summary_rows, rho_rows, drift_rows = [], [], []
    all_metrics = [("feature-drift", method, value) for method, value in metrics.items()]
    all_metrics += [("label-static", method, value) for method, value in label_metrics.items()]
    for scenario, method, value in all_metrics:
        for rho, item in value["r40_by_rho"].items():
            rho_rows.append({"scenario": scenario, "method": method, "round": 40, "rho": rho, **item})
        detector = value["detector"]
        summary_rows.append({"scenario": scenario, "method": method, "round": 40,
            **value["r40_overall"], "flags_all40": detector["trigger_events"], "moves_all40": detector["migration_events"],
            "detector_eligible_opportunities": detector["eligible_opportunities"],
            "flag_rate_all_client_rounds": detector["trigger_event_rate_all_client_rounds"],
            "flag_rate_eligible_opportunities": detector["trigger_event_rate_per_eligible_opportunity"],
            "emd_solves": value["emd_solves"], "mean_server_s": value["mean_server_s"]})
    for method, recovery in recoveries.items():
        for group, item in recovery["groups"].items():
            for n in range(20, 41):
                ids = recovery["cohorts_fixed_before_drift"].get(group, list(drift[method][0][0]["pruning_rates"]))
                drift_rows.append({"method": method, "cohort": group, **group_at(drift[method][0], n, ids)})
    raw_manifest = {}
    for scenario, method in CELLS:
        for name in ("config.json", "clients.jsonl", "rounds.csv", "summary.json"):
            path = args.results / scenario / method / "seed-42" / name
            raw_manifest[str(path.relative_to(args.results))] = hashlib.sha256(path.read_bytes()).hexdigest()
    integrity["raw_log_sha256"] = raw_manifest
    integrity["all_three_new_cells_passed"] = True
    integrity["reference_label_cells_reverified_client_rows"] = 2400
    integrity["reference_feature_cells_reverified_client_rows"] = 2400
    integrity["reference_total_reverified_client_rows"] = 4800
    files = {"comparison.json": json_text(comparison), "integrity.json": json_text(integrity),
             "summary.csv": csv_text(summary_rows), "rho.csv": csv_text(rho_rows),
             "drift-cohorts.csv": csv_text(drift_rows), "detection.csv": csv_text(detection["cumulative_detection_and_arrival"]),
             "migration-clients.csv": csv_text(detection["per_drift_client"]), "raw-log-sha256.json": json_text(raw_manifest)}
    if args.write:
        for name, text in files.items():
            (args.results / name).write_text(text)
        print(json_text({"written": sorted(files), "verified_new_round_rows": 120,
                        "verified_new_client_rows": 3600, "source": integrity["source"],
                        "detection_summary": detection["summary"], "label_margins": label_margins}))
    else:
        print(json_text(comparison))


if __name__ == "__main__":
    main()
