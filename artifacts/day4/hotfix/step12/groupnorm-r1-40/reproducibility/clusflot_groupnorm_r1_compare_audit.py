"""Audit the 40-round GroupNorm+SparseOTA vs matched HeteroFL comparison."""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import runpy
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev


HEALTH = runpy.run_path(str(Path(__file__).with_name("clusflot_groupnorm_health_audit.py")))
BASE = HEALTH["BASE"]
ROOT = Path("artifacts/day4/hotfix/step12/groupnorm-r1-40")
REFERENCE = Path("artifacts/day4/hotfix/step11/groupnorm-health")
SCENARIOS = ("feature-static", "label-static")
METHODS = ("clusflot", "heterofl")
RATES = (0.0, 0.25, 0.5, 0.75)
ROUND_COUNT = 40
DIAG_KEY = "embedding_diagnostic"
R1_SOLVES = 120
C_SETTINGS = {
    "embedding_c": True, "warmup_rounds": 1, "warmup_embedding": "round1_embedding_c",
    "warmup_embedding_definition": "unit_rho_centered_conv_plus_unit_global_centered_full_ot_classifier",
    "warmup_initialization": "prefix_slice", "warmup_linkage": "ward",
    "warmup_head_projection": "sparse_ot_same_plan_upload_minus_dispatch",
    "warmup_head_reference": "shared_model_before_round_aggregation", "warmup_embedding_dtype": "float64",
    "warmup_diagnostic_rounds": [1], "warmup_diagnostic_ot": "reuse_round_one_aggregation_alignment",
    "warmup_cluster_initialization": "per_cluster_sparse_ota", "anchor_projection_layers": 2,
    "ot_projection_dtype": "float32", "emd_cost_dtype": "float64",
}
SHARED_CONFIG = (
    "architecture", "archive_sha256", "batch_size", "client_batching", "client_precision", "cuda",
    "dataset", "dataset_protocol", "device", "device_name", "drift_after", "groupnorm",
    "initial_label_offsets", "initial_model_params", "initial_model_sha256", "local_epochs",
    "lr", "manifest_sha256", "normalization", "offset_unit", "optimizer", "optimizer_options",
    "paired_feature_prefix_rounds", "partition", "post_shift_label_offsets", "protocol_seed",
    "pruning_rates", "scenario", "seed", "server_torch_threads", "shifted_subjects", "split_sha256", "torch",
)


def check_config(config, scenario, method):
    # The previous checker also establishes the frozen official partition
    # and expected base model digest. The actual normalization is verified here.
    norm = HEALTH["NORMALIZATION"]
    assert config["architecture"] == "CIFAR10CNN+GroupNorm" and config["normalization"] == norm
    assert config["groupnorm"] is True
    assert not config.get("local_batchnorm", False) and config.get("batchnorm_policy") in (None, "none", "disabled")
    assert "conv1_gradient_monitor" not in config
    BASE["check_config"](dict(config, architecture="CIFAR10CNN"), scenario, method, ROUND_COUNT)
    assert config["partition"]["beta"] == (None if scenario == "feature-static" else 0.3)
    settings = config["method_settings"]
    if method == "clusflot":
        assert settings["alpha"] == 0.7 and settings["alpha_reset"] == 0.9 and settings["sar_lambda"] == 0.01
        BASE["parity"](settings, BASE["SPARSE"], BASE["SPARSE"], "ClusFLOT retained Sparse OTA")
        BASE["parity"](settings, C_SETTINGS, C_SETTINGS, "ClusFLOT R1 C method metadata")
        assert settings["clusters"] == 3 and settings["cache_period"] == settings["window"] == 5 and settings["kappa"] == 2.0
    else:
        assert settings == {"rolling_stride": 0, "aggregation": "sample_weighted_available_positions"}


def rate(n, total):
    return n / total if total else None


def check_readings(row, people, designated, scenario, step):
    assert row["after_shift"].lower() == "false"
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


def check_cell(data, scenario, method):
    config, rows, records, summary = data
    check_config(config, scenario, method)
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
            assert p["rho"] == rho and p["label_offset"] == domains[client_id]
            assert not p["shifted"] and p["in_shift_group"] == (client_id in designated)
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
            assert BASE["close"](tr["gamma_mig"], gamma)
            assert BASE["close"](tr["sar_weight"], (0.01 if adaptive else 0.0) * gamma * rho)
            if not adaptive or rho == 0:
                assert tr["sar_loss"] == 0.0
            if not adaptive:
                assert p["cluster"] == 0 and p["dispatch_alpha"] == 1.0 and not p["triggered"] and not p["migrated"]
                assert p.get("threshold") is None
                continue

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
                assert p["cluster"] == d["cluster"] and d["applied"] is True and d["embedding"] == "C"
                assert d["conv_prefix_width"] == 8 and d["head_reference_width"] == 256
                assert d["vector_dimensions"]["C"] == 2794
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
        "status": "static_false_alarm_audit" if adaptive else "not_applicable_no_detector",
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


def replay_first_round(current, previous):
    a = current[2][0]["clients"]
    b = previous[2][0]["clients"]
    assert current[2][0]["round"] == previous[2][0]["round"] == 1 and a.keys() == b.keys()
    mismatch = {}
    matched = Counter()
    for client_id in sorted(a, key=int):
        actual, old = a[client_id], b[client_id]
        new_diag, old_diag = actual[DIAG_KEY], old["warmup_diagnostic"]
        old_training = {k: v for k, v in old["training"].items() if k != "conv1_gradients"}
        fields = {
            "pre": (actual["pre"], old["pre"]), "post": (actual["post"], old["post"]),
            "training_excluding_step11_gradients": (actual["training"], old_training),
            "input_sha256": (new_diag["input_sha256"], old_diag["input_sha256"]),
            "cluster_candidate_c": (new_diag["cluster"], old_diag["panel_clusters"]["C"]),
            "embedding_input_norm_diagnostics": (
                {key: new_diag[key] for key in ("raw_l2", "centered_l2", "c_unit_l2", "rho_group_size")},
                {key: old_diag[key] for key in ("raw_l2", "centered_l2", "c_unit_l2", "rho_group_size")},
            ),
        }
        different = []
        for key, (x, y) in fields.items():
            if x == y:
                matched[key] += 1
            else:
                different.append(key)
        if different:
            mismatch[client_id] = different
    return {"scope": "same R1 client ID, raw-input digest and fixed C cluster label", "client_count": len(a),
            "matches_by_field": dict(matched), "fully_matching_clients": len(a) - len(mismatch),
            "matches_every_client": not mismatch, "mismatched_fields_by_client": mismatch}


def group_scores(last, before, ids):
    pre = mean(last[i]["pre"]["accuracy"] for i in ids)
    post = mean(last[i]["post"]["accuracy"] for i in ids)
    prev = mean(before[i]["post"]["accuracy"] for i in ids)
    return {
        "clients": len(ids), "test_samples": sum(last[i]["post"]["samples"] for i in ids),
        "macro_pre": pre, "macro_post": post, "local_gain_pp": 100 * (post - pre),
        "previous_local_post_to_pre_drop_pp": 100 * (prev - pre),
        "train_ce": mean(last[i]["training"]["ce_loss"] for i in ids),
        "train_sar": mean(last[i]["training"]["sar_loss"] for i in ids),
        "train_total_loss": mean(last[i]["training"]["loss"] for i in ids),
        "r40_flags": sum(bool(last[i]["triggered"]) for i in ids),
        "r40_moves": sum(bool(last[i]["migrated"]) for i in ids),
    }


def final_metrics(run, checked):
    end = run[2][-1]["clients"]
    before = run[2][-2]["clients"]
    detector = checked["detector"]
    adaptive = detector["eligible_opportunities"] is not None
    by_rho = {}
    for rho in RATES:
        people = [i for i, p in end.items() if p["rho"] == rho]
        events = checked["per_rho_events"][str(rho)]
        result = group_scores(end, before, people)
        result.update({
            "trigger_events_40rounds": events["triggered"], "migration_events_40rounds": events["migrated"],
            "client_rounds": events["client_rounds"], "eligible_trigger_opportunities": events.get("eligible", 0) if adaptive else None,
            "trigger_event_rate_all_client_rounds": rate(events["triggered"], events["client_rounds"]) if adaptive else None,
            "trigger_event_rate_eligible_opportunities": rate(events["triggered"], events.get("eligible", 0)) if adaptive else None,
        })
        by_rho[str(rho)] = result
    total = group_scores(end, before, list(end))
    return {"r40_overall": total, "r40_by_rho": by_rho, "detector": detector, "emd_solves": checked["emd_solves"],
            "mean_server_s": mean(float(row["server_s"]) for row in run[1]),
            "mean_receive_s": mean(float(row["receive_s"]) for row in run[1])}


def csv_rows_to_text(rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT)
    parser.add_argument("--step11", type=Path, default=REFERENCE)
    parser.add_argument("--write", action="store_true", help="write the four requested artifacts into --results")
    args = parser.parse_args()
    comparison = {"seed": 42, "round": 40, "accuracy_scope": "equal-client macro", "scenarios": {}}
    integrity = {"verified_round_rows": 160, "verified_client_rows": 4800, "scenarios": {}}
    summary_csv, rho_csv = [], []
    for scenario in SCENARIOS:
        runs = {m: BASE["read"](args.results, scenario, m) for m in METHODS}
        reference = BASE["read"](args.step11, scenario, "clusflot")
        BASE["parity"](runs["clusflot"][0], runs["heterofl"][0], SHARED_CONFIG, f"{scenario} C/H parity")
        BASE["parity"](runs["clusflot"][0], reference[0], SHARED_CONFIG, f"{scenario} Step11 R1 parity")
        verified = {m: check_cell(run, scenario, m) for m, run in runs.items()}
        replay = replay_first_round(runs["clusflot"], reference)
        integrity["scenarios"][scenario] = {
            "shared_split_sha256": runs["clusflot"][0]["split_sha256"],
            "shared_initial_model_sha256": runs["clusflot"][0]["initial_model_sha256"],
            "all_common_configs_match": True, "step11_r1_C_replay": replay, "methods": verified,
        }
        metrics = {m: final_metrics(runs[m], verified[m]) for m in METHODS}
        cm, hm = (metrics[m]["r40_overall"] for m in METHODS)
        margins = {key + "_pp": 100 * (cm[key] - hm[key]) for key in ("macro_pre", "macro_post")}
        comparison["scenarios"][scenario] = {"methods": metrics, "r40_clusflot_minus_heterofl": margins,
                                             "r1_C_matches_step11_every_client": replay["matches_every_client"]}
        for method, dm in metrics.items():
            overall = dm["r40_overall"]
            detector = dm["detector"]
            summary_csv.append({
                "scenario": scenario, "method": method, "round": 40, "clients": overall["clients"],
                "macro_pre_pct": 100 * overall["macro_pre"], "macro_post_pct": 100 * overall["macro_post"],
                "local_gain_pp": overall["local_gain_pp"], "train_ce": overall["train_ce"], "train_sar": overall["train_sar"],
                "r40_flags": overall["r40_flags"], "r40_moves": overall["r40_moves"],
                "detector_status": detector["status"], "flag_events_40rounds": detector["trigger_events"],
                "moves_40rounds": detector["migration_events"], "total_client_rounds": detector["total_client_rounds"],
                "eligible_opportunities": detector["eligible_opportunities"],
                "trigger_event_rate_all": detector["trigger_event_rate_all_client_rounds"],
                "trigger_event_rate_eligible": detector["trigger_event_rate_per_eligible_opportunity"],
                "emd_solves": dm["emd_solves"], "mean_server_s": dm["mean_server_s"],
            })
            for rho, item in dm["r40_by_rho"].items():
                columns = {"scenario": scenario, "method": method, "round": 40, "rho": rho}
                columns.update((key, value) for key, value in item.items() if key not in ("macro_pre", "macro_post"))
                columns["macro_pre_pct"] = 100 * item["macro_pre"]
                columns["macro_post_pct"] = 100 * item["macro_post"]
                rho_csv.append(columns)
    report = json.dumps(comparison, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.write:
        files = {
            "comparison.json": report,
            "integrity.json": json.dumps(integrity, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            "summary.csv": csv_rows_to_text(summary_csv), "rho.csv": csv_rows_to_text(rho_csv),
        }
        for name, content in files.items():
            (args.results / name).write_text(content)
    print(report, end="")


if __name__ == "__main__":
    main()
