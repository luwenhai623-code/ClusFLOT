"""Audit the width-centered dual-end candidate partitions at R1 and R5."""
from __future__ import annotations

import argparse
import json
import math
import runpy
from collections import Counter
from pathlib import Path
from statistics import mean


COMMON = runpy.run_path(str(Path(__file__).with_name("clusflot_common_prefix_audit.py")))
BASE = COMMON["SHARED"]
ROOT = Path("artifacts/day4/hotfix/step8/centered-warmup")
REFERENCE = Path("artifacts/day4/hotfix/step7/common-prefix")
SCENARIOS = ("feature-static", "label-static")
DIAGNOSTIC_ROUNDS = (1, 5)
WARMUP_SETTINGS = {
    "warmup_rounds": 5,
    "width_centering": True,
    "warmup_embedding": "width_centered_normalized_raw_common_prefix_conv1_classifier",
    "warmup_initialization": "fixed_prefix_each_warmup_round_with_history_fusion",
    "warmup_aggregation": "all_clients_sample_weighted_available_prefix_coordinates",
    "warmup_cluster_initialization": "clone_final_shared_aggregate",
    "warmup_diagnostic_rounds": [1, 5],
    "warmup_drift_monitoring": "disabled_history_cleared_at_split",
    "warmup_singleton_centering": "keep_raw_vector",
}


def compare_config(cfg, earlier, scenario):
    base_before = {k: v for k, v in earlier.items() if k not in ("rounds", "method_settings")}
    base_after = {k: v for k, v in cfg.items() if k not in ("rounds", "method_settings")}
    BASE["parity"](base_after, base_before, base_before.keys() | base_after.keys(), scenario)
    BASE["check_config"](cfg, scenario, "clusflot", 5)
    old_settings, new_settings = earlier["method_settings"], cfg["method_settings"]
    changes = {k: [old_settings.get(k), new_settings.get(k)]
               for k in old_settings.keys() | new_settings.keys() if old_settings.get(k) != new_settings.get(k)}
    assert new_settings == dict(old_settings, **WARMUP_SETTINGS), (scenario, changes)
    return changes


def candidate_people(record):
    people = record["clients"]
    assignments = {i: detail["warmup_diagnostic"]["cluster"] for i, detail in people.items()}
    assert all(type(label) is int and label in range(3) for label in assignments.values()), assignments
    return {i: dict(detail, cluster=assignments[i]) for i, detail in people.items()}


def centering_stats(record):
    people = record["clients"]
    n = record["round"]
    size = Counter(p["rho"] for p in people.values())
    norms = ("raw_l2", "centered_l2", "normalized_l2", "group_centered_mean_l2", "group_normalized_mean_l2")
    stats = {}
    for rho in BASE["RATES"]:
        group = [p["warmup_diagnostic"] for p in people.values() if p["rho"] == rho]
        for entry in group:
            assert entry["applied"] is (n == 5)
            assert entry["prefix_widths"] == [8, 64], entry
            assert entry["rho_group_size"] == size[rho]
            assert entry["centering_applied"] is (size[rho] > 1)
            for key in norms:
                assert len(entry[key]) == 2 and all(math.isfinite(x) and x >= 0 for x in entry[key]), (n, rho, key)
            for centered, final in zip(entry["centered_l2"], entry["normalized_l2"], strict=True):
                expected_norm = centered / max(centered, 1e-12)
                assert math.isclose(final, expected_norm, abs_tol=1e-5), (n, rho, centered, final)
            for key in ("group_centered_mean_l2", "group_normalized_mean_l2"):
                assert entry[key] == group[0][key], (n, rho, key)
        raw_mean = [mean(p["raw_l2"][j] for p in group) for j in range(2)]
        centered_mean = group[0]["group_centered_mean_l2"]
        if size[rho] > 1:
            for residual, raw_norm in zip(centered_mean, raw_mean, strict=True):
                assert residual <= 1e-6 * max(raw_norm, 1e-12) + 1e-12, (n, rho, residual, raw_norm)
        stats[str(rho)] = {
            "clients": size[rho], "prefix_widths": group[0]["prefix_widths"],
            "group_centered_mean_l2": centered_mean,
            "group_normalized_mean_l2": group[0]["group_normalized_mean_l2"],
            "mean_raw_l2": raw_mean,
            "mean_centered_l2": [mean(p["centered_l2"][j] for p in group) for j in range(2)],
            "mean_normalized_l2": [mean(p["normalized_l2"][j] for p in group) for j in range(2)],
        }
    centered_residuals = [x for d in stats.values() for x in d["group_centered_mean_l2"]]
    normalized_means = [x for d in stats.values() for x in d["group_normalized_mean_l2"]]
    nonzero_normalized_means = [x for x in normalized_means if x > 0]
    return {
        "by_pruning_rate": stats,
        "maximum_centered_group_mean_l2": max(centered_residuals),
        "normalized_group_mean_l2_range": [min(normalized_means), max(normalized_means)],
        "nonzero_normalized_group_mean_l2_range": ([min(nonzero_normalized_means), max(nonzero_normalized_means)]
                                                   if nonzero_normalized_means else None),
        "nonzero_normalized_group_means": len(nonzero_normalized_means),
        "group_layer_means": len(normalized_means),
    }



def round_diagnostic(row, record, scenario, cfg):
    candidates = candidate_people(record)
    pruning = COMMON["pruning_report"](candidates)
    result = {
        "round": int(row["round"]),
        "actual_cluster_sizes": BASE["read_json"](row["cluster_sizes"]),
        "candidate_cluster_sizes": pruning["sizes"],
        "candidate_pruning_contingency": pruning,
        "centering_norms": centering_stats(record),
        "applied": int(row["round"]) == 5,
    }
    if scenario == "feature-static":
        candidate_log = dict(record, clients=candidates)
        rotation = BASE["feature_r1"]((cfg, [], [candidate_log], {}))
        result["candidate_rotation_contingency"] = rotation
    else:
        if len(pruning["sizes"]) < 2:
            result["candidate_label_association"] = {"conditional_one_sided_p": None, "between_minus_within": None,
                                                       "reason": "a between-cluster distance requires two observed clusters"}
        else:
            result["candidate_label_association"] = COMMON["label_association"](cfg, candidates)
    return result


def verify_rounds(new, scenario):
    cfg, rows, records, summary = new
    assert len(rows) == len(records) == summary["rounds_completed"] == 5
    rates = cfg["pruning_rates"]
    initial_domains = cfg["initial_label_offsets"]
    designated = set(map(str, cfg["shifted_subjects"]))
    counts = cfg["partition"]["class_counts_by_client"]
    train_samples = {i: sum(values) for i, values in counts["train"].items()}
    test_samples = {i: sum(values) for i, values in counts["test"].items()}
    diagnostics = []
    for n, (row, record) in enumerate(zip(rows, records, strict=True), 1):
        people = record["clients"]
        assert n == record["round"] == int(row["round"])
        assert len(people) == int(row["clients"]) == 30 and people.keys() == rates.keys()
        assert row["after_shift"].lower() == "false"
        assert all(math.isfinite(float(row[k])) and float(row[k]) >= 0 for k in BASE["TIMING"])
        assert BASE["close"](row["server_s"], float(row["receive_s"]) + float(row["dispatch_s"]))
        assert not int(row["triggered"]) and not int(row["migrated"]), (scenario, n, row)
        for phase, name in (("pre", "macro_accuracy_pre"), ("post", "macro_accuracy")):
            assert BASE["close"](row[name], mean(client[phase]["accuracy"] for client in people.values()))
        for key in ("download_bytes", "upload_bytes", "train_conv_linear_flops"):
            assert int(row[key]) == sum(client[key] for client in people.values())
        observed_sizes = Counter(str(p["cluster"]) for p in people.values())
        assert observed_sizes == {k: v for k, v in BASE["read_json"](row["cluster_sizes"]).items() if v}
        if n < 5:
            assert observed_sizes == {"0": 30}, (scenario, n, observed_sizes)
        assert int(row["emd_solves"]) == (120 if n == 5 else 0), (scenario, n)
        assert row["strategy"] == ("warmup_split" if n == 5 else "shared_prefix_warmup")
        assert row["reclustered"].lower() == "false"
        for i, person in people.items():
            assert person["rho"] == rates[i] and person["label_offset"] == initial_domains[i]
            assert not person["shifted"] and person["in_shift_group"] == (i in designated)
            assert person["source_cluster"] == 0 and not person["triggered"] and not person["migrated"]
            assert person["migration_reason"] is None and person["migration_age"] == 3
            assert BASE["close"](person["dispatch_alpha"], 0.7)
            assert person["warmup_phase"] is True
            assert (person["warmup_diagnostic"] is not None) is (n in DIAGNOSTIC_ROUNDS)
            assert person["candidate_similarities"] == {}
            assert all(person[key] is None for key in ("cost", "threshold", "transport_cost", "direction_cosine"))
            cache_cost = person["warmup_cache_transport_cost"]
            if n == 5:
                assert isinstance(cache_cost, (int, float)) and math.isfinite(cache_cost) and cache_cost >= 0
            else:
                assert cache_cost is None
            for phase in ("pre", "post"):
                stat = person[phase]
                assert 0 <= stat["correct"] <= stat["samples"] == test_samples[i]
                assert BASE["close"](stat["accuracy"], stat["correct"] / stat["samples"])
            training = person["training"]
            assert training["samples"] == train_samples[i]
            assert training["examples_seen"] == train_samples[i] * cfg["local_epochs"]
            assert training["steps"] == cfg["local_epochs"] * math.ceil(train_samples[i] / cfg["batch_size"])
            assert BASE["close"](training["loss"], training["ce_loss"] + training["sar_loss"])
            gamma = min(1.0, person["migration_age"] / 3.0)
            assert BASE["close"](training["gamma_mig"], gamma)
            assert BASE["close"](training["sar_weight"], 0.01 * rates[i] * gamma)
        if n in DIAGNOSTIC_ROUNDS:
            diagnostics.append(round_diagnostic(row, record, scenario, cfg))
        if n == 5:
            applied = candidate_people(record)
            assert all(p["cluster"] == applied[i]["cluster"] for i, p in people.items()), scenario
    assert int(summary["last_round"]["round"]) == 5
    assert BASE["close"](summary["last_round"]["macro_accuracy"], rows[-1]["macro_accuracy"])
    assert summary["total_emd_solves"] == sum(int(row["emd_solves"]) for row in rows)
    return {
        "verified_round_rows": len(rows), "verified_client_rows": sum(len(r["clients"]) for r in records),
        "actual_shared_cluster_rounds": [1, 2, 3, 4], "candidate_application_round": 5,
        "actual_cluster_sizes_each_round": [BASE["read_json"](r["cluster_sizes"]) for r in rows],
        "static_trigger_events": sum(int(r["triggered"]) for r in rows),
        "static_migration_events": sum(int(r["migrated"]) for r in rows),
        "emd_solves_each_round": [int(r["emd_solves"]) for r in rows],
        "diagnostics": diagnostics,
    }


def compare_r1_local_records(new, earlier):
    current = new[2][0]["clients"]
    prior = earlier[2][0]["clients"]
    fields = ("pre", "post", "training")
    assert new[2][0]["round"] == earlier[2][0]["round"] == 1
    assert current.keys() == prior.keys() and len(current) == 30
    mismatched = {}
    for client_id in sorted(current, key=int):
        changed = [field for field in fields if current[client_id][field] != prior[client_id][field]]
        if changed:
            mismatched[client_id] = changed
    return {
        "round": 1,
        "fields_compared": fields,
        "expected_records": len(current),
        "exact_client_record_matches": len(current) - len(mismatched),
        "matches_every_client_exactly": not mismatched,
        "mismatched_client_fields": mismatched,
        "scope": "pre/post evaluation and local training telemetry; excludes runtime and server-only fields",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT)
    parser.add_argument("--baseline", type=Path, default=REFERENCE)
    opts = parser.parse_args()
    output = {"scenarios": {}, "diagnostics": "R1 candidate only; R5 candidate applied", "seed": 42}
    for scenario in SCENARIOS:
        new = BASE["read"](opts.results, scenario, "clusflot")
        older = BASE["read"](opts.baseline, scenario, "clusflot")
        changes = compare_config(new[0], older[0], scenario)
        checks = verify_rounds(new, scenario)
        r1, r5 = checks["diagnostics"]
        gates = {"r5_every_cluster_represents_all_four_rho":
                 r5["candidate_pruning_contingency"]["every_r1_cluster_represents_all_four_rho"]}
        if scenario == "feature-static":
            old_rotation = r1["candidate_rotation_contingency"]
            new_rotation = r5["candidate_rotation_contingency"]
            changes_between_rounds = {
                "matched_clients": new_rotation["hungarian_matched_clients"] - old_rotation["hungarian_matched_clients"],
                "rotation_ari": new_rotation["adjusted_rand_index"] - old_rotation["adjusted_rand_index"],
            }
            gates["numeric_rotation_threshold_was_specified"] = False
        else:
            old_label = r1["candidate_label_association"]
            new_label = r5["candidate_label_association"]
            p1, p5 = old_label["conditional_one_sided_p"], new_label["conditional_one_sided_p"]
            h1, h5 = old_label["between_minus_within"], new_label["between_minus_within"]
            changes_between_rounds = {
                "conditional_p": p5 - p1 if p1 is not None and p5 is not None else None,
                "hellinger_separation": h5 - h1 if h1 is not None and h5 is not None else None,
            }
            gates["r5_conditional_p_below_0_001"] = p5 is not None and p5 < 0.001
            gates["both_label_gates_pass"] = gates["r5_every_cluster_represents_all_four_rho"] and gates["r5_conditional_p_below_0_001"]
        checks.update({"method_settings_changes_vs_step7": changes, "split_sha256": new[0]["split_sha256"],
                       "r1_local_training_comparison_vs_step7": compare_r1_local_records(new, older),
                       "round_5_minus_round_1": changes_between_rounds, "gates": gates})
        output["scenarios"][scenario] = checks
    print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
