"""Audit the fixed five-round GroupNorm health check and A/B/C candidates."""
from __future__ import annotations

import argparse
import json
import math
import runpy
from collections import Counter
from pathlib import Path
from statistics import mean, median


PRIOR = runpy.run_path(str(Path(__file__).with_name("clusflot_bias_rms_warmup_audit.py")))
BASE, COMMON = PRIOR["BASE"], PRIOR["COMMON"]
ROOT = Path("artifacts/day4/hotfix/step11/groupnorm-health")
REFERENCE = Path("artifacts/day4/hotfix/step10/bias-rms-warmup")
SCENARIOS = ("feature-static", "label-static")
MODES = ("A", "B", "C")
DIAG_ROUNDS = (1, 5)
# The production schema is bound here so integrity checks and metrics read
# the same explicit fields.
MODE_FIELDS = ("panel_clusters",)
FIRST_CE_FIELDS = ("training", "conv1_gradients", "first_step_l2")
STEP_MEAN_FIELDS = ("training", "conv1_gradients", "mean_step_l2")
STEP_RMS_FIELDS = ("training", "conv1_gradients", "rms_step_l2")
RAW_UPDATE_FIELDS = ("warmup_diagnostic", "raw_l2", 0)
CENTERED_UPDATE_FIELDS = ("warmup_diagnostic", "centered_l2", 0)


NORMALIZATION = {"type": "GroupNorm", "num_groups": 1, "affine": False, "eps": 1e-5,
                 "placement": "after_each_conv_before_relu"}
GRADIENT_MONITOR = {
    "prefix_channels": 8, "parameters": "first_conv_prefix_weight_and_bias",
    "scope": "loss_gradient_before_optimizer_step", "step_averaging": "equal_optimizer_steps",
    "first_step_ce_equivalent": True,
}
PANEL_SETTINGS = {
    "embedding_panel": True, "layerwise_centering": False, "bias_rms_embedding": False,
    "warmup_embedding": "same_snapshot_ABC_panel", "warmup_applied_panel": "C",
    "warmup_panel_definitions": {
        "A": "raw_full_ot_classifier_update",
        "B": "raw_conv_prefix_centered_within_rho",
        "C": "unit_rho_centered_conv_plus_unit_global_centered_full_ot_classifier",
    },
    "warmup_head_projection": "sparse_ot_same_plan_upload_minus_dispatch",
    "warmup_head_reference": "shared_model_before_round_aggregation",
    "warmup_singleton_centering": "zero_conv_residual", "warmup_embedding_dtype": "float64",
    "warmup_diagnostic_ot": "fresh_per_client_once_shared_by_three_panels",
}
REMOVED_FROM_STEP10 = {
    "warmup_embedding_unit_normalize", "warmup_embedding_renormalize",
    "warmup_zero_rms_policy", "warmup_rms_target",
}


def nested(value, fields):
    for field in fields:
        value = value[field]
    return value


def candidates(record, mode):
    return {i: dict(p, cluster=nested(p["warmup_diagnostic"], MODE_FIELDS)[mode])
            for i, p in record["clients"].items()}


def compare_config(cfg, control, scenario):
    expected_settings = {key: value for key, value in control["method_settings"].items()
                         if key not in REMOVED_FROM_STEP10}
    expected_settings.update(PANEL_SETTINGS)
    expected = dict(control, architecture="CIFAR10CNN+GroupNorm", groupnorm=True, normalization=NORMALIZATION,
                    conv1_gradient_monitor=GRADIENT_MONITOR, method_settings=expected_settings)
    BASE["parity"](cfg, expected, cfg.keys() | expected.keys(), f"{scenario} Step11 exact matched configuration")
    assert cfg["rounds"] == 5 and cfg["method"] == "clusflot"
    assert cfg.get("batchnorm_policy") in (None, "none", "disabled") and cfg.get("local_batchnorm", False) is False
    settings, before = cfg["method_settings"], control["method_settings"]
    assert settings["warmup_rounds"] == 5 and settings["alpha"] == 0.7 and settings["sar_lambda"] == 0.01
    return {key: [before.get(key), settings.get(key)] for key in before.keys() | settings.keys()
            if before.get(key) != settings.get(key)}


def verify_warmup(data, scenario):
    cfg, rows, logs, summary = data
    assert len(rows) == len(logs) == summary["rounds_completed"] == 5
    rhos = cfg["pruning_rates"]
    domains = cfg["initial_label_offsets"]
    shift_designation = set(map(str, cfg["shifted_subjects"]))
    hist = cfg["partition"]["class_counts_by_client"]
    train_n = {i: sum(v) for i, v in hist["train"].items()}
    test_n = {i: sum(v) for i, v in hist["test"].items()}
    assert rhos.keys() == domains.keys() == train_n.keys() == test_n.keys()
    assert sum(train_n.values()) == 50000 and sum(test_n.values()) == 10000
    result = []
    for n, (row, record) in enumerate(zip(rows, logs, strict=True), 1):
        people = record["clients"]
        assert int(row["round"]) == record["round"] == n
        assert len(people) == int(row["clients"]) == 30 and people.keys() == rhos.keys()
        assert row["after_shift"].lower() == row["reclustered"].lower() == "false"
        assert int(row["triggered"]) == int(row["migrated"]) == 0
        assert row["strategy"] == ("warmup_split" if n == 5 else "shared_prefix_warmup")
        assert all(math.isfinite(float(row[key])) and float(row[key]) >= 0 for key in BASE["TIMING"])
        assert BASE["close"](row["server_s"], float(row["receive_s"]) + float(row["dispatch_s"]))
        for key in ("download_bytes", "upload_bytes", "train_conv_linear_flops"):
            assert int(row[key]) == sum(p[key] for p in people.values())
        for phase, column in (("pre", "macro_accuracy_pre"), ("post", "macro_accuracy")):
            assert BASE["close"](row[column], mean(p[phase]["accuracy"] for p in people.values()))
        sizes = Counter(str(p["cluster"]) for p in people.values())
        assert sizes == {k: v for k, v in BASE["read_json"](row["cluster_sizes"]).items() if v}
        if n < 5:
            assert sizes == {"0": 30}, (scenario, n, sizes)
        for i, p in people.items():
            assert p["rho"] == rhos[i] and p["label_offset"] == domains[i] and p["source_cluster"] == 0
            assert not p["shifted"] and p["in_shift_group"] == (i in shift_designation)
            assert p["warmup_phase"] is True and p["migration_age"] == 3 and p["migration_reason"] is None
            assert not p["triggered"] and not p["migrated"] and BASE["close"](p["dispatch_alpha"], 0.7)
            assert p["candidate_similarities"] == {}
            assert all(p[key] is None for key in ("cost", "threshold", "transport_cost", "direction_cosine"))
            assert p["warmup_diagnostic_emd_solves"] == (4 if n in DIAG_ROUNDS else 0)
            assert p["warmup_transition_emd_solves"] == (4 if n == 5 else 0)
            d = p["warmup_diagnostic"]
            assert (d is not None) is (n in DIAG_ROUNDS)
            if d is not None:
                assignments = nested(d, MODE_FIELDS)
                assert set(assignments) == set(MODES)
                assert all(type(c) is int and c in range(3) for c in assignments.values())
                assert d["applied"] is (n == 5)
                assert d["applied_panel"] == ("C" if n == 5 else None)
                assert d["cluster"] == assignments["C"]
                assert d["vector_dimensions"] == {"A": 2570, "B": 224, "C": 2794}
                assert d["conv_prefix_width"] == 8 and d["head_reference_width"] == 256
                digest = d["input_sha256"]
                assert len(digest) == 64 and all(h in "0123456789abcdef" for h in digest)
                for key in ("raw_l2", "centered_l2", "c_unit_l2"):
                    assert len(d[key]) == 2 and all(math.isfinite(x) and x >= 0 for x in d[key]), (scenario, n, i, key)
                for centered, unit in zip(d["centered_l2"], d["c_unit_l2"], strict=True):
                    assert math.isclose(unit, centered / max(centered, 1e-12), abs_tol=1e-8)
                if n == 5:
                    assert p["cluster"] == assignments["C"]
            if n == 5:
                assert math.isfinite(p["warmup_cache_transport_cost"]) and p["warmup_cache_transport_cost"] >= 0
            else:
                assert p["warmup_cache_transport_cost"] is None
            for phase in ("pre", "post"):
                v = p[phase]
                assert 0 <= v["correct"] <= v["samples"] == test_n[i] and BASE["close"](v["accuracy"], v["correct"] / v["samples"])
            training = p["training"]
            assert training["samples"] == train_n[i] and training["examples_seen"] == train_n[i] * cfg["local_epochs"]
            assert training["steps"] == cfg["local_epochs"] * math.ceil(train_n[i] / cfg["batch_size"])
            assert BASE["close"](training["loss"], training["ce_loss"] + training["sar_loss"])
            assert BASE["close"](training["gamma_mig"], 1.0) and BASE["close"](training["sar_weight"], 0.01 * rhos[i])
            gradients = training["conv1_gradients"]
            assert gradients["prefix_channels"] == 8 and gradients["parameter_elements"] == 224
            assert gradients["steps"] == training["steps"]
            assert gradients["scope"] == "loss_gradient_before_optimizer_step"
            assert gradients["first_step_ce_equivalent"] is True
            for fields in (FIRST_CE_FIELDS, STEP_MEAN_FIELDS, STEP_RMS_FIELDS):
                value = nested(p, fields)
                assert math.isfinite(value) and value >= 0, (scenario, n, i, fields)
            assert gradients["rms_step_l2"] + 1e-10 >= gradients["mean_step_l2"]
            assert gradients["rms_step_l2"] + 1e-10 >= gradients["first_step_l2"] / math.sqrt(gradients["steps"])
        diagnostic_solves = sum(p["warmup_diagnostic_emd_solves"] for p in people.values())
        transition_solves = sum(p["warmup_transition_emd_solves"] for p in people.values())
        assert int(row["emd_solves"]) == diagnostic_solves + transition_solves
        result.append({"round": n, "actual_cluster_sizes": dict(sizes), "shared_diagnostic_emd_solves": diagnostic_solves,
                       "transition_emd_solves": transition_solves, "applied_partition": "C" if n == 5 else None})
    assert summary["total_emd_solves"] == sum(r["shared_diagnostic_emd_solves"] + r["transition_emd_solves"] for r in result) == 360
    return {"verified_rounds": 5, "verified_clients": 150, "static_trigger_events": 0, "static_migration_events": 0,
            "total_emd_solves": 360, "rounds": result}


def norm_statistics(numbers):
    assert numbers and all(math.isfinite(x) and x >= 0 for x in numbers)
    return {"min": min(numbers), "mean": mean(numbers), "median": median(numbers), "max": max(numbers),
            "rms": math.sqrt(mean(x * x for x in numbers))}


def ratio(num, den):
    return num / den if den > 0 else None


def training_health(record):
    people = record["clients"]
    paths = {
        "first_step_CE_common_conv1_gradient_norm": FIRST_CE_FIELDS,
        "step_mean_total_loss_common_conv1_gradient_norm": STEP_MEAN_FIELDS,
        "step_rms_total_loss_common_conv1_gradient_norm": STEP_RMS_FIELDS,
        "raw_common_conv1_parameter_update_norm": RAW_UPDATE_FIELDS,
        "rho_centered_common_conv1_parameter_update_norm": CENTERED_UPDATE_FIELDS,
    }
    report = {"groups": {}, "fullwidth_to_rho075": {}}
    diag = [p["warmup_diagnostic"] for p in people.values()]
    head_mean = diag[0]["head_global_centered_mean_l2"]
    assert all(d["head_global_centered_mean_l2"] == head_mean for d in diag)
    assert math.isfinite(head_mean) and 0 <= head_mean <= 1e-11 * max(mean(d["raw_l2"][1] for d in diag), 1e-12) + 1e-14
    for rho in BASE["RATES"]:
        group = [p for p in people.values() if p["rho"] == rho]
        stats = [p["warmup_diagnostic"] for p in group]
        residual = stats[0]["conv_group_centered_mean_l2"]
        assert all(d["rho_group_size"] == len(group) and d["conv_group_centered_mean_l2"] == residual for d in stats)
        assert math.isfinite(residual) and 0 <= residual <= 1e-11 * max(mean(d["raw_l2"][0] for d in stats), 1e-12) + 1e-14
        report["groups"][str(rho)] = {
            "clients": len(group), "conv_rho_group_centered_mean_l2": residual,
            **{key: norm_statistics([nested(p, path) for p in group]) for key, path in paths.items()},
        }
    full, narrow = report["groups"]["0.0"], report["groups"]["0.75"]
    report["fullwidth_to_rho075"] = {
        metric: {stat: ratio(full[metric][stat], narrow[metric][stat]) for stat in ("mean", "rms")} for metric in paths
    }
    report["head_global_centered_mean_l2"] = head_mean
    report["distinct_raw_input_digests"] = len({d["input_sha256"] for d in diag})
    return report


def panel_branch_energy(record):
    diagnostics = [p["warmup_diagnostic"] for p in record["clients"].values()]
    output = {"branch_order": ["conv1_common_prefix", "full_OT_classifier"]}
    for name, key in (("centered_raw", "centered_l2"), ("C_post_unit_normalization", "c_unit_l2")):
        energies = [sum(d[key][i] ** 2 for d in diagnostics) for i in range(2)]
        total = sum(energies)
        output[name] = {"summed_squared_norm": energies,
                        "energy_fractions": [ratio(e, total) for e in energies]}
    return output


def metrics_for_partition(record, mode, scenario, cfg):
    people = candidates(record, mode)
    pruning = COMMON["pruning_report"](people)
    output = {"cluster_pruning_contingency": pruning}
    if scenario == "feature-static":
        projection = dict(record, clients=people)
        output["rotation"] = BASE["feature_r1"]((cfg, [], [projection], {}))
    else:
        output["label_association"] = (COMMON["label_association"](cfg, people) if len(pruning["sizes"]) > 1
                                       else {"conditional_one_sided_p": None, "between_minus_within": None})
    return output


def outcome(run, control):
    report = {}
    for n in DIAG_ROUNDS:
        current = run[2][n - 1]["clients"]
        previous = control[2][n - 1]["clients"]
        assert current.keys() == previous.keys()
        cm = {stage: mean(p[stage]["accuracy"] for p in current.values()) for stage in ("pre", "post")}
        pm = {stage: mean(p[stage]["accuracy"] for p in previous.values()) for stage in ("pre", "post")}
        report[str(n)] = {"groupnorm": cm, "step10_no_normalization": pm,
                          "groupnorm_minus_step10_pp": {stage: 100 * (cm[stage] - pm[stage]) for stage in cm}}
    return report


def historic_conv_update_stats(record):
    people = record["clients"]
    fields = ("raw_l2", "centered_l2")
    groups = {}
    for rho in BASE["RATES"]:
        current = [p["warmup_diagnostic"] for p in people.values() if p["rho"] == rho]
        groups[str(rho)] = {field: norm_statistics([p[field][0] for p in current]) for field in fields}
    full, narrow = groups["0.0"], groups["0.75"]
    ratios = {field: {stat: ratio(full[field][stat], narrow[field][stat]) for stat in ("mean", "rms")} for field in fields}
    return {"groups": groups, "fullwidth_to_rho075": ratios, "measured_gradients_available": False}


def historic_rms_reference(report, scenario):
    energy = report["scenarios"][scenario]["candidate_diagnostics"][-1]["rms_energy"]
    full = energy["by_rho"]["0.0"]
    narrow = energy["by_rho"]["0.75"]
    return {
        "step10_r5_rho075_gain": narrow["gain"],
        "step10_r5_global_target_rms": energy["rms_all_from_unscaled_centered_conv"],
        "step10_r5_fullwidth_centered_conv_update_rms": full["conv_rms_before_gain"],
        "step10_r5_rho075_centered_conv_update_rms": narrow["conv_rms_before_gain"],
        "step10_r5_actual_fullwidth_to_rho075_centered_rms_ratio": ratio(full["conv_rms_before_gain"], narrow["conv_rms_before_gain"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT)
    parser.add_argument("--step10", type=Path, default=REFERENCE)
    opts = parser.parse_args()
    baseline_rms = json.loads((opts.step10 / "diagnostic.json").read_text())
    output = {"seed": 42, "applied_partition": "C preselected", "scenarios": {}, "verified_total_client_records": 300}
    for scenario in SCENARIOS:
        new = BASE["read"](opts.results, scenario, "clusflot")
        old = BASE["read"](opts.step10, scenario, "clusflot")
        changes = compare_config(new[0], old[0], scenario)
        integrity = verify_warmup(new, scenario)
        diagnosis = {}
        for n in DIAG_ROUNDS:
            record = new[2][n - 1]
            diagnosis[str(n)] = {
                "applied": "C" if n == 5 else None,
                "candidates": {m: metrics_for_partition(record, m, scenario, new[0]) for m in MODES},
                "gradient_and_update_health": training_health(record),
                "embedding_branch_energy": panel_branch_energy(record),
                "step10_no_norm_parameter_update_reference": historic_conv_update_stats(old[2][n - 1]),
            }
        output["scenarios"][scenario] = {
            "split_sha256": new[0]["split_sha256"], "settings_changes_vs_step10": changes,
            "integrity": integrity, "diagnostic_rounds": diagnosis,
            "macro_accuracy_vs_step10_before_partition_application": outcome(new, old),
            "step10_rms_reference": historic_rms_reference(baseline_rms, scenario),
        }
    print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
