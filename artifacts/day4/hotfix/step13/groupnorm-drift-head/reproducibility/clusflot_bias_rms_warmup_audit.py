"""Audit Step 10 RMS-balanced convolution-prefix and centered classifier-bias warm-up."""
from __future__ import annotations

import argparse
import json
import math
import runpy
from collections import Counter
from pathlib import Path
from statistics import mean


PREVIOUS = runpy.run_path(str(Path(__file__).with_name("clusflot_layerwise_warmup_audit.py")))
BASE, COMMON = PREVIOUS["BASE"], PREVIOUS["COMMON"]
ROOT = Path("artifacts/day4/hotfix/step10/bias-rms-warmup")
STEP8 = Path("artifacts/day4/hotfix/step8/centered-warmup")
STEP9 = Path("artifacts/day4/hotfix/step9/layerwise-warmup")
SCENARIOS = ("feature-static", "label-static")
DIAGNOSTIC_ROUNDS = (1, 5)
BIAS_RMS_SETTINGS = {
    "bias_rms_embedding": True,
    "layerwise_centering": False,
    "warmup_embedding": "raw_conv_prefix_rho_centered_rms_matched_and_raw_bias_global_centered",
    "warmup_embedding_unit_normalize": False,
    "warmup_embedding_renormalize": False,
    "warmup_head_projection": "raw_bias_upload_minus_actual_dispatch",
    "warmup_head_reference": "class_coordinates_no_transport",
    "warmup_singleton_centering": "zero_conv_residual",
    "warmup_zero_rms_policy": "keep_zero_residual_scale_zero",
    "warmup_rms_target": "all_clients_equal_weight_centered_conv_rms_before_scaling",
    "warmup_embedding_dtype": "float64",
    "warmup_diagnostic_ot": "none",
}


def compare_config(cfg, earlier, best, scenario):
    keys = (cfg.keys() | earlier.keys() | best.keys()) - {"method_settings"}
    BASE["parity"](cfg, earlier, keys, f"{scenario} Step9 shared settings")
    BASE["parity"](cfg, best, keys, f"{scenario} Step8 shared settings")
    BASE["check_config"](cfg, scenario, "clusflot", 5)
    before = best["method_settings"]
    settings = cfg["method_settings"]
    changes = {key: [before.get(key), settings.get(key)] for key in before.keys() | settings.keys()
               if before.get(key) != settings.get(key)}
    assert settings == dict(before, **BIAS_RMS_SETTINGS), (scenario, changes)
    assert settings == dict(earlier["method_settings"], **BIAS_RMS_SETTINGS), (scenario, "Step9 method config")
    return changes


def verify_warmup(data, scenario):
    cfg, rounds, records, summary = data
    assert len(rounds) == len(records) == summary["rounds_completed"] == 5
    rhos = cfg["pruning_rates"]
    domains = cfg["initial_label_offsets"]
    designated = set(map(str, cfg["shifted_subjects"]))
    class_counts = cfg["partition"]["class_counts_by_client"]
    train_n = {i: sum(class_counts["train"][i]) for i in class_counts["train"]}
    test_n = {i: sum(class_counts["test"][i]) for i in class_counts["test"]}
    assert rhos.keys() == domains.keys() == train_n.keys() == test_n.keys()
    assert sum(train_n.values()) == 50000 and sum(test_n.values()) == 10000
    schedule = []
    for number, (row, record) in enumerate(zip(rounds, records, strict=True), 1):
        people = record["clients"]
        assert number == int(row["round"]) == record["round"] and len(people) == int(row["clients"]) == 30
        assert people.keys() == rhos.keys() and row["after_shift"].lower() == row["reclustered"].lower() == "false"
        active = Counter(str(p["cluster"]) for p in people.values())
        assert active == {key: value for key, value in BASE["read_json"](row["cluster_sizes"]).items() if value}
        assert int(row["triggered"]) == int(row["migrated"]) == 0
        assert row["strategy"] == ("warmup_split" if number == 5 else "shared_prefix_warmup")
        assert int(row["emd_solves"]) == (120 if number == 5 else 0)
        assert all(math.isfinite(float(row[key])) and float(row[key]) >= 0 for key in BASE["TIMING"])
        assert BASE["close"](row["server_s"], float(row["dispatch_s"]) + float(row["receive_s"]))
        for column in ("download_bytes", "upload_bytes", "train_conv_linear_flops"):
            assert int(row[column]) == sum(p[column] for p in people.values())
        for phase, column in (("pre", "macro_accuracy_pre"), ("post", "macro_accuracy")):
            assert BASE["close"](row[column], mean(p[phase]["accuracy"] for p in people.values()))
        if number < 5:
            assert active == {"0": 30}, (scenario, number, active)
        for client_id, p in people.items():
            assert p["source_cluster"] == 0 and p["rho"] == rhos[client_id] and p["label_offset"] == domains[client_id]
            assert not p["shifted"] and p["in_shift_group"] == (client_id in designated)
            assert p["warmup_phase"] is True and p["migration_age"] == 3 and p["migration_reason"] is None
            assert BASE["close"](p["dispatch_alpha"], 0.7) and not p["triggered"] and not p["migrated"]
            assert p["candidate_similarities"] == {}
            assert all(p[key] is None for key in ("cost", "threshold", "transport_cost", "direction_cosine"))
            d = p["warmup_diagnostic"]
            assert (d is not None) is (number in DIAGNOSTIC_ROUNDS)
            cache_cost = p["warmup_cache_transport_cost"]
            assert p["warmup_diagnostic_emd_solves"] == 0
            assert p["warmup_transition_emd_solves"] == (4 if number == 5 else 0)
            if number == 5:
                assert p["cluster"] == d["cluster"]
                assert isinstance(cache_cost, (float, int)) and math.isfinite(cache_cost) and cache_cost >= 0
            else:
                assert cache_cost is None
            if d is not None:
                assert d["applied"] is (number == 5)
            for phase in ("pre", "post"):
                scores = p[phase]
                assert 0 <= scores["correct"] <= scores["samples"] == test_n[client_id]
                assert BASE["close"](scores["accuracy"], scores["correct"] / scores["samples"])
            t = p["training"]
            assert t["samples"] == train_n[client_id] and t["examples_seen"] == train_n[client_id] * cfg["local_epochs"]
            assert t["steps"] == cfg["local_epochs"] * math.ceil(train_n[client_id] / cfg["batch_size"])
            assert BASE["close"](t["loss"], t["ce_loss"] + t["sar_loss"])
            assert BASE["close"](t["gamma_mig"], 1.0) and BASE["close"](t["sar_weight"], 0.01 * rhos[client_id])
        schedule.append({"round": number, "actual_cluster_sizes": dict(active), "diagnostic_emd_solves": 0,
                         "transition_emd_solves": int(row["emd_solves"])})
    assert summary["total_emd_solves"] == 120 and BASE["close"](summary["last_round"]["macro_accuracy"], rounds[-1]["macro_accuracy"])
    return {"verified_rounds": 5, "verified_clients": 150, "trigger_events": 0, "migration_events": 0,
            "total_emd_solves": 120, "per_round": schedule}


def rms_energy(record):
    """Recompute all RMS quantities and branch energies from client norms."""
    groups = {rho: [] for rho in BASE["RATES"]}
    for client in record["clients"].values():
        data = client["warmup_diagnostic"]
        assert data["vector_dimensions"] == [224, 10]
        assert data["conv_prefix_width"] == 8 and data["bias_dimensions"] == 10
        assert data["conv_group_centering_applied"] is True
        for key in ("raw_l2", "centered_l2", "residual_l2", "layer_energy_fraction"):
            assert len(data[key]) == 2 and all(math.isfinite(x) and x >= 0 for x in data[key]), (record["round"], key)
        for key in ("conv_rms_before", "conv_rms_after", "conv_rms_all", "conv_rms_scale", "conv_energy_before",
                    "conv_energy_after", "conv_group_residual_mean_l2", "bias_global_residual_mean_l2"):
            assert math.isfinite(data[key]) and data[key] >= 0, (record["round"], key)
        groups[client["rho"]].append(data)

    def rms(norms):
        return math.sqrt(mean(x * x for x in norms))

    def close(a, b):
        return math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-12)

    all_diag = [data for rows in groups.values() for data in rows]
    initial = [p["centered_l2"][0] for p in all_diag]
    expected_global_rms = rms(initial)
    before_energy = sum(x * x for x in initial)
    reported = all_diag[0]
    global_keys = ("conv_rms_all", "conv_energy_before", "conv_energy_after",
                   "bias_global_residual_mean_l2", "layer_energy_fraction")
    assert all(all(p[key] == reported[key] for key in global_keys) for p in all_diag)
    assert close(reported["conv_rms_all"], expected_global_rms) and close(reported["conv_energy_before"], before_energy)
    out = {}
    positive_clients = 0
    for rho, rows in groups.items():
        old = [p["centered_l2"][0] for p in rows]
        new = [p["residual_l2"][0] for p in rows]
        group_rms = rms(old)
        after_rms = rms(new)
        gain = expected_global_rms / group_rms if group_rms else 0.0
        positive_clients += len(rows) if group_rms else 0
        group_center = rows[0]["conv_group_residual_mean_l2"]
        for d, old_norm, new_norm in zip(rows, old, new, strict=True):
            assert d["rho_group_size"] == len(rows)
            assert close(d["conv_rms_before"], group_rms) and close(d["conv_rms_after"], after_rms)
            assert d["conv_zero_rms"] is (group_rms == 0)
            assert close(d["conv_rms_scale"], gain) and close(new_norm, old_norm * gain)
            assert close(d["residual_l2"][1], d["centered_l2"][1])
            assert d["conv_group_residual_mean_l2"] == group_center
        assert close(after_rms, expected_global_rms if group_rms else 0.0)
        mean_raw = mean(d["raw_l2"][0] for d in rows)
        assert group_center <= 1e-11 * max(mean_raw, after_rms, 1e-12) + 1e-14
        out[str(rho)] = {"clients": len(rows), "conv_rms_before_gain": group_rms,
                         "conv_rms_after_gain": after_rms, "gain": gain,
                         "zero_conv_rms": group_rms == 0, "conv_group_residual_mean_l2": group_center}
    after_energy = sum(p["residual_l2"][0] ** 2 for p in all_diag)
    bias_energy = sum(p["residual_l2"][1] ** 2 for p in all_diag)
    assert close(reported["conv_energy_after"], after_energy)
    assert reported["bias_global_residual_mean_l2"] <= 1e-11 * max(mean(d["raw_l2"][1] for d in all_diag), 1e-12) + 1e-14
    expected_after = before_energy * positive_clients / len(all_diag)
    assert close(after_energy, expected_after)
    total = after_energy + bias_energy
    expected_fractions = [x / total for x in (after_energy, bias_energy)] if total else [0.0, 0.0]
    assert all(close(a, b) for a, b in zip(reported["layer_energy_fraction"], expected_fractions, strict=True))
    gains = [row["gain"] for row in out.values()]
    return {
        "dims": [224, 10], "branches": ["first_conv_prefix", "classifier_bias"],
        "rms_all_from_unscaled_centered_conv": expected_global_rms, "by_rho": out,
        "gain_range": [min(gains), max(gains)], "positive_group_clients": positive_clients,
        "conv_energy_before_gain": before_energy, "conv_energy_after_gain": after_energy,
        "expected_conv_energy_after_gain_accounting_for_zero_groups": expected_after,
        "conv_energy_preserved": close(before_energy, after_energy),
        "conv_energy_after_minus_before": after_energy - before_energy,
        "bias_residual_energy": bias_energy, "reported_branch_energy_fractions": reported["layer_energy_fraction"],
        "conv_energy_share": after_energy / total if total else None,
        "bias_energy_share": bias_energy / total if total else None,
        "max_conv_group_residual_mean_l2": max(x["conv_group_residual_mean_l2"] for x in out.values()),
        "bias_global_residual_mean_l2": reported["bias_global_residual_mean_l2"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT)
    parser.add_argument("--step8", type=Path, default=STEP8)
    parser.add_argument("--step9", type=Path, default=STEP9)
    args = parser.parse_args()
    output = {"seed": 42, "verified_total_client_records": 300, "scenarios": {}}
    for scenario in SCENARIOS:
        new = BASE["read"](args.results, scenario, "clusflot")
        old = BASE["read"](args.step9, scenario, "clusflot")
        reference = BASE["read"](args.step8, scenario, "clusflot")
        cfg_changes = compare_config(new[0], old[0], reference[0], scenario)
        integrity = verify_warmup(new, scenario)
        replay = PREVIOUS["equal_client_training"](new, old)
        partitions = []
        for n in DIAGNOSTIC_ROUNDS:
            row, record = new[1][n - 1], new[2][n - 1]
            now = PREVIOUS["partition_report"](row, record, new[0], scenario)
            before = PREVIOUS["partition_report"](old[1][n - 1], old[2][n - 1], old[0], scenario)
            step8_partition = PREVIOUS["partition_report"](reference[1][n - 1], reference[2][n - 1], reference[0], scenario)
            partitions.append(dict(now, rms_energy=rms_energy(record),
                                   reference_step9=before, change_vs_step9=PREVIOUS["contrast"](now, before),
                                   reference_step8=step8_partition, change_vs_step8=PREVIOUS["contrast"](now, step8_partition)))
        final = partitions[-1]
        gates = {"r5_every_cluster_represents_all_four_rho": final["pruning_contingency"]["every_r1_cluster_represents_all_four_rho"]}
        if scenario == "feature-static":
            assert final["reference_step8"]["rotation"]["hungarian_matched_clients"] == 25
            assert BASE["close"](final["reference_step8"]["rotation"]["adjusted_rand_index"], 0.5386840202458424)
            delta = final["change_vs_step8"]
            gates["r5_matching_above_step8"] = delta["matched_clients_delta"] > 0
            gates["r5_ari_above_step8"] = delta["rotation_ari_delta"] > 0
        else:
            p = final["label_association"]["conditional_one_sided_p"]
            gates["r5_conditional_p_below_0_001"] = p is not None and p < 0.001
        gates["all_scenario_gates_pass"] = all(gates.values())
        output["scenarios"][scenario] = {"split_sha256": new[0]["split_sha256"], "method_settings_changes_vs_step8": cfg_changes,
                                         "integrity": integrity, "client_training_replay_vs_step9": replay,
                                         "candidate_diagnostics": partitions, "gates": gates}
    print(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
