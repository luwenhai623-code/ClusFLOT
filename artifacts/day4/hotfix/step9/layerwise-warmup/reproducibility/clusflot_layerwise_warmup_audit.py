"""Independent audit of Step 9 layerwise-centered CIFAR warm-up diagnostics."""
from __future__ import annotations

import argparse
import json
import math
import runpy
from collections import Counter
from pathlib import Path
from statistics import mean


STEP8 = runpy.run_path(str(Path(__file__).with_name("clusflot_centered_warmup_audit.py")))
BASE, COMMON = STEP8["BASE"], STEP8["COMMON"]
ROOT = Path("artifacts/day4/hotfix/step9/layerwise-warmup")
REFERENCE = Path("artifacts/day4/hotfix/step8/centered-warmup")
SCENARIOS = ("feature-static", "label-static")
DIAG_ROUNDS = (1, 5)
NEW_SETTINGS = {
    "layerwise_centering": True,
    "warmup_embedding": "unit_conv_prefix_rho_centered_and_unit_ot_head_global_centered",
    "warmup_embedding_renormalize": False,
    "warmup_head_projection": "sparse_ot_same_plan_upload_minus_dispatch",
    "warmup_head_reference": "shared_model_before_round_aggregation",
    "warmup_singleton_centering": "keep_unit_conv_vector_head_still_global_centered",
    "warmup_diagnostic_ot": "fresh_per_client_at_diagnostic_rounds",
}


def compare_config(cfg, before, scenario):
    assert cfg == dict(before, method_settings=dict(before["method_settings"], **NEW_SETTINGS)), (
        scenario, {k: (before.get(k), cfg.get(k)) for k in before.keys() | cfg.keys() if before.get(k) != cfg.get(k)},
    )
    BASE["check_config"](cfg, scenario, "clusflot", 5)
    return {key: [before["method_settings"].get(key), value] for key, value in NEW_SETTINGS.items()}


def equal_client_training(new, previous):
    fields = ("pre", "post", "training")
    discrepancies = []
    round_counts = []
    for n, (a, b) in enumerate(zip(new[2], previous[2], strict=True), 1):
        assert a["round"] == b["round"] == n
        now, old = a["clients"], b["clients"]
        assert len(now) == 30 and now.keys() == old.keys()
        mismatched = {}
        for client_id, detail in now.items():
            changed = [key for key in fields if detail[key] != old[client_id][key]]
            if changed:
                mismatched[client_id] = changed
        round_counts.append({"round": n, "exact_client_records": 30 - len(mismatched)})
        if mismatched:
            discrepancies.append({"round": n, "client_fields": mismatched})
    return {
        "fields": fields, "round_counts": round_counts,
        "verified_clients": 150, "exact_client_records": sum(x["exact_client_records"] for x in round_counts),
        "all_equal": not discrepancies, "discrepancies": discrepancies,
    }


def verify_warmup(data, scenario):
    cfg, rows, records, summary = data
    assert len(rows) == len(records) == summary["rounds_completed"] == 5
    rhos = cfg["pruning_rates"]
    domains = cfg["initial_label_offsets"]
    designated = set(map(str, cfg["shifted_subjects"]))
    counts = cfg["partition"]["class_counts_by_client"]
    train_n = {i: sum(counts["train"][i]) for i in counts["train"]}
    test_n = {i: sum(counts["test"][i]) for i in counts["test"]}
    assert rhos.keys() == domains.keys() == train_n.keys() == test_n.keys()
    assert sum(train_n.values()) == 50000 and sum(test_n.values()) == 10000
    totals = []
    for n, (row, log) in enumerate(zip(rows, records, strict=True), 1):
        people = log["clients"]
        assert log["round"] == int(row["round"]) == n and len(people) == int(row["clients"]) == 30
        assert people.keys() == rhos.keys()
        assert row["after_shift"].lower() == row["reclustered"].lower() == "false"
        assert int(row["triggered"]) == int(row["migrated"]) == 0
        assert row["strategy"] == ("warmup_split" if n == 5 else "shared_prefix_warmup")
        assert all(math.isfinite(float(row[k])) and float(row[k]) >= 0 for k in BASE["TIMING"])
        assert BASE["close"](row["server_s"], float(row["dispatch_s"]) + float(row["receive_s"]))
        for k in ("download_bytes", "upload_bytes", "train_conv_linear_flops"):
            assert int(row[k]) == sum(c[k] for c in people.values())
        active = Counter(str(p["cluster"]) for p in people.values())
        assert active == {k: v for k, v in BASE["read_json"](row["cluster_sizes"]).items() if v}
        if n < 5:
            assert active == {"0": 30}, (scenario, n, active)
        for col, phase in (("macro_accuracy_pre", "pre"), ("macro_accuracy", "post")):
            assert BASE["close"](row[col], mean(p[phase]["accuracy"] for p in people.values()))
        for i, p in people.items():
            assert p["source_cluster"] == 0 and p["rho"] == rhos[i] and p["label_offset"] == domains[i]
            assert not p["shifted"] and p["in_shift_group"] == (i in designated)
            assert p["warmup_phase"] is True and p["migration_age"] == 3 and p["migration_reason"] is None
            assert BASE["close"](p["dispatch_alpha"], 0.7) and not p["triggered"] and not p["migrated"]
            assert p["candidate_similarities"] == {}
            assert all(p[key] is None for key in ("cost", "threshold", "transport_cost", "direction_cosine"))
            assert p["warmup_diagnostic_emd_solves"] == (4 if n in DIAG_ROUNDS else 0)
            assert p["warmup_transition_emd_solves"] == (4 if n == 5 else 0)
            assert (p["warmup_diagnostic"] is not None) is (n in DIAG_ROUNDS)
            cache_cost = p["warmup_cache_transport_cost"]
            if n == 5:
                assert p["cluster"] == p["warmup_diagnostic"]["cluster"]
                assert isinstance(cache_cost, (int, float)) and math.isfinite(cache_cost) and cache_cost >= 0
            else:
                assert cache_cost is None
            for phase in ("pre", "post"):
                x = p[phase]
                assert 0 <= x["correct"] <= x["samples"] == test_n[i]
                assert BASE["close"](x["accuracy"], x["correct"] / x["samples"])
            t = p["training"]
            assert t["samples"] == train_n[i] and t["examples_seen"] == train_n[i] * cfg["local_epochs"]
            assert t["steps"] == cfg["local_epochs"] * math.ceil(train_n[i] / cfg["batch_size"])
            assert BASE["close"](t["loss"], t["ce_loss"] + t["sar_loss"])
            assert BASE["close"](t["gamma_mig"], 1.0)
            assert BASE["close"](t["sar_weight"], 0.01 * rhos[i])
        count_diag = sum(p["warmup_diagnostic_emd_solves"] for p in people.values())
        count_transition = sum(p["warmup_transition_emd_solves"] for p in people.values())
        assert int(row["emd_solves"]) == count_diag + count_transition
        totals.append({
            "round": n, "actual_cluster_sizes": dict(active), "diagnostic_emd_solves": count_diag,
            "transition_emd_solves": count_transition, "total_emd_solves": count_diag + count_transition,
        })
    assert summary["total_emd_solves"] == sum(r["total_emd_solves"] for r in totals) == 360
    assert BASE["close"](summary["last_round"]["macro_accuracy"], rows[-1]["macro_accuracy"])
    return {"verified_rounds": 5, "verified_clients": 150, "static_trigger_events": 0,
            "static_migration_events": 0, "r1_applied": False, "r5_applied": True,
            "total_emd_solves": summary["total_emd_solves"], "per_round": totals}


def branch_energy(record):
    people = record["clients"]
    n = record["round"]
    by_rho = {rho: [] for rho in BASE["RATES"]}
    for p in people.values():
        d = p["warmup_diagnostic"]
        rho = p["rho"]
        assert d["applied"] is (n == 5)
        assert d["vector_dimensions"] == [224, 2570] and d["conv_prefix_width"] == 8 and d["head_reference_width"] == 256
        for key in ("raw_l2", "unit_l2", "residual_l2", "layer_energy_fraction"):
            assert len(d[key]) == 2 and all(math.isfinite(x) and x >= 0 for x in d[key]), (n, rho, key)
        for raw, unit in zip(d["raw_l2"], d["unit_l2"], strict=True):
            assert math.isclose(unit, raw / max(raw, 1e-12), abs_tol=1e-5)
        assert all(x <= 2.0 + 1e-5 for x in d["residual_l2"])
        assert all(math.isfinite(d[key]) and d[key] >= 0
                   for key in ("conv_group_residual_mean_l2", "head_global_residual_mean_l2"))
        by_rho[rho].append(d)
    all_d = [d for group in by_rho.values() for d in group]
    reported_energy_share = all_d[0]["layer_energy_fraction"]
    head_global = all_d[0]["head_global_residual_mean_l2"]
    assert all(d["layer_energy_fraction"] == reported_energy_share for d in all_d)
    assert all(d["head_global_residual_mean_l2"] == head_global for d in all_d)
    assert head_global <= 1e-6 * max(mean(d["unit_l2"][1] for d in all_d), 1e-12) + 1e-12

    def sums(recs):
        energy = [sum(d["residual_l2"][i] ** 2 for d in recs) for i in range(2)]
        return energy

    def shares(energy):
        total = sum(energy)
        return [value / total for value in energy] if total else [None, None]

    grouped = {}
    for rho, group in by_rho.items():
        group_mean = group[0]["conv_group_residual_mean_l2"]
        assert all(d["rho_group_size"] == len(group) and d["conv_group_centering_applied"] is (len(group) > 1) for d in group)
        assert all(d["conv_group_residual_mean_l2"] == group_mean for d in group)
        if len(group) > 1:
            assert group_mean <= 1e-6 * max(mean(d["unit_l2"][0] for d in group), 1e-12) + 1e-12
        group_energy = sums(group)
        grouped[str(rho)] = {"clients": len(group), "conv_group_residual_mean_l2": group_mean,
                            "residual_energy": group_energy, "residual_energy_fraction": shares(group_energy)}

    energies = sums(all_d)
    expected = [x / max(sum(energies), 1e-12) for x in energies]
    assert all(math.isclose(a, b, abs_tol=1e-6, rel_tol=1e-6)
               for a, b in zip(reported_energy_share, expected, strict=True)), (n, reported_energy_share, expected)
    per_client = [shares([x * x for x in d["residual_l2"]]) for d in all_d]
    ranges = []
    for i in range(2):
        finite_shares = [x[i] for x in per_client if x[i] is not None]
        ranges.append([min(finite_shares), max(finite_shares)] if finite_shares else None)
    return {
        "branch_order": ["first_convolution_prefix", "full_OT_classifier"], "vector_dimensions": [224, 2570],
        "residual_energy": energies, "recomputed_residual_energy_fraction": shares(energies),
        "logged_global_residual_energy_fraction": reported_energy_share, "per_client_fraction_ranges": ranges,
        "by_rho": grouped, "max_conv_group_residual_mean_l2": max(x["conv_group_residual_mean_l2"] for x in grouped.values()),
        "head_global_residual_mean_l2": head_global,
        "scope": "squared post-centering norm summed across client vectors; a dispersion measure, not a noise estimate",
    }


def partition_report(row, record, cfg, scenario):
    people = STEP8["candidate_people"](record)
    rho = COMMON["pruning_report"](people)
    answer = {"round": record["round"], "actual_cluster_sizes": BASE["read_json"](row["cluster_sizes"]),
              "pruning_contingency": rho, "applied": record["round"] == 5}
    if scenario == "feature-static":
        answer["rotation"] = BASE["feature_r1"]((cfg, [], [dict(record, clients=people)], {}))
    else:
        answer["label_association"] = (COMMON["label_association"](cfg, people) if len(rho["sizes"]) > 1
                                       else {"conditional_one_sided_p": None, "between_minus_within": None})
    return answer


def contrast(new, old):
    if "rotation" in new:
        after, before = new["rotation"], old["rotation"]
        return {"matched_clients_delta": after["hungarian_matched_clients"] - before["hungarian_matched_clients"],
                "rotation_ari_delta": after["adjusted_rand_index"] - before["adjusted_rand_index"]}
    after, before = new["label_association"], old["label_association"]
    return {f"{k}_delta": after[k] - before[k] if after[k] is not None and before[k] is not None else None
            for k in ("between_minus_within", "conditional_one_sided_p")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT)
    parser.add_argument("--baseline", type=Path, default=REFERENCE)
    args = parser.parse_args()
    output = {"scenarios": {}, "seed": 42, "verified_total_client_records": 300}
    for scenario in SCENARIOS:
        new = BASE["read"](args.results, scenario, "clusflot")
        old = BASE["read"](args.baseline, scenario, "clusflot")
        changes = compare_config(new[0], old[0], scenario)
        check = verify_warmup(new, scenario)
        replay = equal_client_training(new, old)
        partitions = []
        for r in DIAG_ROUNDS:
            new_report = partition_report(new[1][r - 1], new[2][r - 1], new[0], scenario)
            old_report = partition_report(old[1][r - 1], old[2][r - 1], old[0], scenario)
            partitions.append(dict(new_report, branch_energy=branch_energy(new[2][r - 1]),
                                   reference_step8=old_report, change_vs_step8=contrast(new_report, old_report)))
        r5 = partitions[-1]
        gates = {
            "r5_every_cluster_represents_all_four_rho":
                r5["pruning_contingency"]["every_r1_cluster_represents_all_four_rho"],
        }
        if scenario == "feature-static":
            delta = r5["change_vs_step8"]
            gates["r5_matching_above_step8"] = delta["matched_clients_delta"] > 0
            gates["r5_ari_above_step8"] = delta["rotation_ari_delta"] > 0
        else:
            p = r5["label_association"]["conditional_one_sided_p"]
            gates["r5_conditional_p_below_0_001"] = p is not None and p < 0.001
        gates["all_scenario_gates_pass"] = all(gates.values())
        output["scenarios"][scenario] = {
            "split_sha256": new[0]["split_sha256"], "method_settings_changes_from_step8": changes,
            "integrity": check, "client_training_replay_vs_step8": replay,
            "candidate_diagnostics": partitions, "gates": gates,
        }
    print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
