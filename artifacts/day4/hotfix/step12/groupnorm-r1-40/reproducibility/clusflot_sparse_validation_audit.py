"""Audit Step 6 Sparse OTA validation cells and their pinned raw controls."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import runpy
from collections import Counter
from pathlib import Path
from statistics import mean, pstdev

PRIOR_AUDIT = runpy.run_path(str(Path(__file__).with_name("clusflot_sparse_audit.py")))
read_json = PRIOR_AUDIT["read_json"]
all_finite = PRIOR_AUDIT["all_finite"]
close = PRIOR_AUDIT["close"]
cluster_mix = PRIOR_AUDIT["cluster_mix"]
PARITY = PRIOR_AUDIT["PARITY"]
RATES = PRIOR_AUDIT["RATES"]
SPARSE = PRIOR_AUDIT["SPARSE"]

ROOT = Path("artifacts/day4/hotfix/step6/sparse-validation")
PREVIOUS = Path("artifacts/day4/hotfix/step5/sparse-ota/alpha-07")
HETERO_LABEL = Path("artifacts/day4/hotfix/step4/label-no-bn-alpha07")
FEATURE_SPLIT = "3f6f27637a51b4fd22dceafdc8f1aa6165151342fe1dcf556b287ebd08abec04"
LABEL_SPLIT = "85202d61be0c98a2c335ee4344db2d7ca92c39cdeba5e7e6b46c6fcde49a8e69"
INITIAL_MODEL = "4954ad7f2edd861592ad8f3831f9a0aad22caf5e4076d5bc418770cd94260ed8"
DATASET_ARCHIVE = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"
TIMING = ("server_s", "dispatch_s", "receive_s", "client_s")


def read(root, scenario, method):
    path = root / scenario / method / "seed-42"
    cfg = read_json((path / "config.json").read_text())
    with (path / "rounds.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    clients = [read_json(line) for line in (path / "clients.jsonl").read_text().splitlines()]
    summary = read_json((path / "summary.json").read_text())
    assert all(map(all_finite, (cfg, clients, summary))), path
    return cfg, rows, clients, summary


def parity(left, right, keys, description):
    diff = {key: [left.get(key), right.get(key)] for key in keys if left.get(key) != right.get(key)}
    assert not diff, (description, diff)


def check_config(cfg, scenario, method, rounds):
    feature = scenario == "feature-static"
    expected = {
        "architecture": "CIFAR10CNN", "archive_sha256": DATASET_ARCHIVE,
        "batch_size": 128, "dataset": "cifar10", "device": "cuda", "initial_model_sha256": INITIAL_MODEL,
        "initial_model_params": 390986, "local_epochs": 3, "lr": 0.01, "method": method,
        "optimizer": "sgd", "optimizer_options": {"momentum": 0.9, "weight_decay": 0.0005},
        "paired_feature_prefix_rounds": 0, "protocol_seed": 42, "rounds": rounds, "scenario": scenario,
        "seed": 42, "split_sha256": FEATURE_SPLIT if feature else LABEL_SPLIT,
        "dataset_protocol": "class_stratified_iid" if feature else "shared_class_dirichlet",
    }
    parity(cfg, expected, expected, "protocol config")
    assert cfg.get("local_batchnorm", False) is False and cfg.get("batchnorm_policy") in (None, "none", "disabled")
    assert cfg["partition"]["assignment_sha256"] == cfg["split_sha256"] == cfg["manifest_sha256"]
    assert cfg["partition"]["beta"] == (None if feature else 0.3)
    assert Counter(cfg["pruning_rates"].values()) == {0.0: 8, 0.25: 8, 0.5: 7, 0.75: 7}
    domains = cfg["initial_label_offsets"]
    shifted = set(map(str, cfg["shifted_subjects"]))
    assert Counter(domains.values()) == ({0: 10, 1: 10, 2: 10} if feature else {0: 30})
    assert len(shifted) == (9 if feature else 0)
    assert shifted == {i for i, d in domains.items() if cfg["post_shift_label_offsets"][i] != d}


def examine(data, scenario, method, n_rounds):
    cfg, rows, logs, summary = data
    check_config(cfg, scenario, method, n_rounds)
    assert len(rows) == len(logs) == summary["rounds_completed"] == n_rounds
    hist = cfg["partition"]["class_counts_by_client"]
    train_n = {i: sum(v) for i, v in hist["train"].items()}
    test_n = {i: sum(v) for i, v in hist["test"].items()}
    rho = cfg["pruning_rates"]
    domains = cfg["initial_label_offsets"]
    intent_shift = set(map(str, cfg["shifted_subjects"]))
    assert rho.keys() == domains.keys() == train_n.keys() == test_n.keys()
    assert sum(train_n.values()) == 50000 and sum(test_n.values()) == 10000
    is_clus = method == "clusflot"
    settings = cfg["method_settings"]
    if is_clus:
        parity(settings, SPARSE, SPARSE, "sparse routing settings")
        assert settings["alpha"] == 0.7 and settings["alpha_reset"] == 0.9 and settings["sar_lambda"] == 0.01
        assert settings["warmup_embedding"] == "normalized_aligned_classifier" and settings["warmup_linkage"] == "ward"
    history = {i: [] for i in rho}
    most_recent_reset = dict.fromkeys(rho)
    n_threshold = n_active = n_refractory = 0
    counts = []
    for round_no, (row, record) in enumerate(zip(rows, logs, strict=True), 1):
        people = record["clients"]
        assert round_no == int(row["round"]) == record["round"] and len(people) == int(row["clients"]) == 30
        assert people.keys() == rho.keys()
        assert row["after_shift"].lower() == "false"
        assert all(math.isfinite(float(row[key])) and float(row[key]) >= 0 for key in TIMING)
        assert close(row["server_s"], float(row["dispatch_s"]) + float(row["receive_s"]))
        for key in ("download_bytes", "upload_bytes", "train_conv_linear_flops"):
            assert int(row[key]) >= 0 and int(row[key]) == sum(p[key] for p in people.values())
        flags = sum(bool(p["triggered"]) for p in people.values())
        migrations = sum(bool(p["migrated"]) for p in people.values())
        assert flags == int(row["triggered"]) and migrations == int(row["migrated"])
        counts.append((round_no, flags, migrations))
        if is_clus:
            scheduled = (round_no - 1) % settings["cache_period"] == 0
            assert int(row["emd_solves"]) == 4 * ((30 + 2 * flags) if scheduled else 3 * flags)
        else:
            assert int(row["emd_solves"]) == 0
        for phase, column in (("pre", "macro_accuracy_pre"), ("post", "macro_accuracy")):
            assert close(row[column], mean(p[phase]["accuracy"] for p in people.values()))
        controls = [p["post"]["accuracy"] for i, p in people.items() if i not in intent_shift]
        assert close(row["control_accuracy"], mean(controls))
        for phase, column in (("pre", "shift_group_accuracy_pre"), ("post", "shift_group_accuracy")):
            if intent_shift:
                assert close(row[column], mean(people[i][phase]["accuracy"] for i in intent_shift))
            else:
                assert row[column] == ""
        assert int(row["shift_group_triggered"]) == sum(bool(people[i]["triggered"]) for i in intent_shift)
        assert int(row["shift_group_migrated"]) == sum(bool(people[i]["migrated"]) for i in intent_shift)
        sizes = {k: v for k, v in read_json(row["cluster_sizes"]).items() if v}
        assert sizes == Counter(str(p["cluster"]) for p in people.values())
        for i, p in people.items():
            assert p["rho"] == rho[i] and p["label_offset"] == domains[i]
            assert not p["shifted"] and p["in_shift_group"] == (i in intent_shift)
            for phase in ("pre", "post"):
                v = p[phase]
                assert 0 <= v["correct"] <= v["samples"] == test_n[i]
                assert close(v["accuracy"], v["correct"] / v["samples"])
            t = p["training"]
            assert t["samples"] == train_n[i] and t["examples_seen"] == train_n[i] * cfg["local_epochs"]
            assert t["steps"] == cfg["local_epochs"] * math.ceil(train_n[i] / cfg["batch_size"])
            assert close(t["loss"], t["ce_loss"] + t["sar_loss"])
            age = p["migration_age"]
            gamma = min(1.0, age / 3.0)
            assert close(t["gamma_mig"], gamma)
            assert close(t["sar_weight"], (0.01 if is_clus else 0.0) * rho[i] * gamma)
            if not is_clus:
                assert p["dispatch_alpha"] == 1.0 and not p["triggered"] and not p["migrated"]
                continue
            last_reset = most_recent_reset[i]
            assert age == (3 if last_reset is None else round_no - last_reset), (round_no, i, age)
            assert close(p["dispatch_alpha"], settings["alpha_reset"] if age == 0 else settings["alpha"])
            window = settings["window"]
            has_threshold = len(history[i]) == window
            if has_threshold:
                center = mean(history[i])
                noise = max(pstdev(history[i]), 0.08 * center, 1e-6)
                assert close(p["threshold"], center + settings["kappa"] * noise), (round_no, i)
            else:
                assert p["threshold"] is None, (round_no, i)
            eligible = has_threshold and age >= 3
            n_threshold += has_threshold
            n_active += eligible
            n_refractory += has_threshold and age < 3
            assert bool(p["triggered"]) == bool(eligible and p["cost"] > p["threshold"]), (round_no, i)
            if p["triggered"] or p["migrated"]:
                history[i] = []
                most_recent_reset[i] = round_no + 1
            else:
                history[i] = (history[i] + [p["cost"]])[-window:]
    assert summary["total_emd_solves"] == sum(int(r["emd_solves"]) for r in rows)
    assert int(summary["last_round"]["round"]) == n_rounds
    assert close(summary["last_round"]["macro_accuracy"], rows[-1]["macro_accuracy"])
    n_flags = sum(flags for _, flags, _ in counts)
    return {
        "all_client_rounds": 30 * n_rounds, "trigger_events": n_flags,
        "threshold_available_opportunities": n_threshold if is_clus else None,
        "eligible_trigger_opportunities": n_active if is_clus else None,
        "threshold_available_but_in_cooldown": n_refractory if is_clus else None,
        "trigger_rate_all_client_rounds": n_flags / (30 * n_rounds),
        "trigger_rate_eligible_opportunities": n_flags / n_active if n_active else None,
        "rounds_with_flags": [[n, flags] for n, flags, _ in counts if flags],
        "migration_events": sum(moves for _, _, moves in counts),
        "rounds_with_migrations": [[n, moves] for n, _, moves in counts if moves],
        "emd_solves": summary["total_emd_solves"],
        "eligible_definition": "previous score history reaches the configured window and migration age is >=3" if is_clus else None,
    }


def group_stats(now, prior, ids):
    pre = mean(now[i]["pre"]["accuracy"] for i in ids)
    post = mean(now[i]["post"]["accuracy"] for i in ids)
    return {
        "clients": len(ids), "test_samples": sum(now[i]["post"]["samples"] for i in ids),
        "pre_macro": pre, "post_macro": post, "gain_pp": (post - pre) * 100,
        "preceding_post_to_pre_drop_pp": 100 * (mean(prior[i]["post"]["accuracy"] for i in ids) - pre),
        "train_CE": mean(now[i]["training"]["ce_loss"] for i in ids),
        "train_SAR": mean(now[i]["training"]["sar_loss"] for i in ids),
        "train_total_loss": mean(now[i]["training"]["loss"] for i in ids),
    }


def breakdown(run, round_no, by_domain=False):
    now = run[2][round_no - 1]["clients"]
    prior = run[2][round_no - 2]["clients"]
    metrics = {
        "overall": group_stats(now, prior, list(now)),
        "by_pruning_rate": {str(r): group_stats(now, prior, [i for i, p in now.items() if p["rho"] == r])
                            for r in RATES},
    }
    if by_domain:
        metrics["by_rotation_degrees"] = {str(d * 90): group_stats(now, prior, [i for i, p in now.items() if p["label_offset"] == d])
                                          for d in range(3)}
        metrics["by_rotation_and_pruning_rate"] = {
            f"{d * 90}:{r}": group_stats(now, prior, ids)
            for d in range(3) for r in RATES
            if (ids := [i for i, p in now.items() if p["label_offset"] == d and p["rho"] == r])
        }
    return metrics


def margins(first, second):
    def contrast(a, b):
        assert (a["clients"], a["test_samples"]) == (b["clients"], b["test_samples"])
        return {
            "pre_margin_pp": 100 * (a["pre_macro"] - b["pre_macro"]),
            "post_margin_pp": 100 * (a["post_macro"] - b["post_macro"]),
            "local_gain_margin_pp": a["gain_pp"] - b["gain_pp"],
            "train_CE_difference": a["train_CE"] - b["train_CE"],
            "train_SAR_difference": a["train_SAR"] - b["train_SAR"],
        }
    result = {"overall": contrast(first["overall"], second["overall"])}
    for group in first.keys() - {"overall"}:
        result[group] = {key: contrast(val, second[group][key]) for key, val in first[group].items()}
    return result


def feature_r1(run):
    people = run[2][0]["clients"]
    assignment = sorted({p["cluster"] for p in people.values()})
    levels = (0, 1, 2)
    table = [[sum(p["cluster"] == label and p["label_offset"] == domain for p in people.values())
              for domain in levels] for label in assignment]
    row_counts = list(map(sum, table))
    col_counts = list(map(sum, zip(*table)))
    n = sum(row_counts)
    choose_two = lambda x: math.comb(x, 2)
    row_pairs = sum(map(choose_two, row_counts))
    col_pairs = sum(map(choose_two, col_counts))
    common_pairs = sum(choose_two(v) for row in table for v in row)
    chance = row_pairs * col_pairs / choose_two(n)
    denominator = (row_pairs + col_pairs) / 2 - chance
    ari = (common_pairs - chance) / denominator if denominator else 1.0
    pair_count = min(len(assignment), len(levels))
    choices = ([(i, j) for i, j in zip(rs, cs)]
               for rs in itertools.permutations(range(len(assignment)), pair_count)
               for cs in itertools.permutations(range(len(levels)), pair_count))
    alignment = max(choices, key=lambda pairs: sum(table[i][j] for i, j in pairs))
    matched = sum(table[i][j] for i, j in alignment)
    mutual_info = sum(v / n * math.log(v * n / (row_counts[i] * col_counts[j]))
                      for i, row in enumerate(table) for j, v in enumerate(row) if v)
    mean_entropy = -sum(v / n * math.log(v / n) for v in row_counts + col_counts if v) / 2
    return {
        "cluster_ids": assignment, "rotation_degree_columns": [0, 90, 180], "cluster_by_rotation_counts": table,
        "cluster_sizes": row_counts, "hungarian_matched_clients": matched, "hungarian_total_clients": n,
        "hungarian_matching_accuracy": matched / n, "hungarian_cluster_to_rotation": {str(assignment[i]): 90 * j for i, j in alignment},
        "adjusted_rand_index": ari, "normalized_mutual_information": mutual_info / mean_entropy if mean_entropy else 1.0,
        "pruning_contingency": cluster_mix(people),
    }


def replicate_prefix(extended, short):
    cfg_changed = {k: [extended[0].get(k), short[0].get(k)] for k in extended[0].keys() | short[0].keys()
                   if extended[0].get(k) != short[0].get(k)}
    assert cfg_changed == {"rounds": [40, 15]}, cfg_changed
    row_issues = []
    client_issues = []
    for n, (a, b, ca, cb) in enumerate(zip(extended[1][:15], short[1], extended[2][:15], short[2], strict=True), 1):
        different = sorted(k for k in a.keys() | b.keys() if k not in TIMING and a.get(k) != b.get(k))
        if different:
            row_issues.append({"round": n, "different_columns": different})
        assert ca["round"] == cb["round"] == n and ca["clients"].keys() == cb["clients"].keys()
        unequal = {i: sorted(k for k in x.keys() | cb["clients"][i].keys() if x.get(k) != cb["clients"][i].get(k))
                   for i, x in ca["clients"].items() if x != cb["clients"][i]}
        if unequal:
            client_issues.append({"round": n, "different_client_fields": unequal})
    return {
        "scope": "first 15 rounds: all CSV fields except wall-time fields; exact complete per-client JSON records",
        "excluded_csv_fields": TIMING, "compared_round_rows": 15, "compared_client_rows": 450,
        "round_rows_identical": 15 - len(row_issues), "client_rows_identical": 450 - sum(len(x["different_client_fields"]) for x in client_issues),
        "matches_earlier_run_exactly": not row_issues and not client_issues,
        "non_timing_round_differences": row_issues, "client_record_differences": client_issues,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT)
    parser.add_argument("--sparse-reference", type=Path, default=PREVIOUS)
    parser.add_argument("--label-heterofl-reference", type=Path, default=HETERO_LABEL)
    args = parser.parse_args()
    label_c = read(args.results, "label-static", "clusflot")
    label_h = read(args.label_heterofl_reference, "label-static", "heterofl")
    prior = read(args.sparse_reference, "label-static", "clusflot")
    feature_c = read(args.results, "feature-static", "clusflot")
    feature_h = read(args.results, "feature-static", "heterofl")
    parity(label_c[0], label_h[0], PARITY, "R40 label matched config")
    parity(feature_c[0], feature_h[0], PARITY, "R15 feature matched config")
    config_cross = (
        "architecture", "archive_sha256", "batch_size", "client_batching", "client_precision", "cuda", "device", "device_name",
        "initial_model_sha256", "local_epochs", "lr", "method_settings", "optimizer", "optimizer_options",
        "protocol_seed", "pruning_rates", "seed", "server_torch_threads", "torch",
    )
    parity(label_c[0], feature_c[0], config_cross, "cross-scenario shared settings")
    lclu_events = examine(label_c, "label-static", "clusflot", 40)
    lhet_events = examine(label_h, "label-static", "heterofl", 40)
    fclu_events = examine(feature_c, "feature-static", "clusflot", 15)
    fhet_events = examine(feature_h, "feature-static", "heterofl", 15)
    examine(prior, "label-static", "clusflot", 15)
    lclu_end = breakdown(label_c, 40)
    lhet_end = breakdown(label_h, 40)
    fclu_end = breakdown(feature_c, 15, by_domain=True)
    fhet_end = breakdown(feature_h, 15, by_domain=True)
    output = {
        "new_round_records_verified": 70, "new_client_records_verified": 2100,
        "accuracy_aggregation": "equal-client macro within overall and each cohort",
        "loss_aggregation": "training sample-weighted within each client, then equal-client mean within each cohort",
        "label_static": {
            "split_sha256": label_c[0]["split_sha256"], "clusflot_method_settings": label_c[0]["method_settings"],
            "first_15_round_reproduction": replicate_prefix(label_c, prior), "heterofl_reference_source": "archived Step 4 no-BN SGD",
            "round_40": {"clusflot": lclu_end, "heterofl": lhet_end, "clusflot_minus_heterofl": margins(lclu_end, lhet_end)},
            "static_events": {"clusflot": lclu_events, "heterofl": lhet_events},
        },
        "feature_static": {
            "split_sha256": feature_c[0]["split_sha256"], "clusflot_method_settings": feature_c[0]["method_settings"],
            "ground_truth": "0°, 90°, 180° rotation domains assigned to 10 clients each, unchanged during this study",
            "round_1": {"clusflot": feature_r1(feature_c), "heterofl": feature_r1(feature_h)},
            "round_15": {"clusflot": fclu_end, "heterofl": fhet_end, "clusflot_minus_heterofl": margins(fclu_end, fhet_end)},
            "static_events": {"clusflot": fclu_events, "heterofl": fhet_events},
        },
    }
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
