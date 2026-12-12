"""Validate the two sparse OTA runs and report their matched R15 comparisons."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean


NEW = Path("artifacts/day4/hotfix/step5/sparse-ota")
BASE = Path("artifacts/day4/hotfix/step4/label-no-bn-alpha07")
SCENARIO = "label-static"
RATES = (0.0, 0.25, 0.5, 0.75)
RUNS = {"alpha-07": 0.7, "alpha-10": 1.0}
SPARSE = {
    "downlink_projection": "hard_injective",
    "uplink_projection": "sparse_scatter",
    "aggregation": "sample_weighted_matched_coordinates",
    "channel_assignment": "linear_sum_assignment_on_ot_mass",
}
PARITY = (
    "archive_sha256", "architecture", "batch_size", "client_batching", "client_precision",
    "cuda", "dataset", "dataset_protocol", "device", "device_name", "drift_after",
    "initial_label_offsets", "initial_model_params", "initial_model_sha256", "local_epochs",
    "lr", "manifest_sha256", "offset_unit", "optimizer", "optimizer_options",
    "paired_feature_prefix_rounds", "partition", "post_shift_label_offsets", "protocol_seed",
    "pruning_rates", "scenario", "seed", "server_torch_threads", "shifted_subjects", "split_sha256", "torch",
)


def read_json(line):
    def invalid_json(value):
        raise ValueError(f"Non-finite floating-point value in JSON: {value}")

    return json.loads(line, parse_constant=invalid_json)


def all_finite(value):
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(map(all_finite, value.values()))
    if isinstance(value, list):
        return all(map(all_finite, value))
    return True


def read_cell(root, method):
    path = root / SCENARIO / method / "seed-42"
    config = read_json((path / "config.json").read_text())
    with (path / "rounds.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    lines = [read_json(line) for line in (path / "clients.jsonl").read_text().splitlines()]
    summary = read_json((path / "summary.json").read_text())
    assert all(map(all_finite, (config, lines, summary))), path
    return config, rows, lines, summary


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-12)


def verify_config(config, baseline, alpha):
    changed = {key: (baseline.get(key), config.get(key)) for key in PARITY
               if baseline.get(key) != config.get(key)}
    assert not changed, changed
    assert config["method"] == "clusflot" and config["rounds"] == 15 and config["scenario"] == SCENARIO
    assert config["architecture"] == "CIFAR10CNN"
    assert config.get("batchnorm_policy") in (None, "none", "disabled")
    assert config.get("local_batchnorm", False) is False
    assert config["seed"] == config["protocol_seed"] == 42 and not config["shifted_subjects"]
    assert config["optimizer"] == "sgd" and config["lr"] == 0.01
    assert config["optimizer_options"] == {"momentum": 0.9, "weight_decay": 0.0005}
    assert config["local_epochs"] == 3 and config["batch_size"] == 128
    assert config["partition"]["beta"] == 0.3 and config["dataset_protocol"] == "shared_class_dirichlet"
    assert config["split_sha256"] == "85202d61be0c98a2c335ee4344db2d7ca92c39cdeba5e7e6b46c6fcde49a8e69"
    assert config["initial_model_sha256"] == "4954ad7f2edd861592ad8f3831f9a0aad22caf5e4076d5bc418770cd94260ed8"
    settings = dict(baseline["method_settings"], alpha=alpha, **SPARSE)
    assert config["method_settings"] == settings, (config["method_settings"], settings)
    assert set(config["initial_label_offsets"].values()) == {0}
    assert set(config["post_shift_label_offsets"].values()) == {0}
    assert Counter(config["pruning_rates"].values()) == {0.0: 8, 0.25: 8, 0.5: 7, 0.75: 7}


def verify_cell(run, baseline, alpha):
    config, rows, lines, summary = run
    verify_config(config, baseline, alpha)
    assert len(rows) == len(lines) == summary["rounds_completed"] == 15
    hist = config["partition"]["class_counts_by_client"]
    train_n = {i: sum(values) for i, values in hist["train"].items()}
    test_n = {i: sum(values) for i, values in hist["test"].items()}
    rates = config["pruning_rates"]
    assert train_n.keys() == test_n.keys() == rates.keys()
    assert sum(train_n.values()) == 50000 and sum(test_n.values()) == 10000
    alpha_count = Counter()
    numeric = (
        "macro_accuracy", "macro_accuracy_pre", "server_s", "dispatch_s", "receive_s", "client_s",
        "download_bytes", "upload_bytes", "train_conv_linear_flops", "emd_solves",
    )
    for n, (row, record) in enumerate(zip(rows, lines, strict=True), 1):
        clients = record["clients"]
        assert n == int(row["round"]) == record["round"] and len(clients) == int(row["clients"]) == 30
        assert clients.keys() == rates.keys()
        assert all(math.isfinite(float(row[key])) for key in numeric), n
        assert not row["shift_group_accuracy_pre"] and not row["shift_group_accuracy"]
        for phase, col in (("pre", "macro_accuracy_pre"), ("post", "macro_accuracy")):
            assert close(row[col], mean(c[phase]["accuracy"] for c in clients.values())), (n, col)
        assert close(row["server_s"], float(row["dispatch_s"]) + float(row["receive_s"]))
        for col in ("download_bytes", "upload_bytes", "train_conv_linear_flops"):
            assert int(row[col]) == sum(c[col] for c in clients.values()), (n, col)
        sizes = {k: v for k, v in read_json(row["cluster_sizes"]).items() if v}
        assert sizes == Counter(str(c["cluster"]) for c in clients.values())
        flags = sum(bool(c["triggered"]) for c in clients.values())
        moves = sum(bool(c["migrated"]) for c in clients.values())
        assert int(row["triggered"]) == flags and int(row["migrated"]) == moves
        period = config["method_settings"]["cache_period"]
        fresh = (30 + 2 * flags) if (n - 1) % period == 0 else 3 * flags
        assert int(row["emd_solves"]) == 4 * fresh, (n, row["emd_solves"], flags)
        for i, c in clients.items():
            assert c["rho"] == rates[i] and c["label_offset"] == 0
            assert not c["in_shift_group"] and not c["shifted"]
            for phase in ("pre", "post"):
                detail = c[phase]
                assert 0 <= detail["correct"] <= detail["samples"] == test_n[i]
                assert close(detail["accuracy"], detail["correct"] / detail["samples"])
            training = c["training"]
            assert training["samples"] == train_n[i] > 0
            assert training["examples_seen"] == config["local_epochs"] * train_n[i]
            assert training["steps"] == config["local_epochs"] * math.ceil(train_n[i] / config["batch_size"])
            assert close(training["loss"], training["ce_loss"] + training["sar_loss"])
            gamma = min(1.0, c["migration_age"] / 3.0)
            assert close(training["gamma_mig"], gamma)
            assert close(training["sar_weight"], 0.01 * gamma * c["rho"])
            expected_alpha = config["method_settings"]["alpha_reset"] if c["migration_age"] == 0 else alpha
            assert close(c["dispatch_alpha"], expected_alpha), (n, i, c["dispatch_alpha"])
            alpha_count[str(c["dispatch_alpha"])] += 1
    assert summary["total_emd_solves"] == sum(int(row["emd_solves"]) for row in rows)
    assert int(summary["last_round"]["round"]) == 15 and close(summary["last_round"]["macro_accuracy"], rows[-1]["macro_accuracy"])
    return dict(alpha_count)


def group_table(logs):
    pre_round = logs[13]["clients"]
    final = logs[14]["clients"]
    groups = {}
    for rho in ("all", *RATES):
        people = [i for i, c in final.items() if rho == "all" or c["rho"] == rho]
        pre = mean(final[i]["pre"]["accuracy"] for i in people)
        post = mean(final[i]["post"]["accuracy"] for i in people)
        ce = mean(final[i]["training"]["ce_loss"] for i in people)
        sar = mean(final[i]["training"]["sar_loss"] for i in people)
        groups[str(rho)] = {
            "clients": len(people), "r15_pre": pre, "r15_post": post, "r15_gain_pp": 100 * (post - pre),
            "train_ce_loss": ce, "train_sar_loss": sar,
            "train_total_loss": mean(final[i]["training"]["loss"] for i in people),
            "r14_post_to_r15_pre_drop_pp": 100 * (mean(pre_round[i]["post"]["accuracy"] for i in people) - pre),
        }
    return groups


def cluster_mix(clients):
    cluster_ids = sorted({c["cluster"] for c in clients.values()})
    counts = [[sum(c["cluster"] == label and c["rho"] == rho for c in clients.values())
               for rho in RATES] for label in cluster_ids]
    return {
        "cluster_ids": cluster_ids, "rho_columns": RATES, "sizes": [sum(row) for row in counts],
        "rho_counts": counts,
        "every_cluster_has_multiple_pruning_rates": len(cluster_ids) >= 2 and all(sum(n > 0 for n in row) >= 2 for row in counts),
    }


def metrics(run):
    _, rows, logs, _ = run
    prefix = rows[:15]
    return {
        "metrics": group_table(logs),
        "round_1_cluster_mix": cluster_mix(logs[0]["clients"]),
        "round_15_cluster_mix": cluster_mix(logs[14]["clients"]),
        "flags_r1_15": sum(int(r["triggered"]) for r in prefix),
        "migrations_r1_15": sum(int(r["migrated"]) for r in prefix),
        "emd_solves_r1_15": sum(int(r["emd_solves"]) for r in prefix),
        "rounds_with_flags": [int(r["round"]) for r in prefix if int(r["triggered"])],
        "mean_server_s_r1_15": mean(float(r["server_s"]) for r in prefix),
        "mean_receive_s_r1_15": mean(float(r["receive_s"]) for r in prefix),
    }


def paired_change(new, reference):
    columns = ("r15_pre", "r15_post", "r15_gain_pp", "train_ce_loss", "train_sar_loss")
    return {rho: {column: (new[rho][column] - ref[column]) * (100 if column in ("r15_pre", "r15_post") else 1)
                  for column in columns} for rho, ref in reference.items()}


def same_round_one(left, right):
    clients_a, clients_b = left[2][0]["clients"], right[2][0]["clients"]
    return sum(all(a[key] == clients_b[i][key] for key in ("pre", "post", "training"))
               for i, a in clients_a.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=NEW)
    parser.add_argument("--baseline", type=Path, default=BASE)
    options = parser.parse_args()

    dense = read_cell(options.baseline, "clusflot")
    hetero = read_cell(options.baseline, "heterofl")
    fixed_mismatch = [key for key in PARITY if dense[0].get(key) != hetero[0].get(key)]
    assert not fixed_mismatch, ("archived reference parity mismatch", fixed_mismatch)
    assert len(dense[2]) == len(hetero[2]) == 40 and dense[0]["method_settings"]["alpha"] == 0.7
    result = {
        "scenario": SCENARIO, "round": 15, "verified_round_rows": 30, "verified_client_rows": 900,
        "archive_sha256": dense[0]["archive_sha256"], "split_sha256": dense[0]["split_sha256"],
        "initial_model_sha256": dense[0]["initial_model_sha256"],
        "historical_controls": {"step4_clusflot_alpha07_r15": metrics(dense), "step4_heterofl_r15": metrics(hetero)},
        "sparse_runs": {},
        "difference_units": "accuracy and gain differences in percentage points; loss differences in loss units",
    }
    raw_runs = {}
    for name, alpha in RUNS.items():
        run = read_cell(options.results / name, "clusflot")
        raw_runs[name] = run
        checked_alphas = verify_cell(run, dense[0], alpha)
        report = metrics(run)
        report["method_settings"] = run[0]["method_settings"]
        report["observed_dispatch_alpha_counts"] = checked_alphas
        report["r1_client_records_matching_dense_step4"] = same_round_one(run, dense)
        report["change_vs_dense_step4_r15"] = paired_change(report["metrics"], result["historical_controls"]["step4_clusflot_alpha07_r15"]["metrics"])
        report["change_vs_heterofl_step4_r15"] = paired_change(report["metrics"], result["historical_controls"]["step4_heterofl_r15"]["metrics"])
        result["sparse_runs"][name] = report
    result["sparse_alpha10_minus_alpha07"] = paired_change(
        result["sparse_runs"]["alpha-10"]["metrics"], result["sparse_runs"]["alpha-07"]["metrics"],
    )
    result["r1_matching_client_records_between_sparse_arms"] = same_round_one(raw_runs["alpha-10"], raw_runs["alpha-07"])
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
