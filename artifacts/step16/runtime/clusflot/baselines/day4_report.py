"""Audit and summarize the Day 4 HAR and CIFAR experiment matrix."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from io import StringIO
import json
import math
from pathlib import Path
from statistics import mean, stdev

from clusflot.baselines.report import METHODS, Run, _parse_round, _system_row, _write


MATRIX = {
    ("har", "static"): (42, 43, 44),
    ("har", "drift"): (42, 43, 44),
    ("har", "gradual"): (42,),
    ("cifar", "feature-static"): (42,),
    ("cifar", "feature-drift"): (42,),
    ("cifar", "label-static"): (42,),
}
GRADUAL_SCHEDULE = {16: 0.2, 18: 0.4, 20: 0.6, 22: 0.8, 24: 1.0}
RUN_FILES = ("config.json", "rounds.csv", "clients.jsonl", "summary.json")
CIFAR_FULL_SHAPES = {
    "features.0.weight": [32, 3, 3, 3],
    "features.3.weight": [64, 32, 3, 3],
    "features.6.weight": [128, 64, 3, 3],
    "features.9.weight": [256, 128, 3, 3],
    "classifier.weight": [10, 256],
}
ALIGNMENT_FIELDS = (
    "dataset", "scenario", "method", "seed", "round", "layer", "rho", "aligned_reference_shape",
    "observations", "ratio_min", "ratio_max",
)
COMMON_FIELDS = (
    "protocol_seed", "rounds", "local_epochs", "batch_size", "lr", "optimizer", "device",
    "device_name", "torch", "cuda", "archive_sha256", "split_sha256", "manifest_sha256",
    "pruning_rates", "initial_model_params", "initial_label_offsets", "post_shift_label_offsets",
    "shifted_subjects", "drift_after", "dataset", "dataset_protocol", "architecture",
    "partition", "offset_unit", "server_torch_threads", "client_precision", "client_batching",
    "drift_schedule", "shift_schedule", "gradual_schedule", "gradual_started_at",
    "gradual_transition_through", "gradual_partition", "feature_angles",
)
REQUIRED_CONFIG = ("seed", "protocol_seed", "rounds", "split_sha256", "initial_model_sha256", "pruning_rates")
ACCURACY_FIELDS = (
    "r40_macro_accuracy", "r40_shift_group_accuracy", "pre_shift_round", "first_shift_round",
    "full_shift_round", "pre_shift_macro_accuracy", "pre_shift_group_accuracy",
    "onset_macro_accuracy_pre_train", "onset_macro_accuracy",
    "onset_shift_group_accuracy_pre_train", "onset_shift_group_accuracy",
    "onset_macro_drop_pp", "onset_shift_group_drop_pp", "gradual_r16_r25_macro_mean",
    "gradual_r16_r25_shift_group_mean", "first_recovery_round", "post_shift_group_trigger_events",
    "post_shift_group_migration_events", "total_trigger_events", "total_migration_events",
)
SYSTEM_FIELDS = (
    "client_rounds", "download_mb_mean_per_client_round", "upload_mb_mean_per_client_round",
    "communication_mb_mean_per_client_round", "train_conv_linear_mflops_mean_per_client_round",
    "peak_single_client_model_params", "peak_model_params_mean_per_client_round",
    "server_seconds_mean_per_round", "server_seconds_mean_excluding_round1",
    "dispatch_seconds_mean_per_round", "receive_seconds_mean_per_round", "emd_solves_total",
    "emd_solves_mean_per_round",
)
SAMPLE_METRICS = tuple(key for key in (*ACCURACY_FIELDS, *SYSTEM_FIELDS) if key not in {
    "pre_shift_round", "first_shift_round", "full_shift_round", "first_recovery_round",
})
PEER_METRICS = (
    "clusflot_minus_method_r40_macro_pp", "clusflot_minus_method_r40_shift_group_pp",
    "clusflot_minus_method_gradual_macro_mean_pp", "clusflot_minus_method_gradual_shift_group_mean_pp",
    "method_to_clusflot_server_time_ratio", "method_to_clusflot_server_time_ratio_without_r1",
    "method_to_clusflot_emd_ratio", "clusflot_download_reduction_pct", "clusflot_upload_reduction_pct",
    "clusflot_training_mflops_reduction_pct",
)


@dataclass(frozen=True, order=True)
class Cell:
    dataset: str
    scenario: str
    method: str
    seed: int

    @property
    def path(self) -> Path:
        return Path(self.dataset, self.scenario, self.method, f"seed-{self.seed}")

    def fields(self) -> dict:
        return {"dataset": self.dataset, "scenario": self.scenario, "method": self.method, "seed": self.seed}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)


def _parse(row: dict[str, str]) -> dict:
    # Static CIFAR label-skew has no designated drift cohort.
    for field in ("shift_group_triggered", "shift_group_migrated"):
        if not row[field].strip():
            _require(not row["shift_group_accuracy"].strip(), f"Missing {field} for a designated cohort")
            row[field] = "0"
    return _parse_round(row, drift=False)


def _audit_round(row: dict, observation: dict, config: dict, cell: Cell) -> None:
    n = row["round"]
    _require(observation["round"] == n, f"Client log is missing or out of order at round {n}")
    clients = observation["clients"]
    _require(set(clients) == set(config["pruning_rates"]), f"Client identities differ at round {n}")
    _require(len(clients) == row["clients"], f"Client count differs at round {n}")
    all_rows = list(clients.values())
    declared = {str(client_id) for client_id in config.get("shifted_subjects", ())}
    selected = [event for client, event in clients.items() if event.get("in_shift_group", client in declared)]
    if "shifted_subjects" in config:
        reported = {client for client, event in clients.items() if event.get("in_shift_group", client in declared)}
        _require(reported == declared, f"Shift cohort differs at round {n}")
    gradual = cell.scenario == "gradual"
    fraction = max((share for start, share in GRADUAL_SCHEDULE.items() if n >= start), default=0.0)
    active = bool(fraction) if gradual else (
        cell.scenario in ("drift", "feature-drift") and n > config["drift_after"]
    )
    initial_offsets = config.get("initial_label_offsets", {})
    final_offsets = config.get("post_shift_label_offsets", {})
    for client, event in clients.items():
        shifted = active and client in declared
        _require(event["shifted"] == shifted, f"Unexpected drift activation at round {n}, client {client}")
        if gradual:
            _require(_close(event["shift_fraction"], fraction if shifted else 0.0),
                     f"Wrong gradual conversion stage at round {n}, client {client}")
        if client in initial_offsets:
            offset = initial_offsets[client]
            if shifted:
                offset = None if gradual and fraction < 1 else final_offsets[client]
            _require(event["label_offset"] == offset, f"Unexpected domain offset at round {n}, client {client}")
        for phase in ("pre", "post"):
            evaluation = event[phase]
            count, correct = evaluation["samples"], evaluation["correct"]
            _require(0 <= correct <= count and count > 0 and _close(evaluation["accuracy"], correct / count),
                     f"Invalid {phase} evaluation at round {n}, client {client}")
    for phase, name in (("pre", "macro_accuracy_pre"), ("post", "macro_accuracy")):
        _require(_close(row[name], mean(event[phase]["accuracy"] for event in all_rows)),
                 f"Accuracy mismatch for {name} at round {n}")
    for phase, name in (("pre", "shift_group_accuracy_pre"), ("post", "shift_group_accuracy")):
        if selected:
            _require(row[name] is not None and _close(row[name], mean(event[phase]["accuracy"] for event in selected)),
                     f"Cohort accuracy mismatch for {name} at round {n}")
        else:
            _require(row[name] is None, f"Cohort accuracy reported without a cohort at round {n}")
    for name in ("download_bytes", "upload_bytes", "train_conv_linear_flops"):
        _require(row[name] == sum(event[name] for event in all_rows), f"{name} mismatch at round {n}")
    for name in ("triggered", "migrated"):
        _require(row[name] == sum(bool(event.get(name)) for event in all_rows), f"{name} mismatch at round {n}")
        _require(row[f"shift_group_{name}"] == sum(bool(event.get(name)) for event in selected),
                 f"Cohort {name} mismatch at round {n}")
    peaks = [event["peak_model_params"] for event in all_rows]
    _require(row["peak_model_params"] == max(peaks) and _close(row["peak_model_params_mean"], mean(peaks)),
             f"Client peak parameters mismatch at round {n}")
    _require(_close(row["server_s"], row["dispatch_s"] + row["receive_s"]),
             f"Server timer components differ at round {n}")


def _cifar_alignment(cell: Cell, clients: dict, config: dict) -> list[dict]:
    """Check full-width lift shapes and report observed R1 norm ratios."""
    _require(len(clients) == 30, "Expected 30 clients in the CIFAR warm-up alignment audit")
    ratios: dict[tuple[str, float | None], list[float]] = {}
    for client, event in clients.items():
        rho = config["pruning_rates"][client]
        _require(event["rho"] == rho and rho in (0.0, 0.25, 0.5, 0.75),
                 f"Unexpected warm-up pruning rate for client {client}")
        compact_widths = [int(width * (1 - rho)) for width in (32, 64, 128, 256)]
        parameters = sum((9 * incoming + 1) * outgoing
                         for incoming, outgoing in zip((3, *compact_widths), compact_widths))
        parameters += 10 * (compact_widths[-1] + 1)
        _require(event["upload_bytes"] == 4 * parameters,
                 f"CIFAR warm-up compact tensor payload mismatch for client {client}")
        details = event["norm_check"]
        _require(set(details) == set(CIFAR_FULL_SHAPES), f"Missing audited CIFAR layers for client {client}")
        for layer, shape in CIFAR_FULL_SHAPES.items():
            entry = details[layer]
            _require(entry["shape"] == shape, f"Unexpected aligned/reference shape for client {client}, {layer}")
            ratio = entry["ratio"]
            norms = (entry["reference_norm"], entry["aligned_norm"], ratio)
            _require(all(math.isfinite(value) and value > 0 for value in norms),
                     f"Invalid warm-up norms for client {client}, {layer}")
            _require(_close(ratio, entry["aligned_norm"] / max(entry["reference_norm"], 1e-12)),
                     f"Warm-up norm ratio mismatch for client {client}, {layer}")
            for key in ((layer, rho), (layer, None), ("all", rho), ("all", None)):
                ratios.setdefault(key, []).append(ratio)
    return [{
        **cell.fields(), "round": 1, "layer": layer, "rho": rho,
        "aligned_reference_shape": "×".join(map(str, CIFAR_FULL_SHAPES[layer])) if layer != "all" else None,
        "observations": len(values), "ratio_min": min(values), "ratio_max": max(values),
    } for (layer, rho), values in ratios.items()]


def _load_cell(root: Path, cell: Cell) -> tuple[dict, list[dict], list[dict]]:
    folder = root / cell.path
    config, summary = _json(folder / "config.json"), _json(folder / "summary.json")
    _require(all(name in config for name in REQUIRED_CONFIG), "Configuration lacks a shared protocol identifier")
    _require((config["scenario"], config["method"], config["seed"]) == (cell.scenario, cell.method, cell.seed),
             "Configuration identity does not match the run directory")
    if cell.dataset == "cifar":
        _require(config.get("dataset") == "cifar10", "Expected CIFAR-10 dataset identifier")
    if cell.scenario == "gradual":
        _require({int(n): share for n, share in config["gradual_schedule"].items()} == GRADUAL_SCHEDULE,
                 "Unexpected gradual label conversion schedule")
        _require((config["gradual_started_at"], config["gradual_transition_through"]) == (16, 25),
                 "Unexpected gradual transition boundaries")
    _require(config["protocol_seed"] == 42, "Expected the fixed protocol seed 42")
    _require(config["rounds"] == summary["rounds_completed"] == 40, "Expected 40 completed rounds")
    with (folder / "rounds.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [_parse(row) for row in csv.DictReader(stream)]
    _require([row["round"] for row in rows] == list(range(1, 41)), "Missing, duplicate or unordered CSV rounds")
    alignment = []
    with (folder / "clients.jsonl").open(encoding="utf-8-sig") as stream:
        for row, line in zip(rows, stream, strict=True):
            observation = json.loads(line)
            _audit_round(row, observation, config, cell)
            if row["round"] == 1 and cell.dataset == "cifar" and cell.method == "clusflot":
                alignment = _cifar_alignment(cell, observation["clients"], config)
    _require(summary["total_emd_solves"] == sum(row["emd_solves"] for row in rows), "EMD count differs from run summary")
    for name in ("macro_accuracy", "macro_accuracy_pre", "server_s"):
        _require(_close(summary["last_round"][name], rows[-1][name]), f"Last round {name} differs from run summary")
    return config, rows, alignment


def _accuracy(cell: Cell, config: dict, rows: list[dict]) -> dict:
    result = dict.fromkeys(ACCURACY_FIELDS)
    result.update({
        "r40_macro_accuracy": rows[-1]["macro_accuracy"],
        "r40_shift_group_accuracy": rows[-1]["shift_group_accuracy"],
        "total_trigger_events": sum(row["triggered"] for row in rows),
        "total_migration_events": sum(row["migrated"] for row in rows),
    })
    if cell.scenario not in ("drift", "gradual", "feature-drift"):
        return result
    gradual = cell.scenario == "gradual"
    onset = min(GRADUAL_SCHEDULE) if gradual else config["drift_after"] + 1
    completion = max(GRADUAL_SCHEDULE) if gradual else onset
    _require(1 < onset <= completion <= len(rows), "Drift schedule outside logged rounds")
    before, initial = rows[onset - 2], rows[onset - 1]
    after = rows[onset - 1:]
    cohort = before["shift_group_accuracy"]
    _require(cohort is not None and all(row["shift_group_accuracy"] is not None for row in after),
             "Missing shift-cohort accuracy for a drift scenario")
    result.update({
        "pre_shift_round": before["round"],
        "first_shift_round": onset,
        "full_shift_round": completion,
        "pre_shift_macro_accuracy": before["macro_accuracy"],
        "pre_shift_group_accuracy": cohort,
        "onset_macro_accuracy_pre_train": initial["macro_accuracy_pre"],
        "onset_macro_accuracy": initial["macro_accuracy"],
        "onset_shift_group_accuracy_pre_train": initial["shift_group_accuracy_pre"],
        "onset_shift_group_accuracy": initial["shift_group_accuracy"],
        "onset_macro_drop_pp": 100 * (before["macro_accuracy"] - initial["macro_accuracy"]),
        "onset_shift_group_drop_pp": 100 * (cohort - initial["shift_group_accuracy"]),
        "first_recovery_round": next((row["round"] for row in rows[completion - 1:]
                                      if row["shift_group_accuracy"] >= cohort), None),
        "post_shift_group_trigger_events": sum(row["shift_group_triggered"] for row in after),
        "post_shift_group_migration_events": sum(row["shift_group_migrated"] for row in after),
    })
    if gradual:
        transition = rows[15:25]
        result["gradual_r16_r25_macro_mean"] = mean(row["macro_accuracy"] for row in transition)
        result["gradual_r16_r25_shift_group_mean"] = mean(row["shift_group_accuracy"] for row in transition)
    return result


def _ratio(a: float, b: float) -> float | None:
    return a / b if b else None


def _peer_metrics(peer: dict, clus: dict) -> dict:
    result = dict.fromkeys(PEER_METRICS)
    for label, field in (
        ("r40_macro", "r40_macro_accuracy"), ("r40_shift_group", "r40_shift_group_accuracy"),
        ("gradual_macro_mean", "gradual_r16_r25_macro_mean"),
        ("gradual_shift_group_mean", "gradual_r16_r25_shift_group_mean"),
    ):
        if clus[field] is not None and peer[field] is not None:
            result[f"clusflot_minus_method_{label}_pp"] = 100 * (clus[field] - peer[field])
    for label, field in (
        ("server_time_ratio", "server_seconds_mean_per_round"),
        ("server_time_ratio_without_r1", "server_seconds_mean_excluding_round1"),
        ("emd_ratio", "emd_solves_total"),
    ):
        result[f"method_to_clusflot_{label}"] = _ratio(peer[field], clus[field])
    for label, field in (
        ("download", "download_mb_mean_per_client_round"),
        ("upload", "upload_mb_mean_per_client_round"),
        ("training_mflops", "train_conv_linear_mflops_mean_per_client_round"),
    ):
        ratio = _ratio(clus[field], peer[field])
        result[f"clusflot_{label}_reduction_pct"] = None if ratio is None else 100 * (1 - ratio)
    return result


def _summaries(rows: list[dict], fields: tuple[str, ...]) -> dict:
    summary = {}
    for field in fields:
        values = [row[field] for row in rows if row[field] is not None]
        summary[f"{field}_mean"] = mean(values) if values else None
        summary[f"{field}_sample_std"] = stdev(values) if len(values) > 1 else None
    return summary


def _feature_prefix_errors(root: Path, protocols: dict[Cell, dict]) -> dict[Cell, set[str]]:
    failures = {}
    for method in METHODS:
        static = Cell("cifar", "feature-static", method, 42)
        drift = Cell("cifar", "feature-drift", method, 42)
        if static not in protocols or drift not in protocols:
            continue
        rounds = protocols[drift].get("paired_feature_prefix_rounds", 0)
        if not rounds:
            continue
        same = rounds == protocols[static].get("paired_feature_prefix_rounds")
        for filename, lines in (("rounds.csv", rounds + 1), ("clients.jsonl", rounds)):
            with (root / static.path / filename).open(encoding="utf-8-sig") as left, \
                 (root / drift.path / filename).open(encoding="utf-8-sig") as right:
                if any(left.readline() != right.readline() for _ in range(lines)):
                    same = False
        if not same:
            failures[static] = {"paired_feature_prefix"}
            failures[drift] = {"paired_feature_prefix"}
    return failures


def _collect(root: Path) -> tuple[dict[Cell, dict], list[dict], list[dict]]:
    values, integrity, protocols, alignments = {}, [], {}, {}
    for (dataset, scenario), seeds in MATRIX.items():
        for method in METHODS:
            for seed in seeds:
                cell = Cell(dataset, scenario, method, seed)
                folder = root / cell.path
                status = {**cell.fields(), "run_path": cell.path.as_posix()}
                absent = [file for file in RUN_FILES if not (folder / file).is_file()]
                if absent:
                    phase = "in_progress" if folder.is_dir() else "missing"
                    integrity.append({**status, "status": phase, "detail": ", ".join(absent)})
                    continue
                try:
                    config, rows, alignment = _load_cell(root, cell)
                    accuracy = _accuracy(cell, config, rows)
                    system = _system_row(Run(method, scenario, cell.path.as_posix(), config, rows))
                except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
                    integrity.append({**status, "status": "invalid", "detail": str(error)})
                    continue
                inherited = dataset == "har" and scenario in ("static", "drift") and seed == 42
                origin = ("day3-hotfix" if method == "clusflot" else "day3-original") if inherited else "day4"
                values[cell] = {**status, "source": origin, "rounds": len(rows), **accuracy,
                                **{name: system[name] for name in SYSTEM_FIELDS}}
                protocols[cell] = config
                if alignment:
                    alignments[cell] = alignment
                integrity.append({**status, "status": "complete", "detail": ""})

    # A mismatched comparison cohort is invalid in full; selecting a reference by execution order
    # would silently privilege whichever method happened to finish first.
    mismatches = _feature_prefix_errors(root, protocols)
    for dataset, scenario in MATRIX:
        cohort = [cell for cell in protocols if (cell.dataset, cell.scenario) == (dataset, scenario)]
        for field in COMMON_FIELDS:
            if any(protocols[cell].get(field) != protocols[cohort[0]].get(field) for cell in cohort):
                for cell in cohort:
                    mismatches.setdefault(cell, set()).add(field)
        for seed in MATRIX[dataset, scenario]:
            same_seed = [cell for cell in cohort if cell.seed == seed]
            if any(protocols[cell]["initial_model_sha256"] != protocols[same_seed[0]]["initial_model_sha256"]
                   for cell in same_seed):
                for cell in same_seed:
                    mismatches.setdefault(cell, set()).add("initial_model_sha256")

    for cell, fields in mismatches.items():
        values.pop(cell)
        alignments.pop(cell, None)
        status = next(row for row in integrity if row["run_path"] == cell.path.as_posix())
        status.update(status="invalid", detail=f"Unmatched protocol fields: {', '.join(sorted(fields))}")
    return values, integrity, [row for cell_rows in alignments.values() for row in cell_rows]


def _aggregate(values: dict[Cell, dict]) -> tuple[list[dict], list[dict], dict[Cell, dict]]:
    aggregate, peer_summary, seed_peers = [], [], {}
    for (dataset, scenario), seeds in MATRIX.items():
        for method in METHODS:
            keys = [Cell(dataset, scenario, method, seed) for seed in seeds]
            complete = [cell for cell in keys if cell in values]
            base = {"dataset": dataset, "scenario": scenario, "method": method}
            aggregate.append({
                **base,
                "n_seeds": len(complete),
                "expected_seeds": len(seeds),
                "seeds": "|".join(str(cell.seed) for cell in complete),
                **_summaries([values[cell] for cell in complete], SAMPLE_METRICS),
            })
            if method == "clusflot":
                continue
            matched = []
            for cell in complete:
                clus = Cell(dataset, scenario, "clusflot", cell.seed)
                if clus in values:
                    matched.append(cell)
                    seed_peers[cell] = _peer_metrics(values[cell], values[clus])
            wins = {}
            for subject in ("r40_macro", "r40_shift_group", "gradual_macro_mean", "gradual_shift_group_mean"):
                field = f"clusflot_minus_method_{subject}_pp"
                scoreable = [cell for cell in matched if seed_peers[cell][field] is not None]
                won = [cell for cell in scoreable if seed_peers[cell][field] > 0]
                wins[f"clusflot_{subject}_wins_n"] = len(won) if scoreable else None
                wins[f"clusflot_{subject}_winning_seeds"] = "|".join(str(cell.seed) for cell in won)
            peer_summary.append({
                **base,
                "n_paired_seeds": len(matched),
                "expected_seeds": len(seeds),
                "paired_seeds": "|".join(str(cell.seed) for cell in matched),
                **wins,
                **_summaries([seed_peers[cell] for cell in matched], PEER_METRICS),
            })
    return aggregate, peer_summary, seed_peers


def _criteria(pairs: list[dict]) -> list[dict]:
    criteria = []
    for row in pairs:
        dataset, scenario, method = row["dataset"], row["scenario"], row["method"]
        if dataset == "har" and scenario in ("static", "drift"):
            measure = "r40_macro" if scenario == "static" else "r40_shift_group"
            delta = row[f"clusflot_minus_method_{measure}_pp_mean"]
            complete = row["n_paired_seeds"] == 3 and delta is not None
            criteria.append({
                "dataset": dataset,
                "scenario": scenario,
                "criterion": f"clusflot_higher_seed_mean_{measure}",
                "peer": method,
                "n_paired_seeds": row["n_paired_seeds"],
                "observed_pp": delta,
                "operator": ">",
                "threshold_pp": 0.0,
                "status": "pending" if not complete else "pass" if delta > 0 else "fail",
            })
        if dataset == "cifar" and method == "subflot":
            ratio = row["method_to_clusflot_server_time_ratio_mean"]
            criteria.append({
                "dataset": dataset,
                "scenario": scenario,
                "criterion": "subflot_over_clusflot_mean_server_wall_time",
                "peer": method,
                "n_paired_seeds": row["n_paired_seeds"],
                "observed_ratio": ratio,
                "operator": ">=",
                "threshold_ratio": 2.5,
                "status": "pending" if ratio is None else "pass" if ratio >= 2.5 else "fail",
            })
    return criteria


def _csv(path: Path, rows: list[dict], headers: tuple[str, ...] = ()) -> None:
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else headers)
    writer.writeheader()
    writer.writerows(rows)
    _write(path, stream.getvalue())


def write_day4_reports(root: str | Path, output: str | Path | None = None) -> dict:
    """Write provisional or complete tables without modifying any per-run artifact."""
    root = Path(root)
    destination = Path(output) if output is not None else root / "report"
    values, integrity, alignments = _collect(root)
    aggregate, peer_summary, seed_peers = _aggregate(values)
    per_seed = [
        {**measurement, **seed_peers.get(cell, dict.fromkeys(PEER_METRICS))}
        for cell, measurement in values.items()
    ]
    counts = {phase: sum(row["status"] == phase for row in integrity)
              for phase in ("complete", "in_progress", "missing", "invalid")}
    report = {
        "status": "complete" if counts["complete"] == len(integrity) else "provisional",
        "expected_cells": len(integrity),
        "cell_counts": counts,
        "accuracy_unit": "fraction; differences and drops suffixed pp are percentage points",
        "seed_dispersion": "sample standard deviation across the listed completed seeds",
        "paired_scope": "one difference or ratio per identical seed, then a mean across pairs",
        "timing_scope": "per-round server wall time in seconds, including round 1 unless explicitly excluded",
        "gradual_schedule": GRADUAL_SCHEDULE,
        "gradual_transition_mean_rounds": [16, 25],
        "gradual_accuracy_scope": "one seed; recovery is scored from the first fully converted round",
        "criteria": _criteria(peer_summary),
        "cifar_warmup_alignment": alignments,
        "integrity": integrity,
        "per_seed": per_seed,
        "aggregate": aggregate,
        "paired_vs_clusflot": peer_summary,
    }
    destination.mkdir(parents=True, exist_ok=True)
    _csv(destination / "per_seed.csv", per_seed, (
        "dataset", "scenario", "method", "seed", "run_path", "source", "rounds",
        *ACCURACY_FIELDS, *SYSTEM_FIELDS, *PEER_METRICS,
    ))
    _csv(destination / "aggregate.csv", aggregate)
    _csv(destination / "paired_vs_clusflot.csv", peer_summary)
    _csv(destination / "integrity.csv", integrity)
    _csv(destination / "cifar_alignment.csv", alignments, ALIGNMENT_FIELDS)
    _write(destination / "report.json", json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/day4"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--strict", action="store_true", help="Return a nonzero exit code for an incomplete matrix")
    args = parser.parse_args()
    report = write_day4_reports(args.root, args.output)
    counts = report["cell_counts"]
    print(f"{report['status']}: {counts['complete']}/{report['expected_cells']} cells, "
          f"{counts['in_progress']} in progress, {counts['missing']} missing, {counts['invalid']} invalid")
    if args.strict and report["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
