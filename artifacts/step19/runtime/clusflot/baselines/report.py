"""Summarize the matched, single-seed HAR accuracy and system runs."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from io import StringIO
import json
import math
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile


SCENARIOS = ("static", "drift")
METHODS = ("heterofl", "fedrolex", "mscfl", "subflot", "clusflot")
SHARED_CONFIG = (
    "seed", "protocol_seed", "rounds", "local_epochs", "batch_size", "lr", "optimizer",
    "device", "device_name", "torch", "cuda", "archive_sha256", "split_sha256", "manifest_sha256",
    "initial_model_sha256", "pruning_rates",
    "initial_label_offsets", "post_shift_label_offsets", "shifted_subjects", "drift_after",
)
ACCURACIES = (
    "macro_accuracy_pre", "macro_accuracy", "shift_group_accuracy_pre", "shift_group_accuracy",
)
INTEGER_COLUMNS = (
    "round", "triggered", "migrated", "shift_group_triggered", "shift_group_migrated",
    "download_bytes", "upload_bytes", "train_conv_linear_flops", "peak_model_params",
    "emd_solves", "clients",
)
TIMERS = ("server_s", "dispatch_s", "receive_s")


@dataclass(frozen=True)
class Run:
    method: str
    scenario: str
    relative_path: str
    config: dict
    rounds: list[dict]

    def identifying_fields(self) -> dict:
        return {
            "scenario": self.scenario,
            "method": self.method,
            "seed": self.config["seed"],
            "rounds": self.config["rounds"],
            "run_path": self.relative_path,
        }


def _parse_round(row: dict[str, str], *, drift: bool) -> dict:
    parsed = {key: int(row[key]) for key in INTEGER_COLUMNS}
    if any(value < 0 for value in parsed.values()) or not parsed["clients"]:
        raise ValueError("Negative value or zero participating clients")
    parsed.update({key: float(row[key]) for key in TIMERS})
    if any(not math.isfinite(parsed[key]) or parsed[key] < 0 for key in TIMERS):
        raise ValueError("Invalid server timer")
    parsed["peak_model_params_mean"] = float(row["peak_model_params_mean"])
    if not 0 <= parsed["peak_model_params_mean"] <= parsed["peak_model_params"]:
        raise ValueError("Mean client peak parameter count falls outside [0, maximum]")
    for key in ACCURACIES:
        value = row[key].strip()
        if key.startswith("shift_group") and not drift and not value:
            parsed[key] = None
            continue
        score = float(value)
        if not 0 <= score <= 1:
            raise ValueError(f"Expected a fractional accuracy in [0, 1] for {key}")
        parsed[key] = score
    return parsed


def _read_run(root: Path, scenario: str, method: str, seed: int) -> Run:
    folder = root / scenario / method / f"seed-{seed}"
    relative = folder.relative_to(root).as_posix()
    try:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8-sig"))
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8-sig"))
        with (folder / "rounds.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = [_parse_round(row, drift=scenario == "drift") for row in csv.DictReader(stream)]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"Cannot summarize {relative}: {error}") from error

    if (config.get("scenario"), config.get("method"), config.get("seed")) != (scenario, method, seed):
        raise ValueError(f"Run identity in config.json does not match {relative}")
    if missing := [key for key in SHARED_CONFIG if key not in config]:
        raise ValueError(f"Missing shared protocol fields in {relative}: {', '.join(missing)}")
    if [row["round"] for row in rows] != list(range(1, config["rounds"] + 1)) or not rows:
        raise ValueError(f"Expected complete, ordered rounds in {relative}")
    if summary.get("rounds_completed", len(rows)) != len(rows):
        raise ValueError(f"Summary and CSV round counts differ in {relative}")
    if any(row["clients"] != len(config["pruning_rates"]) for row in rows):
        raise ValueError(f"Incomplete client participation in {relative}")
    return Run(method, scenario, relative, config, rows)


def _accuracy_row(run: Run) -> dict:
    rows = run.rounds
    first, final = rows[0], rows[-1]
    drift_after = run.config["drift_after"]
    drift = run.scenario == "drift"
    if drift and not 1 <= drift_after < len(rows):
        raise ValueError(f"Expected pre- and post-shift rounds in {run.relative_path}")
    before = rows[drift_after - 1] if drift else None
    onset = rows[drift_after] if drift else None
    accuracy = {
        **run.identifying_fields(),
        "first_round_macro_accuracy": first["macro_accuracy"],
        "final_round_macro_accuracy": final["macro_accuracy"],
        "pre_shift_round": before["round"] if before else None,
        "pre_shift_macro_accuracy": before["macro_accuracy"] if before else None,
        "pre_shift_group_accuracy": before["shift_group_accuracy"] if before else None,
        "first_shifted_round": onset["round"] if onset else None,
        "first_shifted_round_macro_accuracy_pre_train": onset["macro_accuracy_pre"] if onset else None,
        "first_shifted_round_macro_accuracy": onset["macro_accuracy"] if onset else None,
        "first_shifted_round_group_accuracy_pre_train": onset["shift_group_accuracy_pre"] if onset else None,
        "first_shifted_round_group_accuracy": onset["shift_group_accuracy"] if onset else None,
        "first_shifted_round_macro_drop_pp": None,
        "first_shifted_round_group_drop_pp": None,
        "first_shifted_round_macro_drop_pre_train_pp": None,
        "first_shifted_round_group_drop_pre_train_pp": None,
        "final_round_shift_group_accuracy": final["shift_group_accuracy"] if drift else None,
        "final_shift_group_vs_pre_shift_pp": None,
        "recovery_round_to_pre_shift_group_accuracy": None,
        "first_shifted_round_group_triggers": onset["shift_group_triggered"] if onset else None,
        "post_shift_group_trigger_events": None,
        "post_shift_group_migration_events": None,
        "trigger_events_all_rounds": sum(row["triggered"] for row in rows),
        "migration_events_all_rounds": sum(row["migrated"] for row in rows),
    }
    if before is not None:
        pre_shift = before["shift_group_accuracy"]
        shifted_rows = rows[drift_after:]
        accuracy.update({
            "first_shifted_round_macro_drop_pp": 100 * (before["macro_accuracy"] - onset["macro_accuracy"]),
            "first_shifted_round_group_drop_pp": 100 * (pre_shift - onset["shift_group_accuracy"]),
            "first_shifted_round_macro_drop_pre_train_pp": 100 * (
                before["macro_accuracy"] - onset["macro_accuracy_pre"]
            ),
            "first_shifted_round_group_drop_pre_train_pp": 100 * (
                pre_shift - onset["shift_group_accuracy_pre"]
            ),
            "final_shift_group_vs_pre_shift_pp": 100 * (final["shift_group_accuracy"] - pre_shift),
            "recovery_round_to_pre_shift_group_accuracy": next(
                (row["round"] for row in shifted_rows if row["shift_group_accuracy"] >= pre_shift),
                None,
            ),
            "post_shift_group_trigger_events": sum(row["shift_group_triggered"] for row in shifted_rows),
            "post_shift_group_migration_events": sum(row["shift_group_migrated"] for row in shifted_rows),
        })
    return accuracy


def _system_row(run: Run) -> dict:
    rows = run.rounds
    exposures = sum(row["clients"] for row in rows)
    download = sum(row["download_bytes"] for row in rows)
    upload = sum(row["upload_bytes"] for row in rows)
    training = sum(row["train_conv_linear_flops"] for row in rows)
    emd = sum(row["emd_solves"] for row in rows)
    return {
        **run.identifying_fields(),
        "client_rounds": exposures,
        "download_bytes_total": download,
        "upload_bytes_total": upload,
        "communication_bytes_total": download + upload,
        "download_bytes_mean_per_client_round": download / exposures,
        "upload_bytes_mean_per_client_round": upload / exposures,
        "communication_bytes_mean_per_client_round": (download + upload) / exposures,
        "download_mb_mean_per_client_round": download / exposures / 1e6,
        "upload_mb_mean_per_client_round": upload / exposures / 1e6,
        "communication_mb_mean_per_client_round": (download + upload) / exposures / 1e6,
        "train_conv_linear_flops_total": training,
        "train_conv_linear_flops_mean_per_client_round": training / exposures,
        "train_conv_linear_mflops_mean_per_client_round": training / exposures / 1e6,
        "peak_single_client_model_params": max(row["peak_model_params"] for row in rows),
        "peak_model_params_mean_per_client_round": sum(
            row["peak_model_params_mean"] * row["clients"] for row in rows
        ) / exposures,
        "server_seconds_total": sum(row["server_s"] for row in rows),
        "server_seconds_mean_per_round": mean(row["server_s"] for row in rows),
        "server_seconds_mean_excluding_round1": (
            mean(row["server_s"] for row in rows[1:]) if len(rows) > 1 else None
        ),
        "dispatch_seconds_mean_per_round": mean(row["dispatch_s"] for row in rows),
        "receive_seconds_mean_per_round": mean(row["receive_s"] for row in rows),
        "emd_solves_total": emd,
        "emd_solves_mean_per_round": emd / len(rows),
    }


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    return numerator / denominator if numerator is not None and denominator else None


def _write(path: Path, contents: str) -> None:
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                                delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(contents)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_report(path: Path, records: list[dict], context: dict) -> None:
    table = StringIO(newline="")
    writer = csv.DictWriter(table, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
    _write(path.with_suffix(".csv"), table.getvalue())
    report = {**context, "records": records}
    _write(path.with_suffix(".json"), json.dumps(report, indent=2, allow_nan=False) + "\n")


def write_reports(
    output_root: str | Path,
    *,
    seed: int = 42,
    scenarios: tuple[str, ...] = SCENARIOS,
    methods: tuple[str, ...] = METHODS,
) -> tuple[list[dict], list[dict]]:
    """Read the existing run matrix and write matched comparison and system tables."""
    if not scenarios or not methods:
        raise ValueError("Expected at least one scenario and one method")
    root = Path(output_root)
    runs = [_read_run(root, scenario, method, seed) for scenario in scenarios for method in methods]
    protocol = {key: runs[0].config[key] for key in SHARED_CONFIG}
    for run in runs[1:]:
        if differences := [key for key in SHARED_CONFIG if run.config[key] != protocol[key]]:
            raise ValueError(f"Unmatched protocol in {run.relative_path}: {', '.join(differences)}")

    comparison = [_accuracy_row(run) for run in runs]
    system = [_system_row(run) for run in runs]
    accuracy_index = {(row["scenario"], row["method"]): row for row in comparison}
    system_index = {(row["scenario"], row["method"]): row for row in system}
    for row in comparison:
        clus = accuracy_index.get((row["scenario"], "clusflot"))
        row["clusflot_minus_method_final_macro_pp"] = (
            100 * (clus["final_round_macro_accuracy"] - row["final_round_macro_accuracy"])
            if clus else None
        )
        row["clusflot_minus_method_final_shift_group_pp"] = (
            100 * (clus["final_round_shift_group_accuracy"] - row["final_round_shift_group_accuracy"])
            if clus and row["scenario"] == "drift" else None
        )

    for row in system:
        clus = system_index.get((row["scenario"], "clusflot"))
        for label, metric in (
            ("communication", "communication_bytes_mean_per_client_round"),
            ("download", "download_bytes_mean_per_client_round"),
            ("upload", "upload_bytes_mean_per_client_round"),
            ("training_flops", "train_conv_linear_flops_mean_per_client_round"),
            ("peak_model_params", "peak_single_client_model_params"),
            ("mean_peak_model_params", "peak_model_params_mean_per_client_round"),
        ):
            ratio = _ratio(clus[metric], row[metric]) if clus else None
            row[f"clusflot_{label}_reduction_vs_method_pct"] = (
                100 * (1 - ratio) if ratio is not None else None
            )
        row["clusflot_server_speedup_vs_method"] = (
            _ratio(row["server_seconds_mean_per_round"], clus["server_seconds_mean_per_round"])
            if clus else None
        )
        row["clusflot_server_speedup_vs_method_excluding_round1"] = (
            _ratio(row["server_seconds_mean_excluding_round1"], clus["server_seconds_mean_excluding_round1"])
            if clus else None
        )
        row["emd_solves_factor_vs_clusflot"] = (
            _ratio(row["emd_solves_total"], clus["emd_solves_total"]) if clus else None
        )

    shared = {"seed": seed, "seed_count": 1, "protocol": protocol}
    _write_report(root / f"comparison_seed{seed}", comparison, {
        **shared,
        "accuracy_unit": "fraction",
        "accuracy_definition": "Macro-average of participating client test accuracies; post-local-training unless named pre_train.",
        "onset_drop_definition": "Previous round post-training accuracy minus first shifted round accuracy, in percentage points.",
        "event_definition": "Counts of run-logged trigger and migration events; a client can contribute in multiple rounds.",
    })
    _write_report(root / f"system_seed{seed}", system, {
        **shared,
        "scope": "One matched run per method and scenario; client means use total participating client-rounds.",
        "communication_definition": "Logical tensor and applicable mask payload; 1 MB = 1,000,000 bytes.",
        "flops_definition": "Estimated training Conv/Linear FLOPs, including both local training phases for MSCFL; 1 MFLOP = 1,000,000 FLOPs.",
        "peak_definition": "Maximum or mean of the recorded client peak parameter counts, used as a parameter-memory proxy.",
        "server_speedup_definition": "Method server wall time divided by ClusFLOT server wall time for the same scenario.",
        "emd_solves_factor_definition": "Method total EMD solves divided by ClusFLOT total EMD solves for the same scenario.",
    })
    return comparison, system


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Root containing the completed run matrix")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    comparison, system = write_reports(args.output, seed=args.seed)
    for row in comparison:
        shifted = row["final_round_shift_group_accuracy"]
        suffix = f", shifted {shifted:.2%}" if shifted is not None else ""
        print(f"{row['scenario']:6} {row['method']:8} final macro {row['final_round_macro_accuracy']:.2%}{suffix}")
    for row in system:
        if row["method"] == "mscfl":
            ratio = row["clusflot_server_speedup_vs_method"]
            suffix = f", server speedup {ratio:.2f}x" if ratio is not None else ""
            reduction = row["clusflot_communication_reduction_vs_method_pct"]
            if reduction is not None:
                print(f"{row['scenario']:6} ClusFLOT vs MSCFL: payload reduction {reduction:.2f}%{suffix}")
    print(f"Wrote accuracy and system CSV/JSON tables in {args.output}")


if __name__ == "__main__":
    main()
