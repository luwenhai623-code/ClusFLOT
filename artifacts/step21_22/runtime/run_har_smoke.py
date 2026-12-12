"""Run a 30-client UCI-HAR smoke experiment with three label regimes."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score
import torch

from clusflot.core.client import evaluate_client, train_client
from clusflot.core.server import ClusFLOTServer, Upload
from clusflot.har_split import load_har_clients
from clusflot.models.prunable_models import HARCNN


@dataclass(frozen=True)
class DriftScenario:
    initial_offsets: dict[int, int]
    shifted_subjects: set[int]

    @property
    def post_shift_offsets(self) -> dict[int, int]:
        return {
            subject: (offset + 1) % 3 if subject in self.shifted_subjects else offset
            for subject, offset in self.initial_offsets.items()
        }


def _assign_clients(client_ids: list[int], seed: int) -> tuple[dict[int, float], DriftScenario]:
    client_ids = sorted(client_ids)
    if len(client_ids) < 10 or len(set(client_ids)) != len(client_ids):
        raise ValueError("Expected at least ten distinct client IDs")
    slots = np.random.default_rng(seed + 1).permutation(client_ids).tolist()
    rates = (0.0, 0.25, 0.5, 0.75)
    pruning = {client: rates[i % len(rates)] for i, client in enumerate(slots)}
    regime_order = np.array_split(np.random.default_rng(seed + 2).permutation(client_ids), 3)
    rng = np.random.default_rng(seed + 3)
    initial_offsets, drifted = {}, set()
    for offset, subjects in enumerate(regime_order):
        initial_offsets.update(dict.fromkeys(subjects.tolist(), offset))
        drifted.update(rng.choice(subjects, size=round(0.3 * len(subjects)), replace=False).tolist())
    return pruning, DriftScenario(initial_offsets, drifted)


def _run_round(server, clients, round_id, scenario, args):
    dispatches, uploads, local = {}, {}, {}
    dispatch_seconds = 0.0
    local_start = perf_counter()
    after_shift = round_id > args.drift_after
    post_shift_offsets = scenario.post_shift_offsets
    for subject_id, data in clients.items():
        begin = perf_counter()
        packet = server.dispatch(round_id, subject_id)
        dispatch_seconds += perf_counter() - begin
        dispatches[subject_id] = packet
        initial_offset = scenario.initial_offsets[subject_id]
        post_shift_offset = post_shift_offsets[subject_id]
        shifted = after_shift and subject_id in scenario.shifted_subjects
        offset = post_shift_offset if after_shift else initial_offset
        train = data.arrays("train", label_offset=offset)
        test = data.arrays("test", label_offset=offset)
        before = evaluate_client(packet.model, test, args.device)
        trained, training = train_client(
            packet.model, train, args.device, packet.rho, packet.migration_age,
            local_epochs=args.local_epochs, batch_size=args.batch_size, lr=args.lr,
            seed=args.seed + round_id * 100 + subject_id, sar_lambda=1.0,
        )
        after = evaluate_client(trained, test, args.device)
        uploads[subject_id] = Upload(trained.cpu(), len(train[1]))
        local[subject_id] = {
            "shifted": shifted,
            "label_offset": offset,
            "label_offset_before_drift": initial_offset,
            "label_offset_after_drift": post_shift_offset,
            "label_offset_changed_this_round": shifted and round_id == args.drift_after + 1,
            "pre": before,
            "post": after,
            "train": training,
        }
    client_seconds = perf_counter() - local_start - dispatch_seconds

    begin = perf_counter()
    result = server.finish_round(round_id, dispatches, uploads)
    aggregate_seconds = perf_counter() - begin
    rows = result.pop("clients")
    result.setdefault("reclustered", False)
    for client, row in rows.items():
        row.setdefault("migration_reason", None)
        row.update(local[client])
    shifted_ids = [client for client in rows if client in scenario.shifted_subjects]
    controls = [client for client in rows if client not in scenario.shifted_subjects]
    metrics = {
        "round": round_id, "after_shift": round_id > args.drift_after,
        "macro_accuracy_pre": mean(row["pre"]["accuracy"] for row in rows.values()),
        "macro_accuracy": mean(row["post"]["accuracy"] for row in rows.values()),
        "shift_group_accuracy_pre": mean(rows[i]["pre"]["accuracy"] for i in shifted_ids),
        "shift_group_accuracy": mean(rows[i]["post"]["accuracy"] for i in shifted_ids),
        "control_accuracy": mean(rows[i]["post"]["accuracy"] for i in controls),
        "shift_group_cost": mean(rows[i]["cost"] for i in shifted_ids),
        "control_cost": mean(rows[i]["cost"] for i in controls),
        "triggered": sum(row["triggered"] for row in rows.values()),
        "migrated": sum(row["migrated"] for row in rows.values()),
        "shift_group_triggered": sum(rows[i]["triggered"] for i in shifted_ids),
        "shift_group_migrated": sum(rows[i]["migrated"] for i in shifted_ids),
        "dispatch_s": dispatch_seconds, "receive_s": aggregate_seconds,
        "server_s": dispatch_seconds + aggregate_seconds, "client_s": client_seconds,
        **result,
    }
    return metrics, rows


def _score_regimes(rows: dict, cluster_sizes: dict) -> dict:
    """Score assignments after server updates without providing any regime labels to it."""
    regime_ids = [0, 1, 2]
    cluster_ids = sorted(cluster_sizes)
    offsets = [row["label_offset"] for row in rows.values()]
    clusters = [row["cluster"] for row in rows.values()]
    table = np.zeros((len(regime_ids), len(cluster_ids)), dtype=int)
    cluster_positions = {cluster: position for position, cluster in enumerate(cluster_ids)}
    for offset, cluster in zip(offsets, clusters, strict=True):
        table[offset, cluster_positions[cluster]] += 1
    source, destination = linear_sum_assignment(table, maximize=True)
    return {
        "accuracy": int(table[source, destination].sum()) / len(rows),
        "ari": float(adjusted_rand_score(offsets, clusters)),
        "regime_to_cluster": {
            regime_ids[i]: cluster_ids[j] for i, j in zip(source, destination, strict=True)
        },
        "contingency": table.tolist(),
        "regime_ids": regime_ids,
        "cluster_ids": cluster_ids,
    }


def _label_moves(round_id: int, rows: dict, frozen_matching: dict | None) -> dict:
    targets = {} if frozen_matching is None else frozen_matching["regime_to_cluster"]
    for row in rows.values():
        source, cluster = row["source_cluster"], row["cluster"]
        moved = round_id > 1 and source != cluster
        target = targets.get(row["label_offset"])
        started_in_target = source == target if target is not None else None
        ended_in_target = cluster == target if target is not None else None
        outcome = None
        if moved and not row["shifted"]:
            outcome = "false_unshifted"
        elif moved and ended_in_target:
            outcome = "correct_shifted"
        elif moved:
            outcome = "wrong_shifted"
        row.update({
            "actual_cluster_move": moved,
            "frozen_target_cluster": target,
            "source_matches_frozen_target": started_in_target,
            "cluster_matches_frozen_target": ended_in_target,
            "migration_outcome": outcome,
        })

    shifted_rows = [row for row in rows.values() if row["shifted"]]
    outcomes = [row["migration_outcome"] for row in rows.values()]
    return {
        "actual_moves": sum(row["actual_cluster_move"] for row in rows.values()),
        "correct_shift_migrations": outcomes.count("correct_shifted"),
        "wrong_shift_migrations": outcomes.count("wrong_shifted"),
        "false_migrations": outcomes.count("false_unshifted"),
        "shift_group_already_in_target": sum(
            row["source_matches_frozen_target"] is True for row in shifted_rows
        ),
        "shift_group_in_target": sum(
            row["cluster_matches_frozen_target"] is True for row in shifted_rows
        ),
        "frozen_regime_accuracy": (
            sum(row["cluster_matches_frozen_target"] is True for row in rows.values()) / len(rows)
            if targets else None
        ),
    }


def _summarize(
    metrics: list[dict], details: list[dict], drifted: set[int], drift_after: int,
    initial_matching: dict, frozen_matching: dict,
) -> dict:
    timing = {}
    for strategy in ("full_refresh", "cache_only", "drift_refresh"):
        group = [row for row in metrics if row["strategy"] == strategy]
        if group:
            timing[strategy] = {"rounds": [row["round"] for row in group],
                                "mean_server_s": mean(row["server_s"] for row in group),
                                "mean_emd_solves": mean(row["emd_solves"] for row in group)}
    per_rate: dict[str, list[float]] = {}
    per_layer: dict[str, list[float]] = {}
    for client in details[0].values():
        for name, layer in client["norm_check"].items():
            per_rate.setdefault(str(client["rho"]), []).append(layer["ratio"])
            per_layer.setdefault(name, []).append(layer["ratio"])
    norm_check = {
        "round": 1,
        "ratio_by_prune_rate": {key: {"min": min(v), "max": max(v), "mean": mean(v)}
                                for key, v in per_rate.items()},
        "ratio_by_layer": {key: {"min": min(v), "max": max(v), "mean": mean(v)}
                           for key, v in per_layer.items()},
    }
    drift = {"first_shifted_round": drift_after + 1, "subjects": sorted(drifted)}
    if len(metrics) > drift_after:
        baseline = metrics[drift_after - 1]
        after = metrics[drift_after:]
        first_flags = {}
        first_migrations = {}
        first_correct_moves = {}
        for i in sorted(drifted):
            first_flags[i] = next((r for r in range(drift_after + 1, len(metrics) + 1)
                                   if details[r - 1][i]["triggered"]), None)
            first_migrations[i] = next((r for r in range(drift_after + 1, len(metrics) + 1)
                                        if details[r - 1][i]["actual_cluster_move"]), None)
            first_correct_moves[i] = next((
                r for r in range(drift_after + 1, len(metrics) + 1)
                if details[r - 1][i]["migration_outcome"] == "correct_shifted"
            ), None)
        already_in_target = sorted(
            i for i in drifted if details[drift_after][i]["source_matches_frozen_target"]
        )
        eligible = sorted(drifted.difference(already_in_target))
        successful = [i for i in eligible if first_correct_moves[i] is not None]
        drift.update({
            "baseline_shift_group_accuracy": baseline["shift_group_accuracy"],
            "immediate_shift_group_pre_accuracy": after[0]["shift_group_accuracy_pre"],
            "immediate_shift_group_post_accuracy": after[0]["shift_group_accuracy"],
            "final_shift_group_accuracy": after[-1]["shift_group_accuracy"],
            "baseline_shift_group_mean_cost": baseline["shift_group_cost"],
            "immediate_shift_group_mean_cost": after[0]["shift_group_cost"],
            "first_trigger_by_subject": first_flags,
            "first_migration_by_subject": first_migrations,
            "first_correct_migration_by_subject": first_correct_moves,
            "recovered_round_at_baseline": next((r["round"] for r in after
                                                  if r["shift_group_accuracy"] >=
                                                  baseline["shift_group_accuracy"]), None),
            "shift_group_triggers_first_round": after[0]["shift_group_triggered"],
            "shift_group_migrations_first_round": after[0]["shift_group_migrated"],
            "static_triggers": sum(row["triggered"] for row in metrics[:drift_after]),
            "control_triggers_after_shift": sum(row["triggered"] - row["shift_group_triggered"]
                                                 for row in after),
            "static_false_migrations": sum(row["false_migrations"] for row in metrics[:drift_after]),
            "actual_moves_after_shift": sum(row["actual_moves"] for row in after),
            "correct_migrations_after_shift": sum(row["correct_shift_migrations"] for row in after),
            "wrong_migrations_after_shift": sum(row["wrong_shift_migrations"] for row in after),
            "false_control_migrations_after_shift": sum(row["false_migrations"] for row in after),
            "already_in_target_at_shift_subjects": already_in_target,
            "eligible_for_target_migration_subjects": eligible,
            "successfully_migrated_eligible_subjects": successful,
            "eligible_migration_success_rate": len(successful) / len(eligible) if eligible else None,
            "shift_group_in_target_at_end": after[-1]["shift_group_in_target"],
        })
    curve_columns = (
        "round", "macro_accuracy_pre", "macro_accuracy", "shift_group_accuracy_pre",
        "shift_group_accuracy", "control_accuracy", "regime_assignment_accuracy",
        "regime_assignment_ari", "frozen_regime_accuracy",
    )
    return {
        "rounds_completed": len(metrics),
        "alignment": norm_check,
        "server_timing": timing,
        "clustering": {
            "initial_hc": {"round": 1, **initial_matching},
            "frozen_matching": {"round": drift_after, **frozen_matching},
            "global_recluster_rounds": [row["round"] for row in metrics if row["reclustered"]],
        },
        "drift": drift,
        "accuracy_curve": [{key: row[key] for key in curve_columns} for row in metrics],
    }


def _args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/uci-har.zip"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/day2/har_split.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/day2-hotfix/har-smoke"))
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--drift-after", type=int, default=10)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.002)
    args = parser.parse_args()
    if not 1 <= args.drift_after <= args.rounds or args.local_epochs < 1 or args.batch_size < 1:
        parser.error("Expected 1 <= drift-after <= rounds, and positive epochs and batch size")
    return args


def main() -> None:
    args = _args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --device cpu for a local dry run")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    clients = dict(sorted(load_har_clients(args.archive, seed=args.seed,
                                           manifest_path=args.manifest).items()))
    if len(clients) != 30:
        raise RuntimeError("The smoke experiment requires all 30 UCI-HAR subjects")
    pruning, scenario = _assign_clients(list(clients), args.seed)
    server = ClusFLOTServer(HARCNN(), pruning)
    setup = {"config": vars(args), "torch": str(torch.__version__),
             "device": torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu",
             "pruning_rates": pruning, "shifted_subjects": sorted(scenario.shifted_subjects),
             "shift_type": "switch label regime from offset r to (r + 1) mod 3",
             "regime_definition": "in train and test, map label y to (y + offset) mod 6",
             "initial_label_offsets": scenario.initial_offsets,
             "post_shift_label_offsets": scenario.post_shift_offsets,
             "regime_metadata_use": "client-side label remapping and post-round scoring only",
             "clusters": 3, "cache_period": 5, "window": 5, "kappa": 2.0, "sar_lambda": 1.0}
    (args.output / "config.json").write_text(json.dumps(setup, indent=2, default=str) + "\n",
                                              encoding="utf-8")
    metrics, details = [], []
    initial_matching = None
    frozen_matching = None
    with (args.output / "rounds.csv").open("w", encoding="utf-8", newline="") as csv_file, \
         (args.output / "clients.jsonl").open("w", encoding="utf-8") as log:
        writer = None
        for round_id in range(1, args.rounds + 1):
            row, per_client = _run_round(server, clients, round_id, scenario, args)
            matching = _score_regimes(per_client, row["cluster_sizes"])
            if round_id == 1:
                initial_matching = matching
            if round_id == args.drift_after:
                frozen_matching = matching
            row["regime_assignment_accuracy"] = matching["accuracy"]
            row["regime_assignment_ari"] = matching["ari"]
            row.update(_label_moves(round_id, per_client, frozen_matching))
            if writer is None:
                writer = csv.DictWriter(csv_file, fieldnames=list(row))
                writer.writeheader()
            writer.writerow({key: json.dumps(value) if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})
            log.write(json.dumps({"round": round_id, "clients": per_client}, allow_nan=False) + "\n")
            csv_file.flush()
            log.flush()
            metrics.append(row)
            details.append(per_client)
            print(f"round {round_id:02d} acc={row['macro_accuracy']:.4f} "
                  f"shift_acc={row['shift_group_accuracy']:.4f} "
                  f"shift_cost={row['shift_group_cost']:.5f} "
                  f"flags={row['triggered']}/{row['shift_group_triggered']} "
                  f"moves={row['actual_moves']} target_moves={row['correct_shift_migrations']} "
                  f"regime_acc={row['regime_assignment_accuracy']:.4f} "
                  f"emd={row['emd_solves']} server={row['server_s']:.3f}s", flush=True)

    summary = _summarize(
        metrics, details, scenario.shifted_subjects, args.drift_after,
        initial_matching, frozen_matching,
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                               encoding="utf-8")


if __name__ == "__main__":
    main()
