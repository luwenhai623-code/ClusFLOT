"""Run and record a 30-client UCI-HAR ClusFLOT smoke experiment."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from clusflot.core.client import evaluate_client, train_client
from clusflot.core.server import ClusFLOTServer, Upload
from clusflot.har_split import load_har_clients
from clusflot.models.prunable_models import HARCNN


def _assign_clients(client_ids: list[int], seed: int) -> tuple[dict[int, float], set[int]]:
    slots = np.random.default_rng(seed + 1).permutation(client_ids).tolist()
    rates = (0.0, 0.25, 0.5, 0.75)
    pruning = {client: rates[i % len(rates)] for i, client in enumerate(slots)}
    selected = np.random.default_rng(seed + 2).choice(client_ids, size=9, replace=False)
    return pruning, set(selected.tolist())


def _run_round(server, clients, round_id, drifted, args):
    dispatches, uploads, local = {}, {}, {}
    dispatch_seconds = 0.0
    local_start = perf_counter()
    for subject_id, data in clients.items():
        begin = perf_counter()
        packet = server.dispatch(round_id, subject_id)
        dispatch_seconds += perf_counter() - begin
        dispatches[subject_id] = packet
        shifted = round_id > args.drift_after and subject_id in drifted
        offset = 1 if shifted else 0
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
        local[subject_id] = {"shifted": shifted, "label_offset": offset,
                             "pre": before, "post": after, "train": training}
    client_seconds = perf_counter() - local_start - dispatch_seconds

    begin = perf_counter()
    result = server.finish_round(round_id, dispatches, uploads)
    aggregate_seconds = perf_counter() - begin
    rows = result.pop("clients")
    for client, row in rows.items():
        row.update(local[client])
    shifted_ids = [client for client in rows if client in drifted]
    controls = [client for client in rows if client not in drifted]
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


def _summarize(metrics: list[dict], details: list[dict], drifted: set[int], drift_after: int) -> dict:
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
        for i in drifted:
            first_flags[i] = next((r for r in range(drift_after + 1, len(metrics) + 1)
                                   if details[r - 1][i]["triggered"]), None)
            first_migrations[i] = next((r for r in range(drift_after + 1, len(metrics) + 1)
                                        if details[r - 1][i]["migrated"]), None)
        drift.update({
            "baseline_shift_group_accuracy": baseline["shift_group_accuracy"],
            "immediate_shift_group_pre_accuracy": after[0]["shift_group_accuracy_pre"],
            "immediate_shift_group_post_accuracy": after[0]["shift_group_accuracy"],
            "final_shift_group_accuracy": after[-1]["shift_group_accuracy"],
            "baseline_shift_group_mean_cost": baseline["shift_group_cost"],
            "immediate_shift_group_mean_cost": after[0]["shift_group_cost"],
            "first_trigger_by_subject": first_flags,
            "first_migration_by_subject": first_migrations,
            "recovered_round_at_baseline": next((r["round"] for r in after
                                                  if r["shift_group_accuracy"] >=
                                                  baseline["shift_group_accuracy"]), None),
            "shift_group_triggers_first_round": after[0]["shift_group_triggered"],
            "shift_group_migrations_first_round": after[0]["shift_group_migrated"],
            "static_triggers": sum(row["triggered"] for row in metrics[:drift_after]),
            "control_triggers_after_shift": sum(row["triggered"] - row["shift_group_triggered"]
                                                 for row in after),
        })
    return {"rounds_completed": len(metrics), "alignment": norm_check,
            "server_timing": timing, "drift": drift}


def _args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/uci-har.zip"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/day2/har_split.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/day2/har-smoke"))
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
    pruning, drifted = _assign_clients(list(clients), args.seed)
    server = ClusFLOTServer(HARCNN(), pruning)
    setup = {"config": vars(args), "torch": str(torch.__version__),
             "device": torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu",
             "pruning_rates": pruning, "shifted_subjects": sorted(drifted),
             "shift_type": "fixed cyclic +1 class remapping on train and local test",
             "clusters": 3, "cache_period": 5, "window": 5, "kappa": 2.0, "sar_lambda": 1.0}
    (args.output / "config.json").write_text(json.dumps(setup, indent=2, default=str) + "\n",
                                              encoding="utf-8")
    metrics, details = [], []
    with (args.output / "rounds.csv").open("w", encoding="utf-8", newline="") as csv_file, \
         (args.output / "clients.jsonl").open("w", encoding="utf-8") as log:
        writer = None
        for round_id in range(1, args.rounds + 1):
            row, per_client = _run_round(server, clients, round_id, drifted, args)
            if writer is None:
                writer = csv.DictWriter(csv_file, fieldnames=list(row))
                writer.writeheader()
            writer.writerow({**row, "cluster_sizes": json.dumps(row["cluster_sizes"])})
            log.write(json.dumps({"round": round_id, "clients": per_client}, allow_nan=False) + "\n")
            csv_file.flush()
            log.flush()
            metrics.append(row)
            details.append(per_client)
            print(f"round {round_id:02d} acc={row['macro_accuracy']:.4f} "
                  f"shift_acc={row['shift_group_accuracy']:.4f} "
                  f"shift_cost={row['shift_group_cost']:.5f} "
                  f"flags={row['triggered']}/{row['shift_group_triggered']} "
                  f"moves={row['migrated']}/{row['shift_group_migrated']} "
                  f"emd={row['emd_solves']} server={row['server_s']:.3f}s", flush=True)

    summary = _summarize(metrics, details, drifted, args.drift_after)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                               encoding="utf-8")


if __name__ == "__main__":
    main()
