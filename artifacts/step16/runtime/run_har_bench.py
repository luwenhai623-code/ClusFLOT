"""Run one matched UCI-HAR method/scenario/seed cell."""

from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from clusflot.baselines.accounting import (
    channel_mask_payload_bytes, conv_linear_training_flops, model_params, model_payload_bytes,
)
from clusflot.baselines.mscfl import MSCFLServer, train_mscfl_client
from clusflot.baselines.slicing import SlicingServer
from clusflot.baselines.subflot import SubFLOTServer
from clusflot.core.client import evaluate_client, train_client
from clusflot.core.server import ClusFLOTServer, Upload
from clusflot.har import HARCNN
from clusflot.har_split import load_har_clients
from clusflot.models.prunable_models import PrunableCNN, shared_model_state
from run_har_smoke import _assign_clients


METHODS = ("heterofl", "fedrolex", "mscfl", "subflot", "clusflot")
SCENARIOS = ("static", "drift", "gradual")
PROTOCOL_SEED = 42
ADAM = "adam"
MSCFL_HAMMING_THRESHOLD = 1.1
GRADUAL_LEVELS = {16: 1, 18: 2, 20: 3, 22: 4, 24: 5}


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _model_digest(model: PrunableCNN, *, shared_only: bool = False) -> str:
    digest = sha256()
    state = shared_model_state(model) if shared_only else model.state_dict()
    for name, tensor in state.items():
        digest.update(name.encode())
        digest.update(tensor.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _server(method, model, rates, *, clusflot_alpha=0.5,
            clusflot_warmup_rounds=1, clusflot_width_centering=False, clusflot_layerwise_centering=False,
            clusflot_bias_rms_embedding=False, clusflot_embedding_panel=False, clusflot_embedding_c=False,
            clusflot_embedding_classifier_only=False, clusflot_active_conv1_direction=False,
            clusflot_cluster_mean_direction=False):
    if clusflot_embedding_classifier_only and method != "clusflot":
        raise ValueError("Classifier-only embedding requires ClusFLOT")
    if clusflot_active_conv1_direction and method != "clusflot":
        raise ValueError("Active conv1 direction requires ClusFLOT")
    if clusflot_cluster_mean_direction and method != "clusflot":
        raise ValueError("Cluster-mean direction requires ClusFLOT")
    if method in ("heterofl", "fedrolex"):
        rolling = method == "fedrolex"
        return SlicingServer(model, rates, rolling=rolling), {
            "rolling_stride": int(rolling), "aggregation": "sample_weighted_available_positions",
        }
    if method == "mscfl":
        return MSCFLServer(model, rates, clusters=3, hamming_threshold=MSCFL_HAMMING_THRESHOLD), {
            "clusters": 3, "hamming_threshold": MSCFL_HAMMING_THRESHOLD,
            "aggregation": "client_mean_on_available_mask_intersections",
        }
    if method == "subflot":
        return SubFLOTServer(model, rates), {"clusters": 1, "alpha": 0.5, "sar_lambda": 1.0,
                                            "transport": "independent_full_otp_and_ota"}
    return ClusFLOTServer(model, rates, alpha=clusflot_alpha, warmup_rounds=clusflot_warmup_rounds,
                         width_centering=clusflot_width_centering, layerwise_centering=clusflot_layerwise_centering,
                         bias_rms_embedding=clusflot_bias_rms_embedding, embedding_panel=clusflot_embedding_panel,
                         embedding_c=clusflot_embedding_c,
                         embedding_classifier_only=clusflot_embedding_classifier_only,
                         active_conv1_direction=clusflot_active_conv1_direction,
                         cluster_mean_direction=clusflot_cluster_mean_direction), {
        "clusters": 3, "alpha": clusflot_alpha, "alpha_reset": 0.9,
        "sar_lambda": 1.0, "cache_period": 5, "window": 5, "kappa": 2.0,
    }


def _one_client(packet, train, test, round_id, client_id, args):
    seed = args.seed + 100 * round_id + client_id
    fast = getattr(args, "vision_fast_path", False)
    optimizer = getattr(args, "optimizer", ADAM)
    pre = evaluate_client(packet.model, test, args.device, vision_fast_path=fast)
    is_mscfl = args.method == "mscfl"
    if is_mscfl:
        upload, training = train_mscfl_client(
            packet.model, train, args.device, packet.rho, pre_epochs=args.mscfl_pre_epochs,
            local_epochs=args.local_epochs, batch_size=args.batch_size, lr=args.lr, seed=seed,
            optimizer=optimizer, vision_fast_path=fast,
        )
        phase_examples = training["phase_examples"]
        train_flops = (conv_linear_training_flops(packet.model) * phase_examples["full"]
                       + conv_linear_training_flops(upload.model) * phase_examples["pruned"])
        mask_bytes = channel_mask_payload_bytes(packet.model)
    else:
        sar_lambda = getattr(args, "sar_lambda", 1.0) if args.method in ("clusflot", "subflot") else 0.0
        trained, training = train_client(
            packet.model, train, args.device, packet.rho, packet.migration_age,
            local_epochs=args.local_epochs, batch_size=args.batch_size, lr=args.lr, seed=seed,
            sar_lambda=sar_lambda, optimizer=optimizer,
            vision_fast_path=fast,
            conv1_gradient_prefix=getattr(args, "conv1_gradient_prefix", None),
        )
        upload = Upload(trained, len(train[1]))
        train_flops = conv_linear_training_flops(upload.model) * training["examples_seen"]
        mask_bytes = 0
    if is_mscfl and sum(training["phase_examples"].values()) != args.local_epochs * upload.samples:
        raise RuntimeError("MSCFL local phases did not use the common number of training examples")
    post = evaluate_client(upload.model, test, args.device, vision_fast_path=fast)
    return upload, {
        "pre": pre, "post": post, "training": training, "rho": packet.rho,
        "download_bytes": model_payload_bytes(packet.model),
        "upload_bytes": model_payload_bytes(upload.model) + mask_bytes,
        "upload_mask_bytes": mask_bytes,
        "train_conv_linear_flops": train_flops,
        "peak_model_params": max(model_params(packet.model), model_params(upload.model)),
    }


def _round(server, clients, scenario, round_id, args, results):
    gradual = args.scenario == "gradual"
    if gradual:
        phase = max((level for start, level in GRADUAL_LEVELS.items() if start <= round_id), default=0)
    else:
        phase = args.scenario in ("drift", "feature-drift") and round_id > args.drift_after
    after_shift = bool(phase)
    dispatches, uploads, details = {}, {}, {}
    dispatch_seconds = 0.0
    start = perf_counter()
    for client_id in clients:
        begin = perf_counter()
        packet = server.dispatch(round_id, client_id)
        dispatch_seconds += perf_counter() - begin
        dispatches[client_id] = packet
        train, test, offset, is_shifted = results[phase][client_id]
        upload, row = _one_client(packet, train, test, round_id, client_id, args)
        uploads[client_id] = upload
        row.update(label_offset=offset, in_shift_group=client_id in scenario.shifted_subjects,
                   shifted=is_shifted)
        if gradual:
            row["shift_fraction"] = phase / 5 if is_shifted else 0.0
        details[client_id] = row
    client_seconds = perf_counter() - start - dispatch_seconds
    begin = perf_counter()
    feedback = server.finish_round(round_id, dispatches, uploads)
    receive_seconds = perf_counter() - begin
    for client_id, record in feedback["clients"].items():
        details[client_id].update(record)
    values = list(details.values())
    shifted_group = [row for row in values if row["in_shift_group"]]
    return {
        "round": round_id,
        "after_shift": after_shift,
        "clients": len(values),
        "macro_accuracy_pre": mean(row["pre"]["accuracy"] for row in values),
        "macro_accuracy": mean(row["post"]["accuracy"] for row in values),
        "shift_group_accuracy_pre": mean(row["pre"]["accuracy"] for row in shifted_group) if shifted_group else None,
        "shift_group_accuracy": mean(row["post"]["accuracy"] for row in shifted_group) if shifted_group else None,
        "control_accuracy": mean(row["post"]["accuracy"] for row in values if not row["in_shift_group"]),
        "triggered": sum(bool(row.get("triggered")) for row in values),
        "migrated": sum(bool(row.get("migrated")) for row in values),
        "shift_group_triggered": sum(bool(row.get("triggered")) for row in shifted_group),
        "shift_group_migrated": sum(bool(row.get("migrated")) for row in shifted_group),
        "reclustered": bool(feedback.get("reclustered")),
        "cluster_sizes": json.dumps(feedback["cluster_sizes"], sort_keys=True),
        "download_bytes": sum(row["download_bytes"] for row in values),
        "upload_bytes": sum(row["upload_bytes"] for row in values),
        "train_conv_linear_flops": sum(row["train_conv_linear_flops"] for row in values),
        "peak_model_params": max(row["peak_model_params"] for row in values),
        "peak_model_params_mean": mean(row["peak_model_params"] for row in values),
        "dispatch_s": dispatch_seconds,
        "receive_s": receive_seconds,
        "server_s": dispatch_seconds + receive_seconds,
        "client_s": client_seconds,
        "emd_solves": feedback["emd_solves"],
        "strategy": feedback["strategy"],
    }, details


def _args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--scenario", choices=SCENARIOS, required=True)
    parser.add_argument("--archive", type=Path, default=Path("data/uci-har.zip"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/day2/har_split.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/day3"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--drift-after", type=int, default=20)
    parser.add_argument("--mscfl-pre-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.002)
    args = parser.parse_args()
    if args.rounds <= args.drift_after or args.drift_after < 1:
        parser.error("Require 1 <= drift-after < rounds")
    if args.scenario == "gradual" and args.rounds < 25:
        parser.error("The five-stage gradual protocol requires at least 25 rounds")
    if not 1 <= args.mscfl_pre_epochs < args.local_epochs or args.batch_size < 1 or args.seed < 0:
        parser.error("Require positive batch size, nonnegative seed, and 0 < MSCFL pre epochs < local epochs")
    if not args.manifest.is_file() or not args.archive.is_file():
        parser.error("The fixed HAR manifest and dataset ZIP must exist")
    return args


def main() -> None:
    args = _args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        torch.backends.cudnn.deterministic = True
        torch.cuda.init()
    archive_hash, manifest_hash = _digest(args.archive), _digest(args.manifest)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    clients = dict(sorted(load_har_clients(args.archive, seed=PROTOCOL_SEED,
                                           manifest_path=args.manifest).items()))
    pruning, scenario = _assign_clients(list(clients), PROTOCOL_SEED)
    initial = HARCNN()
    reference_hash = _model_digest(initial)
    server, method_settings = _server(args.method, initial, pruning)
    if args.method == "mscfl":
        method_settings.update(pre_epochs=args.mscfl_pre_epochs,
                               post_epochs=args.local_epochs - args.mscfl_pre_epochs)
    results = {}
    for after_shift, offsets in ((False, scenario.initial_offsets), (True, scenario.post_shift_offsets)):
        results[after_shift] = {
            i: (data.arrays("train", label_offset=offsets[i]), data.arrays("test", label_offset=offsets[i]),
                offsets[i], after_shift and i in scenario.shifted_subjects)
            for i, data in clients.items()
        }
    if args.scenario == "gradual":
        results = _gradual_results(results[False], results[True], scenario.shifted_subjects)

    destination = args.output / args.scenario / args.method / f"seed-{args.seed}"
    destination.mkdir(parents=True, exist_ok=False)
    config = {
        "method": args.method, "scenario": args.scenario, "seed": args.seed, "protocol_seed": PROTOCOL_SEED,
        "rounds": args.rounds, "drift_after": args.drift_after, "local_epochs": args.local_epochs,
        "batch_size": args.batch_size, "lr": args.lr, "optimizer": ADAM, "device": args.device,
        "device_name": torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu",
        "torch": str(torch.__version__), "cuda": torch.version.cuda if args.device == "cuda" else None,
        "archive_sha256": archive_hash, "manifest_sha256": manifest_hash, "split_sha256": manifest["split_sha256"],
        "initial_model_sha256": reference_hash, "initial_model_params": model_params(initial),
        "pruning_rates": pruning, "initial_label_offsets": scenario.initial_offsets,
        "post_shift_label_offsets": scenario.post_shift_offsets, "shifted_subjects": sorted(scenario.shifted_subjects),
        "method_settings": method_settings,
    }
    if args.scenario == "gradual":
        config.update(gradual_started_at=16, gradual_transition_through=25,
                      gradual_schedule={start: level / 5 for start, level in GRADUAL_LEVELS.items()},
                      gradual_partition="nested seeded window remapping within each participant and split")
    _write_run(server, clients, scenario, args, results, config, destination)


def _gradual_results(original, shifted, moved):
    """Apply a nested fraction of the final label remap to each client's windows."""
    stages = {0: original, 5: shifted}
    stages.update({level: dict(original) for level in range(1, 5)})
    for client in sorted(moved):
        partial = {level: [] for level in range(1, 5)}
        for split, ((windows, old), (_, new)) in enumerate(zip(original[client][:2], shifted[client][:2], strict=True)):
            generator = np.random.default_rng(np.random.SeedSequence([PROTOCOL_SEED, client, split]))
            order = torch.from_numpy(generator.permutation(len(old)))
            for level in range(1, 5):
                indices = order[:round(len(old) * level / 5)]
                labels = old.clone()
                labels[indices] = new[indices]
                partial[level].append((windows, labels))
        for level, (train, test) in partial.items():
            stages[level][client] = (train, test, None, True)
    return stages


def _write_run(server, clients, scenario, args, results, config, destination, *, prefix=(), fork_at=None):
    """Persist every complete round and optionally fork a deterministic shared prefix."""
    _write_json(destination / "config.json", config)
    metrics = []
    checkpoint = None
    recorded_prefix = []
    with (destination / "rounds.csv").open("w", newline="", encoding="utf-8") as rows, \
            (destination / "clients.jsonl").open("w", encoding="utf-8") as client_rows:
        writer = None
        for round_id in range(1, args.rounds + 1):
            if round_id <= len(prefix):
                row, details = prefix[round_id - 1]
            else:
                row, details = _round(server, clients, scenario, round_id, args, results)
            if fork_at is not None and round_id <= fork_at:
                recorded_prefix.append((row, details))
                if round_id == fork_at:
                    checkpoint = deepcopy(server)
            if writer is None:
                writer = csv.DictWriter(rows, fieldnames=list(row))
                writer.writeheader()
            client_rows.write(json.dumps({"round": round_id, "clients": details}, allow_nan=False) + "\n")
            client_rows.flush()
            writer.writerow(row)
            rows.flush()
            metrics.append(row)
            shifted = row["shift_group_accuracy"]
            print(f"{args.scenario}/{args.method}/{args.seed} r{round_id:02d} "
                  f"acc={row['macro_accuracy']:.4f} shift={f'{shifted:.4f}' if shifted is not None else 'n/a'} "
                  f"flags={row['triggered']} moved={row['migrated']} "
                  f"server={row['server_s']:.3f}s EMD={row['emd_solves']}", flush=True)
    _write_json(destination / "summary.json", {"rounds_completed": len(metrics),
                                                "last_round": metrics[-1],
                                                "total_emd_solves": sum(r["emd_solves"] for r in metrics)})
    return checkpoint, recorded_prefix


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
