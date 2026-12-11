"""Run matched CIFAR-10 feature-shift or label-skew cells."""

from __future__ import annotations

import argparse
from copy import copy
import math
from pathlib import Path

import torch

from clusflot.baselines.accounting import model_params
from clusflot.cifar_split import load_cifar10_clients
from clusflot.core.client import SGD_MOMENTUM, SGD_WEIGHT_DECAY
from clusflot.models.prunable_models import CIFAR10CNN
from run_har_bench import ADAM, METHODS, PROTOCOL_SEED, _digest, _model_digest, _server, _write_run
from run_har_smoke import DriftScenario, _assign_clients


SCENARIOS = ("feature-static", "feature-drift", "label-static", "feature-pair")
LOCAL_BN_SAR_LAMBDA = 0.01


def _args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--scenario", choices=SCENARIOS, required=True)
    parser.add_argument("--archive", type=Path, default=Path("data/cifar-10-python.tar.gz"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/day4/cifar"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--drift-after", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--mscfl-pre-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--optimizer", choices=(ADAM, "sgd"), default=ADAM)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--sar-lambda", type=float)
    parser.add_argument("--local-batchnorm", action="store_true")
    parser.add_argument("--beta", type=float, default=0.3)
    args = parser.parse_args()
    if args.lr is None:
        args.lr = 0.02 if args.optimizer == "sgd" else 0.002
    if not math.isfinite(args.lr) or args.lr <= 0.0:
        parser.error("Learning rate must be finite and positive")
    if args.rounds < 1:
        parser.error("Require at least one round")
    if args.scenario in ("feature-drift", "feature-pair") and not 1 <= args.drift_after < args.rounds:
        parser.error("Drift scenarios require 1 <= drift-after < rounds")
    if args.seed < 0 or not 1 <= args.mscfl_pre_epochs < args.local_epochs or args.batch_size < 1:
        parser.error("Require a nonnegative seed, a positive batch size and two nonempty MSCFL phases")
    uses_sar = args.method in ("clusflot", "subflot")
    if args.sar_lambda is None:
        args.sar_lambda = LOCAL_BN_SAR_LAMBDA if args.local_batchnorm and uses_sar else 1.0
    if not math.isfinite(args.sar_lambda) or args.sar_lambda < 0.0:
        parser.error("SAR lambda must be finite and nonnegative")
    if not uses_sar and args.sar_lambda != 1.0:
        parser.error("Only ClusFLOT and SubFLOT support SAR")
    if args.local_batchnorm and uses_sar and args.sar_lambda != LOCAL_BN_SAR_LAMBDA:
        parser.error("The Local BatchNorm protocol fixes SAR lambda at 0.01 for both OT methods")
    if not args.archive.is_file():
        parser.error("The official CIFAR-10 Python archive must exist")
    return args


def main() -> None:
    args = _args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.vision_fast_path = args.device == "cuda"
    if args.vision_fast_path:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("The CIFAR CUDA mode requires a BF16-capable GPU")
        torch.backends.cudnn.deterministic = True
        torch.cuda.init()

    label = args.scenario == "label-static"
    paired = args.scenario == "feature-pair"
    clients, partition = load_cifar10_clients(args.archive, scenario="label" if label else "feature",
                                              seed=PROTOCOL_SEED, beta=args.beta)
    clients = dict(sorted(clients.items()))
    pruning, domain = _assign_clients(list(clients), PROTOCOL_SEED)
    if label:
        domain = DriftScenario(dict.fromkeys(clients, 0), set())
    initial_model = CIFAR10CNN(local_batchnorm=args.local_batchnorm)
    reference_hash = _model_digest(initial_model)
    server, method_settings = _server(args.method, initial_model, pruning)
    if args.method in ("clusflot", "subflot"):
        method_settings.update(sar_lambda=args.sar_lambda, ot_projection_dtype="float32",
                               emd_cost_dtype="float64")
    if args.method == "clusflot":
        method_settings["anchor_projection_layers"] = 2
    if args.method == "mscfl":
        method_settings.update(pre_epochs=args.mscfl_pre_epochs,
                               post_epochs=args.local_epochs - args.mscfl_pre_epochs)
    client_batching = "data_loader"
    if args.vision_fast_path:
        client_batching = "device_indexed_channels_last"
        if args.optimizer == ADAM:
            client_batching += "_fused_adam"
    results = {}
    for after_shift, rotations in ((False, domain.initial_offsets), (True, domain.post_shift_offsets)):
        results[after_shift] = {
            i: (data.arrays("train", rotation_quarters=rotations[i]),
                data.arrays("test", rotation_quarters=rotations[i]),
                rotations[i], after_shift and i in domain.shifted_subjects)
            for i, data in clients.items()
        }

    config = {
        "dataset": "cifar10", "dataset_protocol": partition["partition"], "architecture": "CIFAR10CNN",
        "method": args.method, "seed": args.seed, "protocol_seed": PROTOCOL_SEED,
        "rounds": args.rounds, "drift_after": args.drift_after, "local_epochs": args.local_epochs,
        "batch_size": args.batch_size, "lr": args.lr, "optimizer": args.optimizer, "device": args.device,
        "device_name": torch.cuda.get_device_name(0) if args.vision_fast_path else "cpu",
        "torch": str(torch.__version__), "cuda": torch.version.cuda if args.vision_fast_path else None,
        "archive_sha256": _digest(args.archive), "manifest_sha256": partition["assignment_sha256"],
        "split_sha256": partition["assignment_sha256"], "partition": partition,
        "initial_model_sha256": reference_hash, "initial_model_params": model_params(initial_model),
        "pruning_rates": pruning, "initial_label_offsets": domain.initial_offsets,
        "post_shift_label_offsets": domain.post_shift_offsets, "shifted_subjects": sorted(domain.shifted_subjects),
        "offset_unit": "quarter_turns_counterclockwise", "method_settings": method_settings,
        "server_torch_threads": torch.get_num_threads(),
        "client_precision": "bf16_autocast_fp32_parameters" if args.vision_fast_path else "fp32",
        "client_batching": client_batching,
        "paired_feature_prefix_rounds": args.drift_after if paired else 0,
    }
    if args.optimizer == "sgd":
        config["optimizer_options"] = {"momentum": SGD_MOMENTUM, "weight_decay": SGD_WEIGHT_DECAY}
    if args.local_batchnorm:
        config["architecture"] = "CIFAR10CNN+LocalBatchNorm"
        config["batchnorm_policy"] = "client_local_affine_and_running_statistics"
        config["initial_shared_model_sha256"] = _model_digest(initial_model, shared_only=True)
    if paired:
        static = copy(args)
        static.scenario = "feature-static"
        checkpoint, prefix = _run(server, clients, domain, static, results, config, fork_at=args.drift_after)
        if checkpoint is None:
            raise RuntimeError("Cannot start the drift branch without its static checkpoint")
        args.scenario = "feature-drift"
        _run(checkpoint, clients, domain, args, results, config, prefix=prefix)
    else:
        _run(server, clients, domain, args, results, config)


def _run(server, clients, domain, args, results, config, **options):
    destination = args.output / args.scenario / args.method / f"seed-{args.seed}"
    destination.mkdir(parents=True, exist_ok=False)
    return _write_run(server, clients, domain, args, results,
                      {**config, "scenario": args.scenario}, destination, **options)


if __name__ == "__main__":
    main()
