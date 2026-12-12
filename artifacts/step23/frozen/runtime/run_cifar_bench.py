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
from clusflot.models.prunable_models import CIFAR10CNN, retained_channel_widths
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
    parser.add_argument("--alpha", type=float, help="ClusFLOT weight on the cluster projection (default: 0.5)")
    parser.add_argument("--warmup-rounds", type=int, default=1)
    parser.add_argument("--width-centering", action="store_true")
    parser.add_argument("--layerwise-centering", action="store_true")
    parser.add_argument("--bias-rms-embedding", action="store_true")
    parser.add_argument("--groupnorm", action="store_true")
    parser.add_argument("--embedding-panel", action="store_true")
    parser.add_argument("--embedding-c", action="store_true", help="Apply only Embedding C at the round-one split")
    parser.add_argument("--embedding-classifier-only", action="store_true",
                        help="Apply only Embedding C's globally centered, unit-normalized classifier at round one")
    parser.add_argument("--active-conv1-direction", action="store_true",
                        help="Score conv1, final convolution and classifier only on supplied Sparse OTA coordinates")
    parser.add_argument("--cluster-mean-direction", action="store_true",
                        help="Center active-coordinate directions on the current equal-cluster mean")
    parser.add_argument("--record-conv1-gradients", action="store_true")
    parser.add_argument("--local-batchnorm", action="store_true")
    parser.add_argument("--beta", type=float, default=0.3)
    parser.add_argument("--ablation", choices=("full","no-clustering","no-drift","prefix","no-sar"), default="full")
    parser.add_argument("--cache-period", type=int, default=5)
    parser.add_argument("--kappa", type=float, default=2.)
    parser.add_argument("--clients", type=int, choices=(20,30,50,100), default=30)
    args = parser.parse_args()
    if args.lr is None:
        args.lr = 0.02 if args.optimizer == "sgd" else 0.002
    if not math.isfinite(args.lr) or args.lr <= 0.0:
        parser.error("Learning rate must be finite and positive")
    if args.rounds < 1:
        parser.error("Require at least one round")
    if args.warmup_rounds < 1:
        parser.error("Warm-up rounds must be positive")
    if args.active_conv1_direction and (args.method != "clusflot" or not args.embedding_c or not args.groupnorm):
        parser.error("--active-conv1-direction requires ClusFLOT, --groupnorm and --embedding-c")
    if args.cluster_mean_direction and not args.active_conv1_direction:
        parser.error("--cluster-mean-direction requires --active-conv1-direction")
    if args.embedding_classifier_only and (args.method != "clusflot" or not args.groupnorm
                                           or args.warmup_rounds != 1 or args.embedding_c
                                           or args.width_centering or args.layerwise_centering
                                           or args.bias_rms_embedding or args.embedding_panel):
        parser.error("--embedding-classifier-only requires ClusFLOT, --groupnorm and one warm-up round without other embedding modes")
    if args.embedding_c and (args.method != "clusflot" or not args.groupnorm or args.warmup_rounds != 1
                             or args.width_centering or args.layerwise_centering
                             or args.bias_rms_embedding or args.embedding_panel):
        parser.error("--embedding-c requires ClusFLOT, --groupnorm and one warm-up round without other embedding modes")
    if args.layerwise_centering and not args.width_centering:
        parser.error("Layerwise centering requires --width-centering")
    if args.bias_rms_embedding and (not args.width_centering or args.layerwise_centering):
        parser.error("Bias/RMS embedding requires --width-centering without --layerwise-centering")
    if args.groupnorm and args.local_batchnorm:
        parser.error("GroupNorm and Local BatchNorm are mutually exclusive")
    if args.embedding_panel and (not args.groupnorm or not args.width_centering or args.warmup_rounds < 2
                                 or args.bias_rms_embedding or args.layerwise_centering):
        parser.error("Embedding panel requires GroupNorm shared warm-up without other embedding variants")
    if args.record_conv1_gradients and args.method != "clusflot":
        parser.error("This gradient diagnostic is scoped to ClusFLOT")
    if (args.warmup_rounds > 1 or args.width_centering) and args.method != "clusflot":
        parser.error("Shared warm-up and width centering apply only to ClusFLOT")
    if args.scenario in ("feature-drift", "feature-pair") and not 1 <= args.drift_after < args.rounds:
        parser.error("Drift scenarios require 1 <= drift-after < rounds")
    if args.seed < 0 or not 1 <= args.mscfl_pre_epochs < args.local_epochs or args.batch_size < 1:
        parser.error("Require a nonnegative seed, a positive batch size and two nonempty MSCFL phases")
    uses_sar = args.method in ("clusflot", "subflot")
    if args.alpha is not None and (args.method != "clusflot" or not 0.0 <= args.alpha <= 1.0):
        parser.error("--alpha is a ClusFLOT-only weight between zero and one")
    if args.alpha is None:
        args.alpha = 0.5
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
                                              seed=PROTOCOL_SEED, beta=args.beta, client_count=args.clients)
    clients = dict(sorted(clients.items()))
    pruning, domain = _assign_clients(list(clients), PROTOCOL_SEED)
    if label:
        domain = DriftScenario(dict.fromkeys(clients, 0), set())
    initial_model = CIFAR10CNN(local_batchnorm=args.local_batchnorm, groupnorm=args.groupnorm)
    args.conv1_gradient_prefix = (min(retained_channel_widths(initial_model, rho)[0] for rho in pruning.values())
                                  if args.record_conv1_gradients else None)
    reference_hash = _model_digest(initial_model)
    server, method_settings = _server(args.method, initial_model, pruning, clusflot_alpha=args.alpha,
                                      clusflot_warmup_rounds=args.warmup_rounds,
                                      clusflot_width_centering=args.width_centering,
                                      clusflot_layerwise_centering=args.layerwise_centering,
                                      clusflot_bias_rms_embedding=args.bias_rms_embedding,
                                      clusflot_embedding_panel=args.embedding_panel,
                                      clusflot_embedding_c=args.embedding_c,
                                      clusflot_embedding_classifier_only=args.embedding_classifier_only,
                                      clusflot_active_conv1_direction=args.active_conv1_direction,
                                      clusflot_cluster_mean_direction=args.cluster_mean_direction)
    if args.method in ("clusflot", "subflot"):
        method_settings.update(sar_lambda=args.sar_lambda, ot_projection_dtype="float32",
                               emd_cost_dtype="float64")
    if args.method == "clusflot":
        method_settings.update(anchor_projection_layers=2,
                               warmup_embedding="normalized_raw_common_prefix_conv1_classifier",
                               warmup_initialization="prefix_slice",
                               warmup_linkage="ward", downlink_projection="hard_injective",
                               uplink_projection="sparse_scatter",
                               aggregation="sample_weighted_matched_coordinates",
                               channel_assignment="linear_sum_assignment_on_ot_mass")
        if args.warmup_rounds > 1 or args.width_centering:
            method_settings.update(
                warmup_rounds=args.warmup_rounds, width_centering=args.width_centering,
                warmup_embedding=("width_centered_normalized_raw_common_prefix_conv1_classifier"
                                  if args.width_centering else "normalized_raw_common_prefix_conv1_classifier"),
                warmup_initialization="fixed_prefix_each_warmup_round_with_history_fusion",
                warmup_aggregation="all_clients_sample_weighted_available_prefix_coordinates",
                warmup_cluster_initialization="clone_final_shared_aggregate",
                warmup_diagnostic_rounds=sorted({1, args.warmup_rounds}),
                warmup_drift_monitoring="disabled_history_cleared_at_split",
                warmup_singleton_centering="keep_raw_vector",
            )
        if args.layerwise_centering:
            method_settings.update(
                layerwise_centering=True,
                warmup_embedding="unit_conv_prefix_rho_centered_and_unit_ot_head_global_centered",
                warmup_embedding_renormalize=False,
                warmup_head_projection="sparse_ot_same_plan_upload_minus_dispatch",
                warmup_head_reference="shared_model_before_round_aggregation",
                warmup_singleton_centering="keep_unit_conv_vector_head_still_global_centered",
                warmup_diagnostic_ot="fresh_per_client_at_diagnostic_rounds",
            )
        if args.bias_rms_embedding:
            method_settings.update(
                bias_rms_embedding=True, layerwise_centering=False,
                warmup_embedding="raw_conv_prefix_rho_centered_rms_matched_and_raw_bias_global_centered",
                warmup_embedding_unit_normalize=False, warmup_embedding_renormalize=False,
                warmup_head_projection="raw_bias_upload_minus_actual_dispatch",
                warmup_head_reference="class_coordinates_no_transport",
                warmup_singleton_centering="zero_conv_residual",
                warmup_zero_rms_policy="keep_zero_residual_scale_zero",
                warmup_rms_target="all_clients_equal_weight_centered_conv_rms_before_scaling",
                warmup_embedding_dtype="float64", warmup_diagnostic_ot="none",
            )
        if args.embedding_panel:
            method_settings.update(
                embedding_panel=True, layerwise_centering=False, bias_rms_embedding=False,
                warmup_embedding="same_snapshot_ABC_panel", warmup_applied_panel="C",
                warmup_panel_definitions={"A": "raw_full_ot_classifier_update",
                                          "B": "raw_conv_prefix_centered_within_rho",
                                          "C": "unit_rho_centered_conv_plus_unit_global_centered_full_ot_classifier"},
                warmup_head_projection="sparse_ot_same_plan_upload_minus_dispatch",
                warmup_head_reference="shared_model_before_round_aggregation",
                warmup_singleton_centering="zero_conv_residual", warmup_embedding_dtype="float64",
                warmup_diagnostic_ot="fresh_per_client_once_shared_by_three_panels",
            )
        if args.embedding_c:
            method_settings.update(
                embedding_c=True, warmup_rounds=1, warmup_embedding="round1_embedding_c",
                warmup_embedding_definition="unit_rho_centered_conv_plus_unit_global_centered_full_ot_classifier",
                warmup_head_projection="sparse_ot_same_plan_upload_minus_dispatch",
                warmup_head_reference="shared_model_before_round_aggregation",
                warmup_embedding_dtype="float64", warmup_diagnostic_rounds=[1],
                warmup_diagnostic_ot="reuse_round_one_aggregation_alignment",
                warmup_cluster_initialization="per_cluster_sparse_ota",
            )
        if args.embedding_classifier_only:
            method_settings.update(
                embedding_c=False, embedding_classifier_only=True, warmup_rounds=1,
                warmup_embedding="round1_embedding_classifier_only",
                warmup_embedding_definition="unit_global_centered_full_ot_classifier",
                warmup_embedding_ablation="remove_only_embedding_c_conv_branch",
                warmup_embedding_selected_dimensions=(initial_model.classifier.weight.numel()
                                                     + initial_model.classifier.bias.numel()),
                warmup_head_projection="sparse_ot_same_plan_upload_minus_dispatch",
                warmup_head_reference="shared_model_before_round_aggregation",
                warmup_embedding_dtype="float64", warmup_diagnostic_rounds=[1],
                warmup_diagnostic_ot="reuse_round_one_aggregation_alignment",
                warmup_cluster_initialization="per_cluster_sparse_ota",
            )
        if args.active_conv1_direction:
            method_settings.update(
                active_conv1_direction=True, anchor_projection_layers=3,
                direction_layers=["features.0", "features.9", "classifier"],
                direction_layer_weighting="equal_mean_cosine",
                direction_coordinates="candidate_cache_selected_output_input_kernel_and_bias",
                direction_unobserved_coordinates="excluded_from_update_and_reference_norms",
                direction_update="same_cache_sparse_upload_minus_dispatch",
                direction_reference="candidate_cluster_minus_initial_model_on_same_selected_coordinates",
                direction_zero_vector_cosine=0.0,
            )
        if args.cluster_mean_direction:
            method_settings.update(
                cluster_mean_direction=True,
                direction_reference="candidate_cluster_minus_current_equal_cluster_mean_on_same_selected_coordinates",
                direction_cluster_mean_weighting="equal_per_cluster",
                direction_cluster_mean_timing="frozen_at_round_start_before_aggregation",
                direction_single_cluster_reference="initial_model",
            )
    if args.method == "mscfl":
        method_settings.update(pre_epochs=args.mscfl_pre_epochs,
                               post_epochs=args.local_epochs - args.mscfl_pre_epochs)
    if args.method == "clusflot":
        server.cluster_count = 1 if args.ablation == "no-clustering" else 3
        server.detect_drift = args.ablation != "no-drift"
        server.prefix_alignment = args.ablation == "prefix"
        server.cache_period = args.cache_period
        server.kappa = args.kappa
        method_settings.update(ablation=args.ablation, clusters=server.cluster_count, online_detection=server.detect_drift,
                               cache_period=server.cache_period, kappa=server.kappa)
        if server.prefix_alignment:
            method_settings.update(downlink_projection="prefix", uplink_projection="prefix",
                                   aggregation="coordinate_sample_average", channel_assignment="fixed_prefix",
                                   transport="prefix_residual_no_emd")
        if args.ablation == "no-sar":
            args.sar_lambda = 0.
            method_settings["sar_lambda"] = 0.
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
    if args.groupnorm:
        config.update(architecture="CIFAR10CNN+GroupNorm", groupnorm=True,
                      normalization={"type": "GroupNorm", "num_groups": 1, "affine": False,
                                     "eps": 1e-5, "placement": "after_each_conv_before_relu"})
    if args.record_conv1_gradients:
        config["conv1_gradient_monitor"] = {
            "prefix_channels": args.conv1_gradient_prefix,
            "parameters": "first_conv_prefix_weight_and_bias",
            "scope": "loss_gradient_before_optimizer_step",
            "step_averaging": "equal_optimizer_steps", "first_step_ce_equivalent": True,
        }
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
