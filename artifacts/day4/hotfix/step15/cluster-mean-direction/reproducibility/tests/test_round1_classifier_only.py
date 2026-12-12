from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
from torch.nn.functional import normalize

from clusflot.core import ot_align, server as server_module
from clusflot.core.server import ClusFLOTServer, Upload
from clusflot.models.prunable_models import CIFAR10CNN
import run_cifar_bench
from run_har_bench import _server


class RoundOneClassifierOnlyTest(TestCase):
    @torch.no_grad()
    def test_exact_c_head_same_inputs_sparse_aggregation_and_round_two_cache(self):
        torch.manual_seed(13)
        reference = CIFAR10CNN(width=4, groupnorm=True)
        rates = {1: 0.0, 2: 0.0, 3: 0.25, 4: 0.25, 5: 0.75, 6: 0.75}
        current = ClusFLOTServer(reference, rates, alpha=0.7, embedding_classifier_only=True)
        baseline = ClusFLOTServer(reference, rates, alpha=0.7, embedding_c=True)
        packets = {i: current.dispatch(1, i) for i in rates}
        baseline_packets = {i: baseline.dispatch(1, i) for i in rates}
        uploads = {}
        for i, packet in packets.items():
            for name, value in packet.model.state_dict().items():
                torch.testing.assert_close(value, baseline_packets[i].model.state_dict()[name], rtol=0, atol=0)
            local = deepcopy(packet.model)
            local.features[0].bias[0].add_(i / 16)
            local.classifier.weight[i].add_(i / 16)
            local.classifier.bias[i].add_(i / 8)
            uploads[i] = Upload(local, i)

        with patch.object(server_module, "_cosine_clusters", wraps=server_module._cosine_clusters) as cluster:
            c_result = baseline.finish_round(1, baseline_packets, uploads)
        c_vectors = torch.stack(cluster.call_args.args[0])
        with (patch.object(server_module, "_cosine_clusters", wraps=server_module._cosine_clusters) as cluster,
              patch.object(server_module, "_warmup_embedding_panel", wraps=server_module._warmup_embedding_panel) as panel,
              patch.object(server_module, "_sparse_aggregate", wraps=server_module._sparse_aggregate) as aggregate,
              patch.object(ot_align, "_solve", wraps=ot_align._solve) as solve):
            result = current.finish_round(1, packets, uploads)
        self.assertEqual(solve.call_count, 4 * len(rates))
        self.assertEqual(result["emd_solves"], solve.call_count)
        cluster.assert_called_once()
        self.assertTrue(cluster.call_args.kwargs["ward"])
        head_dimensions = reference.classifier.weight.numel() + reference.classifier.bias.numel()
        actual = torch.stack(cluster.call_args.args[0])
        torch.testing.assert_close(actual, c_vectors[:, -head_dimensions:], rtol=0, atol=0)
        raw_heads = torch.stack([parts[1] for parts in panel.call_args.args[0]]).double()
        torch.testing.assert_close(actual, normalize(raw_heads - raw_heads.mean(0), dim=1), rtol=0, atol=0)
        self.assertFalse(torch.equal(actual, raw_heads))  # Step 11 A used these uncentered heads.
        self.assertEqual(aggregate.call_count, 3)
        for label, call in enumerate(aggregate.call_args_list):
            members = [i for i, state in current.clients.items() if state.cluster == label]
            self.assertTrue(members)
            self.assertEqual([id(upload) for upload in call.args[1]], [id(uploads[i]) for i in members])
            for cache, i in zip(call.args[2], members, strict=True):
                self.assertIs(cache, current.clients[i].cache)
            samples = sum(uploads[i].samples for i in members)
            expected = sum(uploads[i].model.classifier.bias * uploads[i].samples for i in members) / samples
            torch.testing.assert_close(current.models[label].classifier.bias, expected)
            expected_conv = reference.features[0].bias.clone()
            for channel in range(expected_conv.numel()):
                values = [(uploads[i].model.features[0].bias[column], uploads[i].samples)
                          for i in members for column, selected in enumerate(current.clients[i].cache.selected[0])
                          if selected == channel]
                if values:
                    expected_conv[channel] = sum(value * n for value, n in values) / sum(n for _, n in values)
            torch.testing.assert_close(current.models[label].features[0].bias, expected_conv)

        for i, record in result["clients"].items():
            expected = c_result["clients"][i]["embedding_diagnostic"]
            diagnostic = record["embedding_diagnostic"]
            for key in ("input_sha256", "raw_l2", "centered_l2", "c_unit_l2", "vector_dimensions",
                        "head_global_centered_mean_l2", "conv_group_centered_mean_l2"):
                self.assertEqual(diagnostic[key], expected[key])
            self.assertEqual(diagnostic["embedding"], "classifier_only")
            self.assertEqual(diagnostic["embedding_definition"], "unit_global_centered_full_ot_classifier")
            self.assertEqual(diagnostic["selected_dimensions"], head_dimensions)
            self.assertEqual(diagnostic["cluster"], record["cluster"])
            self.assertTrue(diagnostic["applied"])
            self.assertEqual(current.clients[i].costs, (record["cost"],))
            self.assertEqual(record["cost"], c_result["clients"][i]["cost"])
            self.assertFalse(record["triggered"] or record["migrated"])

        # With identical post-split state, R2 must be bitwise identical to C's
        # established path: cached hard downlink, cached sparse uplink, history append.
        ordinary = deepcopy(current)
        ordinary.embedding_classifier_only = False
        ordinary.embedding_c = True
        old_caches = {i: state.cache for i, state in current.clients.items()}
        old_history = {i: state.costs for i, state in current.clients.items()}
        with patch.object(server_module, "_project_model", wraps=server_module._project_model) as project:
            next_packets = {i: current.dispatch(2, i) for i in rates}
        self.assertEqual(project.call_count, len(rates))
        ordinary_packets = {i: ordinary.dispatch(2, i) for i in rates}
        for i, call in zip(rates, project.call_args_list, strict=True):
            self.assertIs(call.args[0], current.models[current.clients[i].cluster])
            self.assertIs(call.args[2], old_caches[i])
            self.assertEqual(call.kwargs, {"downlink": True, "alpha": 0.7, "hard_downlink": True})
            for name, value in next_packets[i].model.state_dict().items():
                torch.testing.assert_close(value, ordinary_packets[i].model.state_dict()[name], rtol=0, atol=0)
        next_uploads = {}
        for i, packet in next_packets.items():
            local = deepcopy(packet.model)
            local.classifier.bias[i].add_(i / 32)
            next_uploads[i] = Upload(local, i)
        with (patch.object(ot_align, "_solve", wraps=ot_align._solve) as solve,
              patch.object(server_module, "_warmup_embedding_panel", wraps=server_module._warmup_embedding_panel) as panel):
            next_result = current.finish_round(2, next_packets, next_uploads)
        solve.assert_not_called()
        panel.assert_not_called()
        self.assertEqual(next_result["emd_solves"], 0)
        self.assertEqual(next_result["strategy"], "cache_only")
        self.assertEqual(next_result, ordinary.finish_round(2, ordinary_packets, next_uploads))
        for i, record in next_result["clients"].items():
            self.assertIs(current.clients[i].cache, old_caches[i])
            self.assertEqual(current.clients[i].costs, (*old_history[i], record["cost"]))
            self.assertNotIn("embedding_diagnostic", record)
        for label, model in current.models.items():
            for name, value in model.state_dict().items():
                torch.testing.assert_close(value, ordinary.models[label].state_dict()[name], rtol=0, atol=0)

    @torch.no_grad()
    def test_zero_head_residual_stays_zero_and_uses_full_classifier_dimensions(self):
        reference = CIFAR10CNN(groupnorm=True)
        server = ClusFLOTServer(reference, {1: 0.75}, clusters=1, embedding_classifier_only=True)
        packet = server.dispatch(1, 1)
        with patch.object(server_module, "_cosine_clusters", wraps=server_module._cosine_clusters) as cluster:
            result = server.finish_round(1, {1: packet}, {1: Upload(deepcopy(packet.model), 1)})
        vector = cluster.call_args.args[0][0]
        self.assertEqual(vector.numel(), 2570)
        self.assertEqual(vector.dtype, torch.float64)
        self.assertEqual(torch.count_nonzero(vector).item(), 0)
        self.assertEqual(result["clients"][1]["embedding_diagnostic"]["selected_dimensions"], 2570)

    def test_server_and_factory_reject_incompatible_modes(self):
        rates = {1: 0.0, 2: 0.25, 3: 0.75}
        with self.assertRaisesRegex(ValueError, "GroupNorm vision"):
            ClusFLOTServer(CIFAR10CNN(width=4), rates, embedding_classifier_only=True)
        reference = CIFAR10CNN(width=4, groupnorm=True)
        for options in ({"warmup_rounds": 5}, {"width_centering": True}, {"layerwise_centering": True},
                        {"bias_rms_embedding": True}, {"embedding_panel": True}, {"embedding_c": True}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "other warm-up modes"):
                ClusFLOTServer(reference, rates, embedding_classifier_only=True, **options)
        for method in ("heterofl", "fedrolex", "mscfl", "subflot"):
            with self.subTest(method=method), self.assertRaisesRegex(ValueError, "requires ClusFLOT"):
                _server(method, reference, rates, clusflot_embedding_classifier_only=True)
        server, _ = _server("clusflot", reference, rates, clusflot_embedding_classifier_only=True)
        self.assertTrue(server.embedding_classifier_only)
        self.assertFalse(server.embedding_c)

    def test_cli_rejects_non_clusflot_non_gn_and_conflicting_flags(self):
        with TemporaryDirectory() as directory:
            archive = Path(directory) / "archive.tar.gz"
            archive.touch()
            base = ["run_cifar_bench.py", "--method", "clusflot", "--scenario", "label-static",
                    "--archive", str(archive), "--embedding-classifier-only"]
            for extras in ([], ["--groupnorm", "--method", "heterofl"], ["--groupnorm", "--warmup-rounds", "5"],
                           *(["--groupnorm", flag] for flag in ("--embedding-c", "--embedding-panel",
                                                               "--width-centering", "--layerwise-centering",
                                                               "--bias-rms-embedding"))):
                with (self.subTest(extras=extras), patch("sys.argv", base + extras),
                      patch("sys.stderr", new_callable=StringIO), self.assertRaises(SystemExit) as exit_error):
                    run_cifar_bench._args()
                self.assertEqual(exit_error.exception.code, 2)
            with patch("sys.argv", base + ["--groupnorm"]):
                args = run_cifar_bench._args()
            self.assertTrue(args.embedding_classifier_only)
            self.assertFalse(args.embedding_c)

    def test_run_config_records_ablation_without_changing_c_baseline(self):
        with TemporaryDirectory() as directory:
            archive = Path(directory) / "archive.tar.gz"
            archive.touch()
            clients = {i: Mock() for i in range(1, 31)}
            configs = {}
            for flag in ("--embedding-c", "--embedding-classifier-only"):
                argv = ["run_cifar_bench.py", "--method", "clusflot", "--scenario", "label-static",
                        "--archive", str(archive), "--device", "cpu", "--groupnorm", "--alpha", "0.7", flag]
                with (patch("sys.argv", argv),
                      patch.object(run_cifar_bench, "load_cifar10_clients", return_value=(clients, {
                          "partition": "label", "assignment_sha256": "fixture"})),
                      patch.object(run_cifar_bench, "_run") as run):
                    run_cifar_bench.main()
                configs[flag] = run.call_args.args[5]["method_settings"]
                self.assertEqual(run.call_args.args[0].embedding_classifier_only, flag == "--embedding-classifier-only")
            baseline = configs["--embedding-c"]
            self.assertEqual(baseline, {
                "clusters": 3, "alpha": 0.7, "alpha_reset": 0.9, "sar_lambda": 1.0,
                "cache_period": 5, "window": 5, "kappa": 2.0,
                "ot_projection_dtype": "float32", "emd_cost_dtype": "float64", "anchor_projection_layers": 2,
                "warmup_embedding": "round1_embedding_c", "warmup_initialization": "prefix_slice",
                "warmup_linkage": "ward", "downlink_projection": "hard_injective", "uplink_projection": "sparse_scatter",
                "aggregation": "sample_weighted_matched_coordinates", "channel_assignment": "linear_sum_assignment_on_ot_mass",
                "embedding_c": True, "warmup_rounds": 1,
                "warmup_embedding_definition": "unit_rho_centered_conv_plus_unit_global_centered_full_ot_classifier",
                "warmup_head_projection": "sparse_ot_same_plan_upload_minus_dispatch",
                "warmup_head_reference": "shared_model_before_round_aggregation", "warmup_embedding_dtype": "float64",
                "warmup_diagnostic_rounds": [1], "warmup_diagnostic_ot": "reuse_round_one_aggregation_alignment",
                "warmup_cluster_initialization": "per_cluster_sparse_ota",
            })
            expected = dict(baseline, embedding_c=False, embedding_classifier_only=True,
                            warmup_embedding="round1_embedding_classifier_only",
                            warmup_embedding_definition="unit_global_centered_full_ot_classifier",
                            warmup_embedding_ablation="remove_only_embedding_c_conv_branch",
                            warmup_embedding_selected_dimensions=2570)
            self.assertEqual(configs["--embedding-classifier-only"], expected)
