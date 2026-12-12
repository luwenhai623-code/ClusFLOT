from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import torch
from torch.nn.functional import cross_entropy, normalize

from clusflot.core import ot_align, server as server_module
from clusflot.core.client import train_client
from clusflot.core.server import ClusFLOTServer, Upload
from clusflot.models.prunable_models import CIFAR10CNN, shared_model_state


class EmbeddingPanelTest(TestCase):
    def test_panel_builds_raw_head_centered_conv_and_a_unit_concatenation_from_identical_inputs(self):
        parts = [(torch.tensor(conv), torch.tensor(head)) for conv, head in (
            ([4.0, 0], [0.0, 4, 3]),
            ([0.0, 2], [2.0, 0, 0]),
            ([0.0, 0], [0.0, 0, 0]),
        )]
        rhos = [0.0, 0.0, 0.75]
        panels, diagnostics = server_module._warmup_embedding_panel(parts, rhos)
        expected_a = torch.tensor([[0, 4, 3], [2, 0, 0], [0, 0, 0]], dtype=torch.float64)
        expected_b = torch.tensor([[2, -1], [-2, 1], [0, 0]], dtype=torch.float64)
        centered_head = expected_a - expected_a.mean(0)
        expected_c = torch.cat((normalize(expected_b, dim=1), normalize(centered_head, dim=1)), dim=1)
        self.assertEqual(set(panels), {"A", "B", "C"})
        for label, target in (("A", expected_a), ("B", expected_b), ("C", expected_c)):
            actual = torch.stack(panels[label])
            self.assertEqual(actual.dtype, torch.float64)
            torch.testing.assert_close(actual, target, rtol=0, atol=1e-12)
        self.assertEqual(diagnostics[0]["raw_l2"], [4.0, 5.0])
        self.assertEqual(diagnostics[0]["vector_dimensions"], {"A": 3, "B": 2, "C": 5})
        self.assertAlmostEqual(diagnostics[0]["conv_group_centered_mean_l2"], 0.0)
        self.assertAlmostEqual(diagnostics[0]["head_global_centered_mean_l2"], 0.0)
        self.assertAlmostEqual(diagnostics[0]["c_unit_l2"][0], 1.0)
        self.assertAlmostEqual(diagnostics[2]["c_unit_l2"][0], 0.0)
        self.assertRegex(diagnostics[0]["input_sha256"], r"^[0-9a-f]{64}$")
        clones = [(a.clone(), b.clone()) for a, b in parts]
        _, copy_diagnostics = server_module._warmup_embedding_panel(clones, rhos)
        self.assertEqual([d["input_sha256"] for d in diagnostics],
                         [d["input_sha256"] for d in copy_diagnostics])
        for (_, head), expected in zip(parts, expected_a, strict=True):
            torch.testing.assert_close(head.double(), expected)

    @torch.no_grad()
    def test_panel_applies_only_c_after_five_shared_rounds_with_exact_diagnostic_emd(self):
        reference = CIFAR10CNN(width=4, groupnorm=True)
        rates = {1: 0.0, 2: 0.25, 3: 0.75, 4: 0.75}
        options = dict(clusters=2, alpha=0.7, warmup_rounds=5, width_centering=True)
        server = ClusFLOTServer(reference, rates, embedding_panel=True, **options)
        ordinary = ClusFLOTServer(reference, rates, **options)
        labels = (
            [0, 0, 1, 1], [0, 1, 0, 1], [0, 1, 1, 0],
            [0, 0, 1, 1], [0, 1, 0, 1], [1, 0, 0, 1],
        )
        for round_id in range(1, 6):
            packets = {i: server.dispatch(round_id, i) for i in rates}
            ordinary_packets = {i: ordinary.dispatch(round_id, i) for i in rates}
            uploads = {}
            for i, packet in packets.items():
                paired = shared_model_state(ordinary_packets[i].model)
                for name, value in shared_model_state(packet.model).items():
                    torch.testing.assert_close(value, paired[name], rtol=0, atol=0)
                local = deepcopy(packet.model)
                local.features[0].bias[0].add_(i)
                local.classifier.weight.add_(i / 16)
                local.classifier.bias[i].add_(round_id / 16)
                uploads[i] = Upload(local, i)

            final = round_id == 5
            diagnose = round_id in (1, 5)
            round_labels = labels[-3:] if final else labels[:3]
            with (patch.object(server_module, "_cosine_clusters", side_effect=round_labels) as cluster,
                  patch.object(ot_align, "_solve", wraps=ot_align._solve) as solve):
                result = server.finish_round(round_id, packets, uploads)
            expected_solves = {1: 16, 5: 32}.get(round_id, 0)
            self.assertEqual(solve.call_count, expected_solves)
            self.assertEqual(result["emd_solves"], expected_solves)
            self.assertEqual(cluster.call_count, 3 if diagnose else 0)
            if diagnose:
                self.assertTrue(all(call.kwargs["ward"] for call in cluster.call_args_list))
            for i, record in result["clients"].items():
                self.assertTrue(record["warmup_phase"])
                self.assertEqual(record["cluster"], round_labels[2][i - 1] if final else 0)
                self.assertFalse(record["triggered"] or record["migrated"])
                self.assertEqual(record["warmup_diagnostic"] is not None, diagnose)
                self.assertEqual(record["warmup_diagnostic_emd_solves"], 4 if diagnose else 0)
                self.assertEqual(record["warmup_transition_emd_solves"], 4 if final else 0)
                if diagnose:
                    diagnostic = record["warmup_diagnostic"]
                    self.assertEqual(diagnostic["panel_clusters"],
                                     {name: row[i - 1] for name, row in zip("ABC", round_labels, strict=True)})
                    self.assertEqual(diagnostic["cluster"], round_labels[2][i - 1])
                    self.assertEqual(diagnostic["applied"], final)
                    self.assertEqual(diagnostic["applied_panel"], "C" if final else None)

            ordinary.finish_round(round_id, ordinary_packets, uploads)
            same_shared = shared_model_state(ordinary.models[0])
            for model in server.models.values():
                for name, value in shared_model_state(model).items():
                    torch.testing.assert_close(value, same_shared[name], rtol=0, atol=0)

    def test_conv_gradient_snapshot_matches_first_ce_backward_and_leaves_training_bitwise_equal(self):
        torch.manual_seed(12)
        model = CIFAR10CNN(width=4, groupnorm=True)
        images = torch.rand(3, 3, 32, 32)
        labels = torch.tensor([0, 1, 5])
        options = dict(local_epochs=2, batch_size=len(labels), lr=0.01, seed=42, sar_lambda=0.4)
        ordinary, no_telemetry = train_client(model, (images, labels), "cpu", 0.5, 3, **options)
        monitored, metrics = train_client(model, (images, labels), "cpu", 0.5, 3,
                                          conv1_gradient_prefix=2, **options)
        gradient_metrics = metrics.pop("conv1_gradients")
        self.assertEqual(metrics, no_telemetry)
        for name, value in ordinary.state_dict().items():
            torch.testing.assert_close(monitored.state_dict()[name], value, rtol=0, atol=0)

        manual = deepcopy(model).train()
        cross_entropy(manual(images), labels).backward()
        first = manual.features[0]
        prefix = torch.cat((first.weight.grad[:2].flatten(), first.bias.grad[:2]))
        self.assertEqual(gradient_metrics["prefix_channels"], 2)
        self.assertEqual(gradient_metrics["parameter_elements"], prefix.numel())
        self.assertAlmostEqual(gradient_metrics["first_step_l2"], prefix.norm().item(), places=6)
        self.assertEqual(gradient_metrics["steps"], 2)
        self.assertGreaterEqual(gradient_metrics["rms_step_l2"] + 1e-7, gradient_metrics["mean_step_l2"])
        self.assertEqual(gradient_metrics["scope"], "loss_gradient_before_optimizer_step")
        self.assertTrue(gradient_metrics["first_step_ce_equivalent"])
