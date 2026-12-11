from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import torch

from clusflot.core import ot_align
from clusflot.core import server as server_module
from clusflot.core.server import ClusFLOTServer, Upload
from clusflot.models.prunable_models import CIFAR10CNN


class BiasRMSWarmupTest(TestCase):
    def test_raw_bias_and_width_centered_conv_match_the_exact_rms_formula(self):
        parts = [(torch.tensor(conv), torch.tensor(bias)) for conv, bias in (
            ([4.0, 0], [10.0, 0]),
            ([2.0, 0], [0.0, 2]),
            ([0.0, 2], [0.0, 8]),
            ([0.0, 8], [10.0, 0]),
            ([0.0, 8], [0.0, -2]),
            ([5.0, 3], [0.0, 0]),
            ([5.0, 3], [1.0, 1]),
            ([7.0, -2], [0.0, 4]),
        )]
        rhos = [0.0, 0.0, 0.25, 0.25, 0.25, 0.5, 0.5, 0.75]
        centered = torch.tensor([[1, 0], [-1, 0], [0, -4], [0, 2], [0, 2],
                                 [0, 0], [0, 0], [0, 0]], dtype=torch.float64)
        raw_bias = torch.stack([bias for _, bias in parts]).double()
        for count in (5, 8):
            with self.subTest(client_count=count):
                vectors, diagnostics = server_module._bias_rms_embeddings(parts[:count], rhos[:count])
                actual = torch.stack(vectors)
                self.assertEqual(actual.dtype, torch.float64)
                expected_conv = centered[:count].clone()
                radius = (26 / count)**0.5
                expected_conv[:2] *= radius
                expected_conv[2:5] *= radius / 8**0.5
                expected_bias = raw_bias[:count] - raw_bias[:count].mean(dim=0)
                torch.testing.assert_close(actual, torch.cat((expected_conv, expected_bias), dim=1),
                                           rtol=0.0, atol=1e-12)
                for group in (actual[:2, :2], actual[2:5, :2]):
                    torch.testing.assert_close(group.mean(dim=0), torch.zeros(2, dtype=torch.float64))
                    self.assertAlmostEqual(float(group.square().sum(1).mean().sqrt()), radius)
                self.assertAlmostEqual(float(actual[:, :2].square().sum()), 26 * 5 / count)
                for i, diagnostic in enumerate(diagnostics):
                    self.assertAlmostEqual(diagnostic["conv_rms_all"], radius)
                    self.assertAlmostEqual(diagnostic["conv_group_residual_mean_l2"], 0.0)
                    self.assertAlmostEqual(diagnostic["bias_global_residual_mean_l2"], 0.0)
                    self.assertAlmostEqual(diagnostic["conv_energy_before"], 26.0)
                    self.assertAlmostEqual(diagnostic["conv_energy_after"], 26 * 5 / count)
                    self.assertEqual(diagnostic["conv_zero_rms"], i >= 5)
                    self.assertAlmostEqual(diagnostic["conv_rms_after"], radius if i < 5 else 0.0)
                    if i >= 5:
                        self.assertEqual(diagnostic["conv_rms_scale"], 0.0)
                self.assertTrue(all(torch.isfinite(vector).all() for vector in vectors))
                if count == 8:
                    # The identical-width group and the singleton both have zero conv residual.
                    torch.testing.assert_close(actual[5:, :2], torch.zeros(3, 2, dtype=torch.float64))
                    self.assertEqual(diagnostics[7]["rho_group_size"], 1)

        zeros, zero_diagnostics = server_module._bias_rms_embeddings(
            [(torch.ones(2), torch.ones(3))] * 2, [0.0, 0.25],
        )
        torch.testing.assert_close(torch.stack(zeros), torch.zeros(2, 5, dtype=torch.float64))
        self.assertEqual(zero_diagnostics[0]["layer_energy_fraction"], [0.0, 0.0])

    @torch.no_grad()
    def test_bias_diagnostics_do_not_solve_ot_and_r5_handoff_still_does(self):
        reference = CIFAR10CNN(width=4)
        rates = {1: 0.0, 2: 0.25, 3: 0.75, 4: 0.75}
        server = ClusFLOTServer(reference, rates, clusters=2, alpha=0.7, warmup_rounds=5,
                               width_centering=True, bias_rms_embedding=True)
        assignments = ([1, 0, 1, 0], [0, 1, 0, 1])
        diagnostic = []
        embedding = server_module._bias_rms_embeddings

        def capture_parts(parts, rhos):
            diagnostic.append((parts, rhos))
            return embedding(parts, rhos)

        with (patch.object(server_module, "_cosine_clusters", side_effect=assignments) as cluster,
              patch.object(server_module, "_bias_rms_embeddings", side_effect=capture_parts),
              patch.object(server_module, "ot_align_upload", wraps=ot_align.ot_align_upload) as align):
            for round_id in range(1, 6):
                packets = {i: server.dispatch(round_id, i) for i in rates}
                uploads = {}
                for i, packet in packets.items():
                    local = deepcopy(packet.model)
                    local.features[0].bias[0].add_(i)
                    local.features[0].bias[1:].add_(50)
                    local.classifier.weight.add_(10 * i)
                    local.classifier.bias[i].add_(round_id / 4)
                    uploads[i] = Upload(local, i)

                with patch.object(ot_align, "_solve", wraps=ot_align._solve) as emd:
                    feedback = server.finish_round(round_id, packets, uploads)
                final = round_id == 5
                self.assertEqual(emd.call_count, 16 if final else 0)
                self.assertEqual(align.call_count, 4 if final else 0)
                self.assertEqual(feedback["emd_solves"], 16 if final else 0)
                self.assertEqual(set(server.models), {0, 1} if final else {0})
                for i, event in feedback["clients"].items():
                    self.assertTrue(event["warmup_phase"])
                    self.assertFalse(event["triggered"] or event["migrated"])
                    self.assertEqual(event["cluster"], assignments[1][i - 1] if final else 0)
                    self.assertEqual(event["warmup_diagnostic"] is not None, round_id in (1, 5))
                    self.assertEqual(event["warmup_diagnostic_emd_solves"], 0)
                    self.assertEqual(event["warmup_transition_emd_solves"], 4 if final else 0)
                    if round_id in (1, 5):
                        self.assertEqual(event["warmup_diagnostic"]["conv_prefix_width"], 1)
                        self.assertEqual(event["warmup_diagnostic"]["bias_dimensions"], 10)
                    if not final:
                        self.assertIsNone(server.clients[i].cache)
                if round_id not in (1, 5):
                    continue

                parts, recorded_rhos = diagnostic[-1]
                self.assertEqual(recorded_rhos, list(rates.values()))
                for i, (conv, bias) in zip(rates, parts, strict=True):
                    local, anchor = uploads[i].model, packets[i].warmup_anchor
                    expected_conv = torch.cat(((local.features[0].weight[:1] - anchor.features[0].weight[:1]).flatten(),
                                               local.features[0].bias[:1] - anchor.features[0].bias[:1]))
                    torch.testing.assert_close(conv, expected_conv)
                    torch.testing.assert_close(bias, local.classifier.bias - anchor.classifier.bias)

        self.assertEqual(len(diagnostic), 2)
        self.assertTrue(all(call.kwargs.get("ward") for call in cluster.call_args_list))
        for i, state in server.clients.items():
            target = server.models[state.cluster]
            align.assert_any_call(uploads[i].model, target, sparse=True)
            self.assertEqual(state.costs, ())
            self.assertIsNotNone(state.cache)
            with patch.object(server_module, "_project_model", wraps=ot_align._project_model) as projector:
                server.dispatch(6, i)
            projector.assert_called_once_with(target, uploads[i].model, state.cache,
                                              downlink=True, alpha=0.7, hard_downlink=True)

    def test_bias_rms_requires_width_centering_and_excludes_layerwise_mode(self):
        reference = CIFAR10CNN(width=4)
        for flags in ({}, {"width_centering": True, "layerwise_centering": True}):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                ClusFLOTServer(reference, {1: 0.0}, clusters=1, bias_rms_embedding=True, **flags)
