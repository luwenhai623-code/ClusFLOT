from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import torch

from clusflot.core import ot_align
from clusflot.core import server as server_module
from clusflot.core.server import ClusFLOTServer, Upload
from clusflot.models.prunable_models import CIFAR10CNN, build_submodel, retained_channel_widths, shared_model_state


class LayerwiseWarmupTest(TestCase):
    def test_unit_vectors_are_centered_in_their_layer_groups_without_a_second_normalization(self):
        parts = [(torch.tensor(conv), torch.tensor(head)) for conv, head in (
            ([6.0, 0], [10.0, 0]),
            ([0.0, 2], [20.0, 0]),
            ([3.0, 4], [0.0, 9]),
            ([0.0, 0], [0.0, 0]),
        )]
        vectors, diagnostics = server_module._layerwise_centered_embeddings(parts, [0.0, 0.0, 0.25, 0.75])
        expected = torch.tensor([
            [0.5, -0.5, 0.5, -0.25],
            [-0.5, 0.5, 0.5, -0.25],
            [0.6, 0.8, -0.5, 0.75],
            [0.0, 0.0, -0.5, -0.25],
        ])
        torch.testing.assert_close(torch.stack(vectors), expected)
        self.assertEqual(diagnostics[0]["raw_l2"], [6.0, 10.0])
        self.assertEqual(diagnostics[0]["unit_l2"], [1.0, 1.0])
        self.assertEqual(diagnostics[0]["rho_group_size"], 2)
        self.assertTrue(diagnostics[0]["conv_group_centering_applied"])
        self.assertAlmostEqual(diagnostics[0]["residual_l2"][0], 2**-0.5)
        self.assertAlmostEqual(diagnostics[0]["residual_l2"][1], 5**0.5 / 4)
        self.assertAlmostEqual(diagnostics[0]["conv_group_residual_mean_l2"], 0.0)
        self.assertAlmostEqual(diagnostics[0]["head_global_residual_mean_l2"], 0.0)
        torch.testing.assert_close(torch.tensor(diagnostics[0]["layer_energy_fraction"]),
                                   torch.tensor([8 / 15, 7 / 15]))
        self.assertEqual(diagnostics[2]["rho_group_size"], 1)
        self.assertFalse(diagnostics[2]["conv_group_centering_applied"])
        self.assertEqual(diagnostics[3]["unit_l2"], [0.0, 0.0])

        zeros, empty_energy = server_module._layerwise_centered_embeddings(
            [(torch.zeros(2), torch.zeros(3))] * 2, [0.0, 0.0],
        )
        torch.testing.assert_close(torch.stack(zeros), torch.zeros(2, 5))
        self.assertEqual(empty_energy[0]["layer_energy_fraction"], [0.0, 0.0])

    @torch.no_grad()
    def test_diagnostics_align_head_in_shared_coordinates_with_separate_r5_handoff(self):
        reference = CIFAR10CNN(width=4)
        rates = {1: 0.0, 2: 0.25, 3: 0.75, 4: 0.75}
        server = ClusFLOTServer(reference, rates, clusters=2, alpha=0.7, warmup_rounds=5,
                               width_centering=True, layerwise_centering=True)
        prefixes = {
            i: tuple(torch.arange(n) for n in retained_channel_widths(reference, rho))
            for i, rho in rates.items()
        }
        assignments = ([1, 0, 1, 0], [0, 1, 0, 1])
        history = {}
        diagnostic_inputs = []
        alignments = []

        def track_alignment(model, canonical, *args, **options):
            result = ot_align.ot_align_upload(model, canonical, *args, **options)
            alignments.append((model, canonical, args, options, result[1]))
            return result

        def record_parts(parts, rhos):
            diagnostic_inputs.append((parts, rhos))
            return embedding(parts, rhos)

        embedding = server_module._layerwise_centered_embeddings
        with (patch.object(server_module, "_cosine_clusters", side_effect=assignments) as cluster,
              patch.object(server_module, "_layerwise_centered_embeddings", side_effect=record_parts),
              patch.object(server_module, "ot_align_upload", side_effect=track_alignment)):
            for round_id in range(1, 6):
                shared = server.models[0]
                dispatches = {i: server.dispatch(round_id, i) for i in rates}
                uploads = {}
                for i, packet in dispatches.items():
                    prefix = build_submodel(shared, rates[i], channel_indices=prefixes[i])
                    expected_state = shared_model_state(prefix)
                    for name, value in shared_model_state(packet.model).items():
                        expected = expected_state[name]
                        if history:
                            expected = 0.7 * expected + 0.3 * shared_model_state(history[i])[name]
                        torch.testing.assert_close(value, expected)
                    local = deepcopy(packet.model)
                    local.features[0].bias[0].add_(i)
                    local.classifier.weight.add_(i / 16)
                    local.classifier.bias[0].add_(round_id / 16)
                    uploads[i] = Upload(local, i)

                alignments.clear()
                with patch.object(ot_align, "_solve", wraps=ot_align._solve) as solve:
                    result = server.finish_round(round_id, dispatches, uploads)
                expected_solves = {1: 16, 5: 32}.get(round_id, 0)
                self.assertEqual(solve.call_count, expected_solves)
                self.assertEqual(result["emd_solves"], expected_solves)
                history = {i: entry.model for i, entry in uploads.items()}
                self.assertEqual(set(server.models), {0, 1} if round_id == 5 else {0})
                for i, record in result["clients"].items():
                    self.assertTrue(record["warmup_phase"])
                    self.assertFalse(record["triggered"] or record["migrated"])
                    self.assertEqual(record["cluster"], assignments[1][i - 1] if round_id == 5 else 0)
                    self.assertEqual(server.clients[i].costs, ())
                    self.assertEqual(record["warmup_diagnostic"] is not None, round_id in (1, 5))
                if round_id not in (1, 5):
                    self.assertEqual(alignments, [])
                    continue

                vectors, rhos = diagnostic_inputs[-1]
                self.assertEqual(rhos, list(rates.values()))
                diagnostic_calls = {id(model): (args, options, cache)
                                    for model, ref, args, options, cache in alignments if ref is shared}
                self.assertEqual(len(diagnostic_calls), len(rates))
                for i, (conv, head) in zip(rates, vectors, strict=True):
                    local, anchor = history[i], dispatches[i].warmup_anchor
                    args, options, cache = diagnostic_calls[id(local)]
                    self.assertEqual(args, ())
                    self.assertEqual(options, {"sparse": True})
                    raw_conv = torch.cat(((local.features[0].weight[:1] - anchor.features[0].weight[:1]).flatten(),
                                          local.features[0].bias[:1] - anchor.features[0].bias[:1]))
                    raw_head = torch.zeros_like(shared.classifier.weight)
                    raw_head[:, cache.selected[-1]] = local.classifier.weight - anchor.classifier.weight
                    torch.testing.assert_close(conv, raw_conv)
                    torch.testing.assert_close(head, torch.cat((raw_head.flatten(),
                                                                  local.classifier.bias - anchor.classifier.bias)))
                    if round_id == 1:
                        self.assertIsNone(server.clients[i].cache)

        self.assertEqual(len(diagnostic_inputs), 2)
        self.assertTrue(all(call.kwargs.get("ward") for call in cluster.call_args_list))
        for i, state in server.clients.items():
            correct_ref = server.models[state.cluster]
            handoff = [entry for entry in alignments if entry[0] is history[i] and entry[1] is correct_ref]
            self.assertEqual(len(handoff), 1)
            self.assertIs(state.cache, handoff[0][-1])
            self.assertIsNot(state.cache, diagnostic_calls[id(history[i])][-1])
            with patch.object(server_module, "_project_model", wraps=ot_align._project_model) as projector:
                server.dispatch(6, i)
            projector.assert_called_once_with(correct_ref, history[i], state.cache,
                                              downlink=True, alpha=0.7, hard_downlink=True)
