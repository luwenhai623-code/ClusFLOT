from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import torch
from torch.nn.functional import normalize

from clusflot.core.ot_align import _project_model, ot_align_upload
from clusflot.core.server import ClusFLOTServer, Upload, _width_centered_embeddings
from clusflot.models.prunable_models import CIFAR10CNN, build_submodel, retained_channel_widths, shared_model_state


class VisualWarmupTest(TestCase):
    def test_centering_uses_raw_per_width_layer_means_and_skips_singletons(self):
        parts = [(torch.tensor(a), torch.tensor(b)) for a, b in (
            ([6.0, 0], [0.0, 8]),
            ([0.0, 2], [2.0, 0]),
            ([0.0, 0], [0.0, 0]),
            ([3.0, 4], [0.0, 0]),
            ([1.0, 2], [3.0, 4]),
            ([1.0, 2], [3.0, 4]),
        )]
        vectors, diagnostics = _width_centered_embeddings(parts, [0.0, 0.0, 0.0, 0.25, 0.5, 0.5])
        expected = torch.cat((
            normalize(torch.tensor([4.0, -2 / 3]), dim=0),
            normalize(torch.tensor([-2 / 3, 16 / 3]), dim=0),
        ))
        torch.testing.assert_close(vectors[0], expected)
        self.assertEqual(diagnostics[0]["rho_group_size"], 3)
        self.assertTrue(diagnostics[0]["centering_applied"])
        self.assertEqual(diagnostics[0]["raw_l2"], [6.0, 8.0])
        for norm in diagnostics[0]["normalized_l2"]:
            self.assertAlmostEqual(norm, 1.0, places=6)
        self.assertLess(max(diagnostics[0]["group_centered_mean_l2"]), 1e-6)
        self.assertGreater(min(diagnostics[0]["group_normalized_mean_l2"]), 0.1)

        self.assertFalse(diagnostics[3]["centering_applied"])
        torch.testing.assert_close(vectors[3], torch.tensor([0.6, 0.8, 0.0, 0.0]))
        for i in (4, 5):
            self.assertTrue(diagnostics[i]["centering_applied"])
            self.assertEqual(diagnostics[i]["normalized_l2"], [0.0, 0.0])
            torch.testing.assert_close(vectors[i], torch.zeros(4))

        vectors_without_centering, uncentered = _width_centered_embeddings(
            parts, [0.0, 0.0, 0.0, 0.25, 0.5, 0.5], center=False,
        )
        self.assertFalse(uncentered[0]["centering_applied"])
        torch.testing.assert_close(vectors_without_centering[0], torch.tensor([1.0, 0.0, 0.0, 1.0]))

    @torch.no_grad()
    def test_five_canonical_rounds_share_one_aggregate_before_split_and_seed_r6_caches(self):
        reference = CIFAR10CNN(width=4, local_batchnorm=True)
        rates = {1: 0.0, 2: 0.25, 3: 0.75, 4: 0.75}
        server = ClusFLOTServer(reference, rates, clusters=2, alpha=0.7, warmup_rounds=5, width_centering=True)
        prefixes = {
            i: tuple(torch.arange(n) for n in retained_channel_widths(reference, rho))
            for i, rho in rates.items()
        }
        diagnostic_labels = ([1, 0, 1, 0], [0, 1, 0, 1])
        history = {}
        alignments = []

        def record_alignment(model, canonical, **options):
            result = ot_align_upload(model, canonical, **options)
            alignments.append((model, canonical, options, result[1]))
            return result

        with (patch("clusflot.core.server._cosine_clusters", side_effect=diagnostic_labels) as cluster,
              patch("clusflot.core.server.ot_align_upload", side_effect=record_alignment)):
            for round_id in range(1, 6):
                current = server.models[0]
                dispatches = {i: server.dispatch(round_id, i) for i in rates}
                uploads = {}
                for i, packet in dispatches.items():
                    self.assertEqual(packet.cluster, 0)
                    self.assertEqual(packet.alpha, 0.7)
                    global_prefix = build_submodel(current, rates[i], channel_indices=prefixes[i])
                    for name, weight in shared_model_state(packet.model).items():
                        expected = shared_model_state(global_prefix)[name]
                        if history:
                            expected = 0.7 * expected + 0.3 * shared_model_state(history[i])[name]
                        torch.testing.assert_close(weight, expected)
                    if history:
                        torch.testing.assert_close(packet.model.local_norms[0].running_mean,
                                                   history[i].local_norms[0].running_mean)
                    local = deepcopy(packet.model)
                    local.features[0].bias.add_(i)
                    local.classifier.bias[0].add_(i / 10)
                    local.local_norms[0].running_mean.fill_(10 * i + round_id)
                    uploads[i] = Upload(local, i)

                expected_bias = []
                for channel in range(current.features[0].out_channels):
                    present = [i for i in rates if channel < prefixes[i][0].numel()]
                    expected_bias.append(sum(i * uploads[i].model.features[0].bias[channel] for i in present) / sum(present))
                result = server.finish_round(round_id, dispatches, uploads)
                history = {i: upload.model for i, upload in uploads.items()}
                self.assertEqual(result["emd_solves"], 16 if round_id == 5 else 0)
                self.assertEqual(len(alignments), 4 if round_id == 5 else 0)
                self.assertEqual(set(server.models), {0, 1} if round_id == 5 else {0})
                for model in server.models.values():
                    torch.testing.assert_close(model.features[0].bias, torch.stack(expected_bias))
                for i, event in result["clients"].items():
                    self.assertTrue(event["warmup_phase"])
                    self.assertFalse(event["triggered"] or event["migrated"])
                    self.assertEqual(event["source_cluster"], 0)
                    self.assertEqual(server.clients[i].costs, ())
                    self.assertEqual(event["cluster"], diagnostic_labels[1][i - 1] if round_id == 5 else 0)
                    diag = event["warmup_diagnostic"]
                    if round_id in (1, 5):
                        self.assertEqual(diag["prefix_widths"], [1, 8])
                        self.assertEqual(diag["cluster"], diagnostic_labels[round_id == 5][i - 1])
                        self.assertEqual(diag["applied"], round_id == 5)
                    else:
                        self.assertIsNone(diag)
                        self.assertIsNone(server.clients[i].cache)

        self.assertEqual(cluster.call_count, 2)
        self.assertTrue(all(call.kwargs["ward"] for call in cluster.call_args_list))
        self.assertIsNot(server.models[0], server.models[1])
        for first, second in zip(server.models[0].parameters(), server.models[1].parameters(), strict=True):
            self.assertNotEqual(first.data_ptr(), second.data_ptr())
            torch.testing.assert_close(first, second, rtol=0.0, atol=0.0)
        for i, (upload, canonical, options, cache) in enumerate(alignments, start=1):
            state = server.clients[i]
            self.assertIs(upload, history[i])
            self.assertIs(canonical, server.models[state.cluster])
            self.assertEqual(options, {"sparse": True})
            self.assertIs(state.cache, cache)
            with patch("clusflot.core.server._project_model", wraps=_project_model) as project:
                packet = server.dispatch(6, i)
            self.assertEqual(packet.cluster, state.cluster)
            project.assert_called_once_with(canonical, upload, cache, downlink=True, alpha=0.7, hard_downlink=True)
