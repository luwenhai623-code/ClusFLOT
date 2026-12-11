from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import torch

from clusflot.core import ot_align, server as server_module
from clusflot.core.server import ClusFLOTServer, Upload
from clusflot.models.prunable_models import CIFAR10CNN


class RoundOneEmbeddingCTest(TestCase):
    @torch.no_grad()
    def test_round_one_matches_panel_c_and_aggregates_into_distinct_clusters(self):
        reference = CIFAR10CNN(width=4, groupnorm=True)
        rates = {1: 0.0, 2: 0.0, 3: 0.25, 4: 0.25, 5: 0.75, 6: 0.75}
        current = ClusFLOTServer(reference, rates, alpha=0.7, embedding_c=True)
        panel = ClusFLOTServer(reference, rates, alpha=0.7, warmup_rounds=5,
                               width_centering=True, embedding_panel=True)
        packets = {i: current.dispatch(1, i) for i in rates}
        panel_packets = {i: panel.dispatch(1, i) for i in rates}
        uploads = {}
        for i, packet in packets.items():
            for name, value in packet.model.state_dict().items():
                torch.testing.assert_close(value, panel_packets[i].model.state_dict()[name], rtol=0, atol=0)
            local = deepcopy(packet.model)
            local.features[0].bias[0].add_(i / 16)
            local.classifier.weight[i].add_(i / 16)
            local.classifier.bias[i].add_(i / 8)
            uploads[i] = Upload(local, i)

        cosine_clusters = server_module._cosine_clusters
        with patch.object(server_module, "_cosine_clusters", wraps=cosine_clusters) as cluster:
            panel_result = panel.finish_round(1, panel_packets, uploads)
        c_vectors = cluster.call_args_list[2].args[0]
        self.assertEqual(cluster.call_count, 3)
        self.assertEqual(set(panel.models), {0})
        with (patch.object(server_module, "_cosine_clusters", wraps=cosine_clusters) as cluster,
              patch.object(ot_align, "_solve", wraps=ot_align._solve) as solve):
            result = current.finish_round(1, packets, uploads)
        self.assertEqual(solve.call_count, 4 * len(rates))
        self.assertEqual(result["emd_solves"], solve.call_count)
        cluster.assert_called_once()
        self.assertTrue(cluster.call_args.kwargs["ward"])
        torch.testing.assert_close(torch.stack(cluster.call_args.args[0]), torch.stack(c_vectors), rtol=0, atol=0)

        for i, record in result["clients"].items():
            baseline = panel_result["clients"][i]["warmup_diagnostic"]
            actual = record["embedding_diagnostic"]
            for key in ("input_sha256", "raw_l2", "centered_l2", "cluster", "vector_dimensions"):
                self.assertEqual(actual[key], baseline[key])
            self.assertEqual(actual["cluster"], record["cluster"])
            self.assertEqual(actual["embedding"], "C")
            self.assertTrue(actual["applied"])
            self.assertFalse(record["migrated"] or record["triggered"])
            self.assertEqual(current.clients[i].costs, (record["cost"],))

        self.assertEqual(len(current.models), 3)
        for label, model in current.models.items():
            members = [i for i, state in current.clients.items() if state.cluster == label]
            self.assertTrue(members)
            samples = sum(uploads[i].samples for i in members)
            expected = sum(uploads[i].model.classifier.bias * uploads[i].samples for i in members) / samples
            torch.testing.assert_close(model.classifier.bias, expected)
            bias = reference.features[0].bias.clone()
            for channel in range(bias.numel()):
                values = [(uploads[i].model.features[0].bias[column], uploads[i].samples)
                          for i in members for column, selected in enumerate(current.clients[i].cache.selected[0])
                          if selected == channel]
                if values:
                    bias[channel] = sum(value * n for value, n in values) / sum(n for _, n in values)
            torch.testing.assert_close(model.features[0].bias, bias)

        with patch.object(server_module, "_project_model", wraps=server_module._project_model) as project:
            next_packets = {i: current.dispatch(2, i) for i in rates}
        self.assertEqual(project.call_count, len(rates))
        for i, call in zip(rates, project.call_args_list, strict=True):
            self.assertEqual(next_packets[i].cluster, current.clients[i].cluster)
            self.assertIs(call.args[0], current.models[next_packets[i].cluster])
            self.assertIs(call.args[2], current.clients[i].cache)
            self.assertEqual(call.kwargs["alpha"], 0.7)
            self.assertTrue(call.kwargs["hard_downlink"])

    def test_round_one_c_rejects_incompatible_models_and_warmup_settings(self):
        rates = {1: 0.0}
        with self.assertRaisesRegex(ValueError, "GroupNorm vision"):
            ClusFLOTServer(CIFAR10CNN(width=4), rates, clusters=1, embedding_c=True)
        reference = CIFAR10CNN(width=4, groupnorm=True)
        for options in ({"warmup_rounds": 5}, {"width_centering": True}, {"layerwise_centering": True},
                        {"bias_rms_embedding": True}, {"embedding_panel": True}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "other warm-up modes"):
                ClusFLOTServer(reference, rates, clusters=1, embedding_c=True, **options)
