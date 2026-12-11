from copy import deepcopy
from dataclasses import replace
import unittest
from unittest.mock import patch

import torch

from clusflot.core.ot_align import _project_model, ot_align_upload
from clusflot.core.server import ClusFLOTServer, Upload, _cosine_clusters, _layer_cosine
from clusflot.models.prunable_models import CIFAR10CNN, HARCNN


class FederatedServerTest(unittest.TestCase):
    def test_cached_rounds_do_not_solve_again(self):
        torch.manual_seed(0)
        server = ClusFLOTServer(HARCNN(width=4), {1: 0.0, 2: 0.0}, clusters=2)
        for round_id in range(1, 6):
            packets = {i: server.dispatch(round_id, i) for i in server.clients}
            uploads = {i: Upload(packet.model, 2) for i, packet in packets.items()}
            row = server.finish_round(round_id, packets, uploads)
            self.assertEqual(row["emd_solves"], 4 if round_id == 1 else 0)
            self.assertFalse(any(event["triggered"] for event in row["clients"].values()))

    def test_relative_noise_floor_and_reset_without_migration(self):
        server = ClusFLOTServer(HARCNN(width=4), {1: 0.0}, clusters=1)
        first = server.dispatch(1, 1)
        server.finish_round(1, {1: first}, {1: Upload(first.model, 2)})

        def finish_at_score(round_id, score):
            packet = server.dispatch(round_id, 1)
            # A full baseline also lets the test isolate the explicit cooldown guard.
            server.clients[1] = replace(server.clients[1], costs=(1.0,) * 5)

            def align_with_score(local, reference, cache=None):
                aligned, plan, _ = ot_align_upload(local, reference, cache)
                return aligned, plan, 2.0 * score - 1.0

            with patch("clusflot.core.server.ot_align_upload", side_effect=align_with_score):
                result = server.finish_round(round_id, {1: packet}, {1: Upload(packet.model, 2)})
            return result["clients"][1]

        below_floor = finish_at_score(2, 1.10)
        self.assertAlmostEqual(below_floor["threshold"], 1.16)
        self.assertFalse(below_floor["triggered"])
        reset = finish_at_score(3, 1.20)
        self.assertTrue(reset["triggered"])
        self.assertFalse(reset["migrated"])
        self.assertIsNone(reset["migration_reason"])
        self.assertEqual(server.clients[1].costs, ())
        for age in range(3):
            cooling = finish_at_score(4 + age, 1.20)
            self.assertFalse(cooling["triggered"])
            self.assertEqual(cooling["migration_age"], age)
            self.assertEqual(cooling["dispatch_alpha"], 0.9 if age == 0 else 0.5)
        self.assertTrue(finish_at_score(7, 1.20)["triggered"])

    def test_layer_cosine_gives_equal_weight_to_unequal_layers(self):
        update = (torch.tensor([100.0, 0.0]), torch.tensor([0.1, 0.0]))
        cluster = (torch.tensor([-100.0, 0.0]), torch.tensor([0.1, 0.0]))
        self.assertAlmostEqual(_layer_cosine(update, cluster), 0.0)

    def test_local_bn_ward_warmup_normalizes_each_layer(self):
        reference = CIFAR10CNN(width=4, local_batchnorm=True)
        rates = dict.fromkeys(range(1, 5), 0.0)
        server = ClusFLOTServer(reference, rates, clusters=2)
        packets = {client: server.dispatch(1, client) for client in rates}
        uploads = {}
        with torch.no_grad():
            for client, packet in packets.items():
                local = deepcopy(packet.model)
                local.features[9].bias.add_(10.0)
                local.classifier.bias[0].add_(0.01 if client <= 2 else -0.01)
                uploads[client] = Upload(local, 1)
        with patch("clusflot.core.server._cosine_clusters", wraps=_cosine_clusters) as cluster:
            result = server.finish_round(1, packets, uploads)
        self.assertTrue(cluster.call_args.kwargs["ward"])
        conv_size = sum(p.numel() for p in reference.features[9].parameters())
        for vector in cluster.call_args.args[0]:
            self.assertAlmostEqual(float(vector[:conv_size].norm()), 1.0, places=6)
            self.assertAlmostEqual(float(vector[conv_size:].norm()), 1.0, places=6)
        assignments = result["clients"]
        self.assertEqual(assignments[1]["cluster"], assignments[2]["cluster"])
        self.assertEqual(assignments[3]["cluster"], assignments[4]["cluster"])
        self.assertNotEqual(assignments[1]["cluster"], assignments[3]["cluster"])

    def test_directional_drift_scores_each_candidate_only_for_flagged_clients(self):
        torch.manual_seed(0)
        server = ClusFLOTServer(HARCNN(width=4), {i: 0.0 for i in range(1, 7)}, clusters=3)
        packets = {i: server.dispatch(1, i) for i in server.clients}
        with patch("clusflot.core.server._cosine_clusters", return_value=[0, 0, 1, 1, 2, 2]):
            server.finish_round(1, packets, {i: Upload(p.model, i) for i, p in packets.items()})

        with torch.no_grad():
            reference_bias = server._clustering_reference.classifier.bias
            for label, model in server.models.items():
                model.classifier.bias.copy_(reference_bias)
                model.classifier.bias[int(label == 2)].add_(-1 if label == 1 else 1)
        for i, state in server.clients.items():
            history = 0.4 if i == 6 else 0.5
            server.clients[i] = replace(state, costs=(history,) * 5)
        previous_states = dict(server.clients)
        previous_models = dict(server.models)
        packets = {i: server.dispatch(2, i) for i in server.clients}
        uploads = {i: Upload(deepcopy(p.model), i) for i, p in packets.items()}
        with torch.no_grad():
            uploads[1].model.classifier.bias[0].sub_(1.0)
            uploads[3].model.classifier.bias[0].add_(1.0)

        fresh_cache = {}

        def align_with_plans(local, reference, cache=None):
            aligned, plan, distance = ot_align_upload(local, reference, cache)
            if cache is None:
                fresh_cache[(local, reference)] = plan
            return aligned, plan, distance

        with (patch("clusflot.core.server._cosine_clusters") as hc,
              patch("clusflot.core.server.ot_align_upload", side_effect=align_with_plans) as align,
              patch("clusflot.core.server._project_model", wraps=_project_model) as project):
            result = server.finish_round(2, packets, uploads)

        hc.assert_not_called()
        self.assertFalse(result["reclustered"])
        self.assertEqual(result["strategy"], "drift_refresh")
        self.assertEqual(result["emd_solves"], 18)
        events = result["clients"]
        self.assertEqual([i for i, event in events.items() if event["triggered"]], [1, 3, 6])
        self.assertEqual([i for i, event in events.items() if event["migrated"]], [1, 3])
        for i, destination in ((1, 1), (3, 0), (6, 2)):
            record = events[i]
            self.assertEqual(record["cluster"], destination)
            self.assertEqual(record["migration_reason"], "directional_drift" if i != 6 else None)
            self.assertAlmostEqual(record["transport_cost"], 0.0, places=6)
            self.assertAlmostEqual(record["direction_cosine"], -0.5 if i != 6 else 0.0)
            self.assertAlmostEqual(record["cost"], 0.75 if i != 6 else 0.5)
            self.assertEqual(len(record["candidate_similarities"]), 3)
            self.assertEqual(server.clients[i].costs, ())
            self.assertIs(server.clients[i].cache, fresh_cache[(uploads[i].model, previous_models[destination])])
            self.assertEqual(server.dispatch(3, i).migration_age, 0)
            self.assertEqual(server.dispatch(3, i).alpha, 0.9)

        projected = {tuple(map(id, call.args)): call.kwargs for call in project.call_args_list}
        for i, state in previous_states.items():
            align.assert_any_call(uploads[i].model, previous_models[state.cluster], state.cache)
            key = tuple(map(id, (previous_models[state.cluster], packets[i].model, state.cache)))
            self.assertEqual(projected[key], {"downlink": False, "alpha": 1.0})
        self.assertEqual(set(fresh_cache), {(uploads[i].model, model) for i in (1, 3, 6)
                                           for model in previous_models.values()})
        for i in (1, 3, 6):
            for model in previous_models.values():
                key = tuple(map(id, (model, packets[i].model, fresh_cache[(uploads[i].model, model)])))
                self.assertEqual(projected[key], {"downlink": False, "alpha": 1.0})
        expected = (2 * uploads[2].model.classifier.bias + 3 * uploads[3].model.classifier.bias) / 5
        torch.testing.assert_close(server.models[0].classifier.bias, expected)


if __name__ == "__main__":
    unittest.main()
