from copy import deepcopy
from dataclasses import replace
import unittest
from unittest.mock import patch

import torch

from clusflot.core.ot_align import ot_align_upload
from clusflot.core.server import ClusFLOTServer, Upload
from clusflot.models.prunable_models import HARCNN


class FederatedServerTest(unittest.TestCase):
    def test_cached_rounds_and_triggered_migration(self):
        torch.manual_seed(0)
        server = ClusFLOTServer(HARCNN(width=4), {1: 0.0, 2: 0.0}, clusters=2)

        for round_id in range(1, 6):
            packets = {i: server.dispatch(round_id, i) for i in server.clients}
            neutral_uploads = {i: Upload(packet.model, 2) for i, packet in packets.items()}
            row = server.finish_round(round_id, packets, neutral_uploads)
            self.assertEqual(row["emd_solves"], 4 if round_id == 1 else 0)

        origin = server.clients[1].cluster
        destination = server.clients[2].cluster
        self.assertNotEqual(origin, destination)
        with torch.no_grad():
            server.models[destination].features[0].weight.add_(0.7)

        round_id = 6
        packets = {i: server.dispatch(round_id, i) for i in server.clients}
        switched = deepcopy(server.models[destination])
        row = server.finish_round(round_id, packets, {1: Upload(switched, 2), 2: Upload(switched, 2)})
        event = row["clients"][1]
        self.assertFalse(row["reclustered"])
        self.assertTrue(event["triggered"])
        self.assertTrue(event["migrated"])
        self.assertEqual(event["migration_reason"], "single_drift")
        self.assertEqual(event["cluster"], destination)
        self.assertGreater(event["cost"], event["threshold"])
        self.assertEqual(len(event["candidate_costs"]), 2)
        self.assertEqual(server.clients[1].costs, ())
        packet = server.dispatch(7, 1)
        self.assertEqual(packet.migration_age, 0)
        self.assertEqual(packet.alpha, 0.9)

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
                return aligned, plan, score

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

    def test_multi_drift_matches_ids_and_realigns_unflagged_mover(self):
        server = ClusFLOTServer(HARCNN(width=4), {i: 0.5 for i in range(1, 7)}, clusters=2)
        packets = {i: server.dispatch(1, i) for i in server.clients}
        with patch("clusflot.core.server._cosine_clusters", return_value=[0, 0, 0, 1, 1, 1]):
            server.finish_round(1, packets, {i: Upload(p.model, i) for i, p in packets.items()})

        for client_id, state in server.clients.items():
            server.clients[client_id] = replace(state, costs=(1.0,) * 5)
        previous_states = dict(server.clients)
        previous_models = dict(server.models)
        common_reference = server._clustering_reference
        packets = {i: server.dispatch(2, i) for i in reversed(server.clients)}
        uploads = {i: Upload(deepcopy(p.model), i) for i, p in packets.items()}
        with torch.no_grad():
            for i, upload in uploads.items():
                upload.model.features[3].weight.add_(0.02 * i)
                upload.model.classifier.bias.add_(0.1 * i)

        common_calls = []
        refreshed = {}
        flagged = {id(uploads[i].model) for i in (1, 4)}

        def align_and_track(local, reference, cache=None):
            aligned, plan, score = ot_align_upload(local, reference, cache)
            if reference is common_reference:
                common_calls.append((id(local), cache, aligned))
            elif cache is None:
                refreshed[id(local)] = (reference, aligned, plan)
            else:
                score = 2.0 if id(local) in flagged else 1.0
            return aligned, plan, score

        # The raw HC IDs are swapped. Only client 3 should move after overlap matching.
        with patch("clusflot.core.server._cosine_clusters", return_value=[1, 1, 0, 0, 0, 0]) as hc:
            with patch("clusflot.core.server.ot_align_upload", side_effect=align_and_track):
                result = server.finish_round(2, packets, uploads)

        self.assertTrue(result["reclustered"])
        self.assertEqual(result["strategy"], "drift_refresh")
        self.assertEqual(result["emd_solves"], 18)
        events = result["clients"]
        self.assertEqual([i for i, event in events.items() if event["triggered"]], [1, 4])
        self.assertEqual([i for i, event in events.items() if event["migrated"]], [3])
        self.assertEqual(events[3]["migration_reason"], "global_recluster")
        self.assertEqual(events[3]["cluster"], 1)
        self.assertEqual(len(hc.call_args.args[0]), len(uploads))
        self.assertEqual(len(common_calls), len(uploads))
        reference_parameters = common_reference.state_dict()
        feature_names = ("features.3.weight", "features.3.bias", "classifier.weight", "classifier.bias")
        for i, (model_id, cache, aligned) in zip(server.clients, common_calls, strict=True):
            self.assertEqual(model_id, id(uploads[i].model))
            self.assertIsNone(cache)
            aligned_parameters = aligned.state_dict()
            expected = torch.cat([(aligned_parameters[name] - reference_parameters[name]).flatten()
                                  for name in feature_names])
            torch.testing.assert_close(hc.call_args.args[0][i - 1], expected)
        for i in (1, 3, 4):
            state = server.clients[i]
            target, _, plan = refreshed[id(uploads[i].model)]
            self.assertIs(target, previous_models[state.cluster])
            self.assertIs(state.cache, plan)
            self.assertIs(state.proxy, uploads[i].model)
            self.assertEqual(state.costs, ())
            self.assertEqual(server.dispatch(3, i).migration_age, 0)

        expected_weights = []
        for i in (3, 4, 5, 6):
            if i in (3, 4):
                aligned = refreshed[id(uploads[i].model)][1]
            else:
                aligned, _, _ = ot_align_upload(uploads[i].model, previous_models[1], previous_states[i].cache)
            expected_weights.append((i / 18) * aligned.features[3].weight)
        torch.testing.assert_close(server.models[1].features[3].weight, sum(expected_weights))


if __name__ == "__main__":
    unittest.main()
