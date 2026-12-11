from copy import deepcopy
from dataclasses import replace
import unittest
from unittest.mock import patch

import torch

from clusflot.core.ot_align import ot_align_upload
from clusflot.core.server import ClusFLOTServer, Upload
from clusflot.models.prunable_models import HARCNN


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

    def test_directional_drift_refreshes_only_flagged_destinations(self):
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

        with patch("clusflot.core.server._cosine_clusters") as hc:
            with patch("clusflot.core.server.ot_align_upload", wraps=ot_align_upload) as align:
                result = server.finish_round(2, packets, uploads)

        hc.assert_not_called()
        self.assertFalse(result["reclustered"])
        self.assertEqual(result["strategy"], "drift_refresh")
        self.assertEqual(result["emd_solves"], 6)
        events = result["clients"]
        self.assertEqual([i for i, event in events.items() if event["triggered"]], [1, 3, 6])
        self.assertEqual([i for i, event in events.items() if event["migrated"]], [1, 3])
        for i, destination in ((1, 1), (3, 0), (6, 2)):
            record = events[i]
            self.assertEqual(record["cluster"], destination)
            self.assertEqual(record["migration_reason"], "directional_drift" if i != 6 else None)
            self.assertAlmostEqual(record["transport_cost"], 0.0, places=6)
            self.assertAlmostEqual(record["direction_cosine"], -1.0 if i != 6 else 0.0)
            self.assertAlmostEqual(record["cost"], 1.0 if i != 6 else 0.5)
            self.assertEqual(len(record["candidate_similarities"]), 3)
            self.assertEqual(server.clients[i].costs, ())
            self.assertEqual(server.dispatch(3, i).migration_age, 0)
            self.assertEqual(server.dispatch(3, i).alpha, 0.9)

        for i, state in previous_states.items():
            # The upload and the downloaded anchor must use the same map.
            for model in (uploads[i].model, packets[i].model):
                self.assertTrue(any(
                    len(call.args) == 3 and call.args[0] is model
                    and call.args[1] is previous_models[state.cluster] and call.args[2] is state.cache
                    for call in align.call_args_list
                ))
        fresh = [call.args for call in align.call_args_list if len(call.args) == 2]
        self.assertEqual(fresh, [(uploads[i].model, previous_models[k]) for i, k in ((1, 1), (3, 0), (6, 2))])
        expected = (2 * uploads[2].model.classifier.bias + 3 * uploads[3].model.classifier.bias) / 5
        torch.testing.assert_close(server.models[0].classifier.bias, expected)


if __name__ == "__main__":
    unittest.main()
