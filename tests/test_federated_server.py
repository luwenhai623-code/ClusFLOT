from copy import deepcopy
import unittest

import torch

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
        self.assertTrue(event["triggered"])
        self.assertTrue(event["migrated"])
        self.assertEqual(event["cluster"], destination)
        self.assertGreater(event["cost"], event["threshold"])
        self.assertEqual(len(event["candidate_costs"]), 2)
        packet = server.dispatch(7, 1)
        self.assertEqual(packet.migration_age, 0)
        self.assertEqual(packet.alpha, 0.9)


if __name__ == "__main__":
    unittest.main()
