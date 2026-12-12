import unittest
from unittest.mock import patch

import torch

from clusflot.baselines.accounting import conv_linear_training_flops, model_params, model_payload_bytes
from clusflot.baselines.slicing import SlicingServer
from clusflot.baselines.subflot import SubFLOTServer, _align_to_global, _solve
from clusflot.core.server import Upload
from clusflot.har import HARCNN
from clusflot.models.prunable_models import build_submodel


class HARBaselinesTest(unittest.TestCase):
    def test_rolling_aggregation_preserves_wrapped_coordinate_order(self):
        server = SlicingServer(HARCNN(width=4), {1: 0.0, 2: 0.5}, rolling=True)
        for round_id in range(1, 4):
            dispatches = {i: server.dispatch(round_id, i) for i in (1, 2)}
            uploads = {i: Upload(packet.model, 1) for i, packet in dispatches.items()}
            server.finish_round(round_id, dispatches, uploads)

        dispatches = {i: server.dispatch(4, i) for i in (1, 2)}
        with torch.no_grad():
            dispatches[1].model.features[0].bias.fill_(2.0)
            dispatches[2].model.features[0].bias.copy_(torch.tensor([6.0, 10.0]))
        uploads = {1: Upload(dispatches[1].model, 1), 2: Upload(dispatches[2].model, 3)}
        server.finish_round(4, dispatches, uploads)
        torch.testing.assert_close(server.model.features[0].bias, torch.tensor([8.0, 2.0, 2.0, 5.0]))

    @torch.no_grad()
    def test_subflot_solves_directed_uplink_at_both_hidden_layers(self):
        torch.manual_seed(3)
        reference = HARCNN(width=4)
        narrow = build_submodel(reference, 0.75)
        with patch("clusflot.baselines.subflot._solve", wraps=_solve) as solve:
            aligned, count = _align_to_global(narrow, reference)
        self.assertEqual(count, 2)
        self.assertEqual([tuple(call.args[0].shape) for call in solve.call_args_list], [(1, 4), (2, 8)])
        self.assertEqual(model_params(aligned), model_params(reference))

        server = SubFLOTServer(reference, {1: 0.75, 2: 0.0})
        for round_id in (1, 2):
            dispatches = {i: server.dispatch(round_id, i) for i in (1, 2)}
            uploads = {i: Upload(packet.model, 1) for i, packet in dispatches.items()}
            self.assertEqual(server.finish_round(round_id, dispatches, uploads)["emd_solves"], 8)

    def test_accounting_uses_actual_trainable_width(self):
        full = HARCNN()
        narrow = build_submodel(full, 0.75)
        self.assertEqual(model_params(full), 8070)
        self.assertEqual(model_params(narrow), 870)
        self.assertEqual(model_payload_bytes(full), 32280)
        self.assertEqual(model_payload_bytes(narrow), 3480)
        self.assertEqual(conv_linear_training_flops(full), 3098880)
        self.assertEqual(conv_linear_training_flops(narrow), 332352)


if __name__ == "__main__":
    unittest.main()
