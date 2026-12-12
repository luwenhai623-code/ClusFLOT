from copy import deepcopy
from dataclasses import replace
import unittest
from unittest.mock import patch

import torch

from clusflot.core.ot_align import PlanCache, _project_model, ot_align_upload
from clusflot.core.server import (
    ClusFLOTServer, Upload, _common_prefix_update, _cosine_clusters, _layer_cosine, _sparse_aggregate,
)
from clusflot.models.prunable_models import CIFAR10CNN, HARCNN, build_submodel, channel_widths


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
        server = ClusFLOTServer(HARCNN(width=4), {1: 0.0}, clusters=1, alpha=0.7)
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
        self.assertEqual(below_floor["dispatch_alpha"], 0.7)
        reset = finish_at_score(3, 1.20)
        self.assertTrue(reset["triggered"])
        self.assertFalse(reset["migrated"])
        self.assertIsNone(reset["migration_reason"])
        self.assertEqual(server.clients[1].costs, ())
        for age in range(3):
            cooling = finish_at_score(4 + age, 1.20)
            self.assertFalse(cooling["triggered"])
            self.assertEqual(cooling["migration_age"], age)
            self.assertEqual(cooling["dispatch_alpha"], 0.9 if age == 0 else 0.7)
        self.assertTrue(finish_at_score(7, 1.20)["triggered"])

    def test_layer_cosine_gives_equal_weight_to_unequal_layers(self):
        update = (torch.tensor([100.0, 0.0]), torch.tensor([0.1, 0.0]))
        cluster = (torch.tensor([-100.0, 0.0]), torch.tensor([0.1, 0.0]))
        self.assertAlmostEqual(_layer_cosine(update, cluster), 0.0)

    def test_sparse_average_counts_only_contributors_and_retains_uncovered_coordinates(self):
        reference = CIFAR10CNN(width=4)
        full = deepcopy(reference)
        small = build_submodel(reference, 0.75)
        with torch.no_grad():
            for model, fill in ((reference, 9.0), (full, 2.0), (small, 6.0)):
                for parameter in model.parameters():
                    parameter.fill_(fill)
        full_cache = PlanCache(tuple(torch.eye(n, dtype=torch.float64) / n
                                    for n in channel_widths(full)))
        plans = []
        for n in channel_widths(full):
            plan = torch.zeros(n, n // 4, dtype=torch.float64)
            for column in range(n // 4):
                plan[4 * column:4 * column + 4, column] = 1.0 / n
            plans.append(plan)
        small_cache = PlanCache(tuple(plans))
        expected = deepcopy(reference)
        for name, tensor in expected.state_dict().items():
            tensor.fill_(2.0)
        # The block couplings select cluster channels 0, 4, 8, ... at each layer.
        with torch.no_grad():
            previous = torch.arange(3)
            for index in (0, 3, 6, 9):
                layer = expected.features[index]
                chosen = torch.arange(0, layer.out_channels, 4)
                layer.weight[chosen[:, None], previous[None, :]] = 5.0
                layer.bias[chosen] = 5.0
                previous = chosen
            expected.classifier.weight[:, previous] = 5.0
            expected.classifier.bias.fill_(5.0)
            combined = _sparse_aggregate(reference, [Upload(full, 1), Upload(small, 3)],
                                         [full_cache, small_cache])
            single = _sparse_aggregate(reference, [Upload(small, 3)], [small_cache])
        for name, value in combined.state_dict().items():
            torch.testing.assert_close(value, expected.state_dict()[name])
            present = expected.state_dict()[name] == 5.0
            torch.testing.assert_close(single.state_dict()[name][present],
                                       torch.full_like(value[present], 6.0))
            torch.testing.assert_close(single.state_dict()[name][~present],
                                       torch.full_like(value[~present], 9.0))

    @torch.no_grad()
    def test_warmup_download_uses_reference_prefix_for_cifar_and_l1_for_har(self):
        reference = CIFAR10CNN(width=4)
        for index in (0, 3, 6, 9):
            layer = reference.features[index]
            # The largest L1 filters lie at the end, so L1 and prefix selection disagree.
            increasing = torch.arange(1, layer.out_channels + 1, dtype=layer.weight.dtype)
            layer.weight.copy_(increasing[:, None, None, None].expand_as(layer.weight))
        rates = {1: 0.0, 2: 0.25, 3: 0.5, 4: 0.75}
        server = ClusFLOTServer(reference, rates, clusters=2)
        for client, rho in rates.items():
            with self.subTest(rho=rho):
                packet = server.dispatch(1, client)
                self.assertIsNot(packet.model, packet.warmup_anchor)
                target_width = int(4 * (1.0 - rho))
                for compact in (packet.model, packet.warmup_anchor):
                    for index, width in zip((0, 3, 6, 9), (target_width * 2**i for i in range(4)), strict=True):
                        layer = compact.features[index]
                        source = reference.features[index]
                        self.assertEqual(layer.out_channels, width)
                        torch.testing.assert_close(layer.weight, source.weight[:width, :layer.in_channels])
                        torch.testing.assert_close(layer.bias, source.bias[:width])
                    torch.testing.assert_close(compact.classifier.weight, reference.classifier.weight[:, :8 * target_width])
                    torch.testing.assert_close(compact.classifier.bias, reference.classifier.bias)

        har = HARCNN(width=4)
        har.features[0].weight.copy_(torch.arange(1, 5)[:, None, None].expand_as(har.features[0].weight))
        har_server = ClusFLOTServer(har, {1: 0.75}, clusters=1)
        selected = har_server.dispatch(1, 1).model
        torch.testing.assert_close(selected.features[0].weight, har.features[0].weight[-1:])

    @torch.no_grad()
    def test_common_prefix_update_ignores_unused_coordinates_and_handles_zero(self):
        anchor = CIFAR10CNN(width=4)
        local = deepcopy(anchor)
        first_width, last_width = 2, 8
        classes = anchor.classifier.out_features
        first_weights = anchor.features[0].weight[:first_width].numel()
        front_size = first_weights + first_width
        back_size = classes * last_width + classes
        local.features[0].weight[first_width:].add_(100)
        local.features[0].bias[first_width:].add_(100)
        local.features[3].weight.add_(100)
        local.classifier.weight[:, last_width:].add_(100)
        untouched = _common_prefix_update(local, anchor, first_width, last_width)
        torch.testing.assert_close(untouched, torch.zeros(front_size + back_size))

        local.features[0].weight[0, 0, 0, 0].add_(3)
        local.features[0].bias[0].add_(4)
        local.classifier.weight[0, 0].add_(6)
        local.classifier.bias[0].add_(8)
        actual = _common_prefix_update(local, anchor, first_width, last_width)
        expected = torch.zeros(front_size + back_size)
        expected[[0, first_weights, front_size, front_size + classes * last_width]] = torch.tensor([0.6, 0.8, 0.6, 0.8])
        torch.testing.assert_close(actual, expected)
        self.assertAlmostEqual(float(actual[:front_size].norm()), 1.0)
        self.assertAlmostEqual(float(actual[front_size:].norm()), 1.0)

    def test_cifar_ward_warmup_uses_common_raw_prefix_and_keeps_hard_dispatch(self):
        for local_batchnorm in (False, True):
            with self.subTest(local_batchnorm=local_batchnorm):
                reference = CIFAR10CNN(width=4, local_batchnorm=local_batchnorm)
                rates = {1: 0.0, 2: 0.25, 3: 0.5, 4: 0.75}
                server = ClusFLOTServer(reference, rates, clusters=2, alpha=0.7)
                packets = {client: server.dispatch(1, client) for client in rates}
                uploads = {}
                with torch.no_grad():
                    for client, packet in packets.items():
                        local = deepcopy(packet.model)
                        direction = 1 if client <= 2 else -1
                        local.features[0].bias[0].add_(direction)
                        local.features[0].bias[1:].add_(100.0)
                        local.features[9].bias.add_(10.0 if client % 2 else -10.0)
                        local.classifier.weight[:, 8:].add_(100.0)
                        local.classifier.bias[0].add_(0.01 * client * direction)
                        uploads[client] = Upload(local, 1)
                with patch("clusflot.core.server._cosine_clusters", wraps=_cosine_clusters) as cluster:
                    result = server.finish_round(1, packets, uploads)
                self.assertTrue(cluster.call_args.kwargs["ward"])
                first_weights = reference.features[0].weight[0].numel()
                front_size = first_weights + 1
                head_weights = reference.classifier.out_features * 8
                vector_size = front_size + head_weights + reference.classifier.out_features
                for client, vector in enumerate(cluster.call_args.args[0], start=1):
                    expected = torch.zeros(vector_size)
                    expected[[first_weights, front_size + head_weights]] = 1 if client <= 2 else -1
                    torch.testing.assert_close(vector, expected)
                assignments = result["clients"]
                self.assertEqual(assignments[1]["cluster"], assignments[2]["cluster"])
                self.assertEqual(assignments[3]["cluster"], assignments[4]["cluster"])
                self.assertNotEqual(assignments[1]["cluster"], assignments[3]["cluster"])

                state = server.clients[1]
                with patch("clusflot.core.server._project_model", wraps=_project_model) as project:
                    packet = server.dispatch(2, 1)
                self.assertEqual(packet.alpha, 0.7)
                project.assert_called_once_with(
                    server.models[state.cluster], state.proxy, state.cache,
                    downlink=True, alpha=0.7, hard_downlink=True,
                )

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
