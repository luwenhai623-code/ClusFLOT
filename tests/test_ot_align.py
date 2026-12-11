import math
from unittest import TestCase, mock

import torch
from torch import nn

from clusflot.core.ot_align import PlanCache, _project_model, ot_align_upload, ot_prune_dispatch
from clusflot.models.prunable_models import HARCNN, build_submodel


class TransportTest(TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.cluster = HARCNN(width=4)

    def test_cached_rectangular_plan_reuses_emd_in_both_directions(self):
        local = build_submodel(self.cluster, rho=0.5)
        dispatched, cache, cost = ot_prune_dispatch(self.cluster, local, rho=0.5, alpha=1.0)
        self.assertEqual(
            [tuple(plan.shape) for plan in cache.plans],
            [(4, 2), (8, 4)],
        )
        self.assertEqual(dispatched.features[3].in_channels, 2)
        for plan in cache.plans:
            rows, cols = plan.shape
            torch.testing.assert_close(plan.sum(0), plan.new_full((cols,), 1.0 / cols))
            torch.testing.assert_close(plan.sum(1), plan.new_full((rows,), 1.0 / rows))
        with mock.patch("clusflot.core.ot_align.ot.emd", side_effect=AssertionError("Unexpected EMD solve")):
            _, repeated_cache, repeated_cost = ot_prune_dispatch(self.cluster, local, 0.5, cache)
            aligned, upload_cache, upload_cost = ot_align_upload(local, self.cluster, cache)
            self.assertIs(repeated_cache, cache)
            self.assertIs(upload_cache, cache)
            self.assertAlmostEqual(repeated_cost, cost)
            self.assertAlmostEqual(upload_cost, cost)
            self.assertEqual(aligned.features[3].in_channels, 4)
            self.assertEqual(aligned.classifier.in_features, 8)
            with torch.no_grad():
                local.features[0].weight.add_(10)
            _, _, shifted_cost = ot_align_upload(local, self.cluster, cache)
        self.assertGreater(shifted_cost, cost)

    def test_transport_recovers_a_permutation_in_both_directions(self):
        local = HARCNN(width=4)
        first = torch.tensor([3, 0, 1, 2])
        second = torch.tensor([1, 2, 4, 7, 0, 6, 5, 3])
        with torch.no_grad():
            local.features[0].weight.copy_(self.cluster.features[0].weight[first])
            local.features[0].bias.copy_(self.cluster.features[0].bias[first])
            local.features[3].weight.copy_(self.cluster.features[3].weight[second][:, first])
            local.features[3].bias.copy_(self.cluster.features[3].bias[second])
            local.classifier.weight.copy_(self.cluster.classifier.weight[:, second])
            local.classifier.bias.copy_(self.cluster.classifier.bias)
        aligned, cache, cost = ot_align_upload(local, self.cluster)
        restored, _, _ = ot_prune_dispatch(self.cluster, local, 0, cache, alpha=1.0)
        self.assertAlmostEqual(cost, 0.0)
        for actual, expected in zip(aligned.parameters(), self.cluster.parameters()):
            torch.testing.assert_close(actual, expected)
        for actual, expected in zip(restored.parameters(), local.parameters()):
            torch.testing.assert_close(actual, expected)

    def test_invalid_cached_marginals_raise(self):
        local = build_submodel(self.cluster, rho=0.5)
        plans = (torch.zeros((4, 2), dtype=torch.float64), torch.zeros((8, 4), dtype=torch.float64))
        with self.assertRaisesRegex(ValueError, "uniform probability marginals"):
            ot_align_upload(local, self.cluster, PlanCache(plans))

    @torch.no_grad()
    def test_cached_projection_skips_scoring_and_validation(self):
        local = build_submodel(self.cluster, rho=0.5)
        expected, initial, _ = ot_prune_dispatch(self.cluster, local, rho=0.5)
        input_plans = tuple(plan.clone() for plan in initial.plans)
        cache = PlanCache(input_plans)
        input_plans[0].zero_()
        with (mock.patch("clusflot.core.ot_align._transport", side_effect=AssertionError("Scoring")),
              mock.patch("clusflot.core.ot_align._validate_plan", side_effect=AssertionError("Validation"))):
            actual = _project_model(self.cluster, local, cache, downlink=True, alpha=0.5)
        for actual_parameter, expected_parameter in zip(actual.parameters(), expected.parameters(), strict=True):
            torch.testing.assert_close(actual_parameter, expected_parameter, rtol=0.0, atol=0.0)

    def test_distance_is_probability_weighted_and_frobenius_normalized(self):
        cluster = nn.Sequential(nn.Linear(1, 2, bias=False), nn.Linear(2, 2))
        local = nn.Sequential(nn.Linear(1, 1, bias=False), nn.Linear(1, 2))
        with torch.no_grad():
            cluster[0].weight.copy_(torch.tensor([[1.0], [3.0]]))
            local[0].weight.fill_(1.0)
            cluster[1].weight.copy_(torch.tensor([[1.0, 3.0], [2.0, 4.0]]))
            local[1].weight.copy_(torch.tensor([[2.0], [1.0]]))
        _, _, cost = ot_align_upload(local, cluster)
        hidden_cost = 1.0 / math.sqrt(10)
        classifier_residual = 2.0 / math.sqrt(30)
        self.assertAlmostEqual(cost, (hidden_cost + classifier_residual) / 2)

    def test_cached_distance_detects_classifier_only_change(self):
        initial = build_submodel(self.cluster, rho=0.5)
        local, cache, _ = ot_prune_dispatch(self.cluster, initial, rho=0.5, alpha=1.0)
        with mock.patch("clusflot.core.ot_align.ot.emd", side_effect=AssertionError("Unexpected EMD solve")):
            _, _, before = ot_align_upload(local, self.cluster, cache)
            with torch.no_grad():
                local.classifier.weight[0, 0] += 2.0
            _, reused_cache, after = ot_align_upload(local, self.cluster, cache)
        self.assertIs(reused_cache, cache)
        cluster_head_norm = torch.linalg.vector_norm(self.cluster.classifier.weight.double()).item()
        self.assertAlmostEqual(after - before, 1.0 / cluster_head_norm, places=6)
