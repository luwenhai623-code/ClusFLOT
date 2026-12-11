from copy import deepcopy
import math
from unittest import TestCase, mock

import torch
from torch import nn

from clusflot.baselines.subflot import _align_to_global
from clusflot.core import ot_align
from clusflot.core.ot_align import PlanCache, _project_model, ot_align_upload, ot_prune_dispatch
from clusflot.core.server import _aligned_update
from clusflot.models.prunable_models import CIFAR10CNN, HARCNN, build_submodel, parameter_slices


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

    @torch.no_grad()
    def test_hard_downlink_selects_coherent_channels_without_changing_uplink(self):
        local = build_submodel(self.cluster, rho=0.5)
        first_plan = torch.tensor([[0, .25], [.25, 0], [.25, 0], [0, .25]], dtype=torch.float64)
        second_plan = torch.zeros((8, 4), dtype=torch.float64)
        second_plan[torch.arange(8), torch.tensor([2, 0, 1, 3, 1, 2, 3, 0])] = 0.125
        cache = PlanCache((first_plan, second_plan))
        first = torch.tensor([1, 0])
        second = torch.tensor([1, 2, 0, 3])
        expected = (
            self.cluster.features[0].weight[first], self.cluster.features[0].bias[first],
            self.cluster.features[3].weight[second][:, first], self.cluster.features[3].bias[second],
            self.cluster.classifier.weight[:, second], self.cluster.classifier.bias,
        )
        with mock.patch("clusflot.core.ot_align.ot.emd", side_effect=AssertionError("Unexpected EMD solve")):
            aligned, _, cost = ot_align_upload(local, self.cluster, cache)
            hard = _project_model(self.cluster, local, cache, downlink=True, alpha=0.7, hard_downlink=True)
            soft, _, _ = ot_prune_dispatch(self.cluster, local, 0.5, cache, alpha=0.7)
            repeated, repeated_cache, repeated_cost = ot_align_upload(local, self.cluster, cache)

        for result, history, selected in zip(hard.parameters(), local.parameters(), expected, strict=True):
            torch.testing.assert_close(result, torch.lerp(history, selected, 0.7))
        self.assertFalse(torch.equal(hard.features[0].weight, soft.features[0].weight))
        self.assertIs(repeated_cache, cache)
        self.assertEqual(repeated_cost, cost)
        for result, baseline in zip(repeated.parameters(), aligned.parameters(), strict=True):
            torch.testing.assert_close(result, baseline, rtol=0.0, atol=0.0)

    @torch.no_grad()
    def test_hard_downlink_preserves_cifar_local_batchnorm(self):
        cluster = CIFAR10CNN(width=4, local_batchnorm=True)
        local = build_submodel(cluster, rho=0.5)
        for norm in local.local_norms:
            norm.weight.fill_(2)
            norm.bias.fill_(3)
            norm.running_mean.fill_(4)
            norm.running_var.fill_(5)
            norm.num_batches_tracked.fill_(6)
        _, cache, _ = ot_align_upload(local, cluster)
        hard = _project_model(cluster, local, cache, downlink=True, alpha=1.0, hard_downlink=True)
        for result, history in zip(hard.local_norms, local.local_norms, strict=True):
            for name, value in history.state_dict().items():
                torch.testing.assert_close(result.state_dict()[name], value, rtol=0.0, atol=0.0)

    @torch.no_grad()
    def test_cifar_ot_uses_fp32_through_both_methods_and_fp64_at_solver_boundary(self):
        cluster = CIFAR10CNN(width=4, local_batchnorm=True)
        local = build_submodel(cluster, rho=0.25)
        with (mock.patch.object(torch, "cdist", wraps=torch.cdist) as cdist,
              mock.patch.object(ot_align.ot, "emd", wraps=ot_align.ot.emd) as emd):
            _, cache, _ = ot_align_upload(local, cluster)
            ot_prune_dispatch(cluster, local, rho=0.25)
            _align_to_global(local, cluster)
        self.assertEqual(cdist.call_count, 12)
        self.assertEqual(emd.call_count, 12)
        for call in cdist.call_args_list:
            self.assertEqual([tensor.dtype for tensor in call.args], [torch.float32, torch.float32])
        for call in emd.call_args_list:
            self.assertTrue(all(str(array.dtype) == "float64" and array.flags.c_contiguous for array in call.args))
        self.assertTrue(all(plan.dtype == torch.float64 for plan in cache.plans))
        self.assertIs(cache.geometry(torch.float32), cache.geometry(torch.float32))
        self.assertTrue(all(mapping.dtype == torch.float32 for direction in cache.geometry(torch.float32)[:2]
                            for mapping in direction))

    @torch.no_grad()
    def test_lightweight_uplink_delta_matches_full_projection(self):
        cluster = CIFAR10CNN(width=4, local_batchnorm=True)
        anchor = build_submodel(cluster, rho=0.25)
        local = build_submodel(cluster, rho=0.25)
        local.features[9].weight.add_(0.03)
        local.classifier.bias.add_(0.1)
        aligned, cache, _ = ot_align_upload(local, cluster)
        full_anchor = _project_model(cluster, anchor, cache, downlink=False, alpha=1.0)
        expected = _aligned_update(aligned, full_anchor)
        with (mock.patch.object(ot_align, "deepcopy", side_effect=AssertionError("Anchor deepcopy")),
              mock.patch.object(ot_align, "_project_layer", wraps=ot_align._project_layer) as project_layer):
            result = ot_align._projected_uplink_delta(aligned, anchor, cache)
        self.assertEqual([call.args[2] for call in project_layer.call_args_list], [3, 4])
        for actual, baseline in zip(result, expected, strict=True):
            torch.testing.assert_close(actual, baseline, rtol=0.0, atol=0.0)

    @torch.no_grad()
    def test_sparse_ota_uses_the_same_injective_coordinates_as_hard_downlink(self):
        cluster = CIFAR10CNN(width=4, local_batchnorm=True)
        history = build_submodel(cluster, rho=0.25)
        # This feasible 4x3 coupling sends the largest mass in two columns from row 0.
        block = torch.tensor([[1.5, 1.5, 0.0], [1, 1, 1], [1, 1, 1], [0.5, 0.5, 2]], dtype=torch.float64)
        cache = PlanCache(tuple(torch.block_diag(*([block] * n)) / (12 * n) for n in (1, 2, 4, 8)))
        self.assertEqual(cache.plans[0].argmax(dim=0).tolist(), [0, 0, 3])
        selected = cache.selected
        self.assertIs(selected, cache.selected)
        self.assertAlmostEqual(float(cache.plans[0][selected[0], torch.arange(3)].sum()), 4.5 / 12)
        for columns in selected:
            self.assertEqual(columns.unique().numel(), columns.numel())

        download = _project_model(cluster, history, cache, downlink=True, alpha=1.0, hard_downlink=True)
        source = cluster.state_dict()
        positions = parameter_slices(cluster, selected)
        for name, selected_coordinates in positions.items():
            torch.testing.assert_close(download.state_dict()[name], source[name][selected_coordinates])

        local = deepcopy(download)
        local.features[9].weight.add_(0.12)
        local.features[9].bias.add_(0.23)
        local.classifier.weight.add_(0.34)
        local.classifier.bias.add_(0.45)
        local.local_norms[0].running_mean.fill_(10.0)
        with mock.patch("clusflot.core.ot_align.ot.emd", side_effect=AssertionError("Unexpected EMD solve")):
            aligned, sparse_cache, sparse_cost = ot_align_upload(local, cluster, cache, sparse=True)
            _, _, dense_cost = ot_align_upload(local, cluster, cache)
            measured_delta = ot_align._projected_uplink_delta(aligned, download, cache, sparse=True)
        self.assertIs(sparse_cache, cache)
        self.assertEqual(sparse_cost, dense_cost)
        lifted = aligned.state_dict()
        for name, selected_coordinates in positions.items():
            projected = source[name].clone()
            projected[selected_coordinates] = local.state_dict()[name]
            torch.testing.assert_close(lifted[name], projected, rtol=0.0, atol=0.0)
        torch.testing.assert_close(lifted["local_norms.0.running_mean"], source["local_norms.0.running_mean"])

        for prefix, measured in zip(("features.9", "classifier"), measured_delta, strict=True):
            expected = []
            for parameter in ("weight", "bias"):
                name = f"{prefix}.{parameter}"
                values = torch.zeros_like(source[name])
                values[positions[name]] = local.state_dict()[name] - download.state_dict()[name]
                expected.append(values.flatten())
            torch.testing.assert_close(measured, torch.cat(expected), rtol=0.0, atol=0.0)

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
