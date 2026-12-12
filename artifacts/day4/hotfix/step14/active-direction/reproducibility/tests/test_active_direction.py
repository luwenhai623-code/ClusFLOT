from copy import deepcopy
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
from torch.nn.functional import cosine_similarity

from clusflot.core import ot_align, server as module
from clusflot.core.server import ClusFLOTServer, Upload
from clusflot.models.prunable_models import CIFAR10CNN, HARCNN, build_submodel
import run_cifar_bench
from run_har_bench import _server


NAMES = ("features.0", "features.9", "classifier")
INDICES = (0, 3, 4)


def independent_parts(model, initial, selected):
    """Gather by explicit channel axes, independent of parameter_slices."""
    result = []
    for layer_index, name in zip(INDICES, NAMES, strict=True):
        layer, anchor = model.get_submodule(name), initial.get_submodule(name)
        weight = layer.weight - anchor.weight
        bias = layer.bias - anchor.bias
        if layer_index < 4:
            weight = weight.index_select(0, selected[layer_index])
            bias = bias.index_select(0, selected[layer_index])
        if layer_index:
            weight = weight.index_select(1, selected[layer_index - 1])
        result.append(torch.cat((weight.flatten(), bias.flatten())))
    return tuple(result)


def compact_local_update(upload, anchor):
    return tuple(torch.cat(((upload.get_submodule(name).weight - anchor.get_submodule(name).weight).flatten(),
                            (upload.get_submodule(name).bias - anchor.get_submodule(name).bias).flatten()))
                 for name in NAMES)


class ActiveDirectionTest(TestCase):
    @torch.no_grad()
    def test_compact_coordinates_match_independent_axes_for_all_widths(self):
        torch.manual_seed(31)
        initial = CIFAR10CNN(width=4, groupnorm=True)
        reference = deepcopy(initial)
        for parameter in reference.parameters():
            parameter.add_(torch.randn_like(parameter) / 10)
        for rho in (0.0, 0.25, 0.5, 0.75):
            with self.subTest(rho=rho):
                anchor = build_submodel(initial, rho)
                upload = deepcopy(anchor)
                for parameter in upload.parameters():
                    parameter.add_(torch.randn_like(parameter) / 30)
                aligned, cache, _ = ot_align.ot_align_upload(upload, reference, sparse=True)
                with patch.object(ot_align, "_solve", side_effect=AssertionError("No extra EMD")):
                    actual = ot_align._projected_uplink_delta(aligned, anchor, cache, sparse=True,
                                                              compact=True, layer_indices=INDICES)
                    direction = module._aligned_update(reference, initial, layer_indices=INDICES,
                                                       selected=cache.selected)
                for a, expected in zip(actual, compact_local_update(upload, anchor), strict=True):
                    torch.testing.assert_close(a, expected, rtol=0, atol=0)
                for a, expected in zip(direction, independent_parts(reference, initial, cache.selected), strict=True):
                    torch.testing.assert_close(a, expected, rtol=0, atol=0)
                expected = sum(float(cosine_similarity(a, b, dim=0, eps=1e-12))
                               for a, b in zip(actual, direction, strict=True)) / 3
                self.assertAlmostEqual(module._layer_cosine(actual, direction), expected, places=6)
                if rho == 0:
                    full = module._aligned_update(reference, initial, layer_indices=INDICES)
                    self.assertEqual([x.numel() for x in direction], [x.numel() for x in full])
                    for a, b in zip(direction, full, strict=True):
                        torch.testing.assert_close(a.norm(), b.norm())

    @torch.no_grad()
    def test_uncovered_noise_is_excluded_and_zero_supplied_values_remain(self):
        torch.manual_seed(32)
        initial = CIFAR10CNN(width=4, groupnorm=True)
        reference = deepcopy(initial)
        for p in reference.parameters():
            p.add_(torch.randn_like(p) / 10)
        anchor = build_submodel(initial, 0.75)
        aligned, cache, _ = ot_align.ot_align_upload(anchor, reference, sparse=True)
        delta = ot_align._projected_uplink_delta(aligned, anchor, cache, sparse=True,
                                                compact=True, layer_indices=INDICES)
        self.assertTrue(all(x.numel() > 0 and torch.count_nonzero(x) == 0 for x in delta))
        before = module._aligned_update(reference, initial, layer_indices=INDICES, selected=cache.selected)
        noisy = deepcopy(reference)
        # Inject extreme values only outside the explicit Cartesian active coordinates.
        for layer_index, name in zip(INDICES, NAMES, strict=True):
            layer = noisy.get_submodule(name)
            out = cache.selected[layer_index].tolist() if layer_index < 4 else list(range(10))
            inp = cache.selected[layer_index - 1].tolist() if layer_index else [0, 1, 2]
            for o in range(layer.weight.shape[0]):
                for i in range(layer.weight.shape[1]):
                    if o not in out or i not in inp:
                        layer.weight[o, i] = 1e10
                if o not in out:
                    layer.bias[o] = -1e10
        after = module._aligned_update(noisy, initial, layer_indices=INDICES, selected=cache.selected)
        for a, b in zip(before, after, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertEqual(module._layer_cosine(delta, after), 0.0)
        diagnostic = module._direction_diagnostic(delta, after, reference, cache, INDICES)
        self.assertEqual(diagnostic["active_dimensions"], [p.numel() for p in delta])
        self.assertEqual(diagnostic["layer_cosines"], [0.0] * 3)
        self.assertEqual(diagnostic["update_norms"], [0.0] * 3)
        self.assertTrue(all(a < f for a, f in zip(diagnostic["active_dimensions"], diagnostic["full_dimensions"])))

    @torch.no_grad()
    def test_round_one_c_exact_then_cached_round_has_no_extra_emd(self):
        torch.manual_seed(33)
        reference = CIFAR10CNN(width=4, groupnorm=True)
        rates = {1: 0, 2: 0.25, 3: 0.5, 4: 0.75}
        original = ClusFLOTServer(reference, rates, embedding_c=True, alpha=0.7)
        active = ClusFLOTServer(reference, rates, embedding_c=True, alpha=0.7, active_conv1_direction=True)
        packets = {i: original.dispatch(1, i) for i in rates}
        active_packets = {i: active.dispatch(1, i) for i in rates}
        uploads = {}
        for i, packet in packets.items():
            local = deepcopy(packet.model)
            for p in local.parameters():
                p.add_(torch.randn_like(p) / 30)
            uploads[i] = Upload(local, i)
        baseline = original.finish_round(1, packets, uploads)
        with patch.object(ot_align, "_solve", wraps=ot_align._solve) as solve:
            result = active.finish_round(1, active_packets, uploads)
        self.assertEqual(solve.call_count, 4 * len(rates))
        stripped = deepcopy(result)
        for i, record in stripped["clients"].items():
            diagnostic = record.pop("direction_diagnostic")
            self.assertEqual(diagnostic["layers"], list(NAMES))
            self.assertEqual(diagnostic["layer_cosines"], [0.0] * 3)
            self.assertEqual(record.pop("candidate_direction_diagnostics"), {})
        self.assertEqual(stripped, baseline)
        for k, model in active.models.items():
            for name, p in model.state_dict().items():
                torch.testing.assert_close(p, original.models[k].state_dict()[name], rtol=0, atol=0)
        cached = {i: s.cache for i, s in active.clients.items()}
        packets = {i: active.dispatch(2, i) for i in rates}
        uploads = {i: Upload(deepcopy(p.model), i) for i, p in packets.items()}
        with patch.object(ot_align, "_solve", side_effect=AssertionError("Cached round must not solve")):
            result = active.finish_round(2, packets, uploads)
        self.assertEqual(result["emd_solves"], 0)
        for i, record in result["clients"].items():
            self.assertIs(active.clients[i].cache, cached[i])
            self.assertEqual(record["direction_cosine"], 0.0)
            self.assertEqual(record["direction_diagnostic"]["selected_channels"], [x.tolist() for x in cached[i].selected])

    @torch.no_grad()
    def test_each_candidate_uses_its_own_active_coordinates(self):
        torch.manual_seed(34)
        reference = CIFAR10CNN(width=4, groupnorm=True)
        rates = {1: 0.25, 2: 0.5, 3: 0.75}
        server = ClusFLOTServer(reference, rates, embedding_c=True, active_conv1_direction=True)
        packets = {i: server.dispatch(1, i) for i in rates}
        uploads = {}
        for i, packet in packets.items():
            local = deepcopy(packet.model)
            for p in local.parameters():
                p.add_(torch.randn_like(p) / 10)
            uploads[i] = Upload(local, i)
        server.finish_round(1, packets, uploads)
        # Hold three distinct candidate models; force threshold eligibility only.
        models = deepcopy(server.models)
        for i, state in server.clients.items():
            server.clients[i] = replace(state, costs=(0.0,) * server.window)
        packets = {i: server.dispatch(2, i) for i in rates}
        uploads = {}
        for i, packet in packets.items():
            local = deepcopy(packet.model)
            for p in local.parameters():
                p.add_(torch.randn_like(p) / 10)
            uploads[i] = Upload(local, i)
        with patch.object(ot_align, "_solve", wraps=ot_align._solve) as solve:
            result = server.finish_round(2, packets, uploads)
        self.assertEqual(solve.call_count, 3 * 4 * len(rates))
        self.assertEqual(result["emd_solves"], solve.call_count)
        selections = set()
        for i, record in result["clients"].items():
            self.assertTrue(record["triggered"])
            self.assertEqual(set(record["candidate_direction_diagnostics"]), {0, 1, 2})
            for label, diagnostic in record["candidate_direction_diagnostics"].items():
                selected = tuple(torch.tensor(x) for x in diagnostic["selected_channels"])
                selections.add(tuple(tuple(x) for x in diagnostic["selected_channels"]))
                expected_direction = independent_parts(models[label], reference, selected)
                delta = compact_local_update(uploads[i].model, packets[i].model)
                expected_layers = [float(cosine_similarity(a, b, dim=0, eps=1e-12))
                                   for a, b in zip(delta, expected_direction, strict=True)]
                torch.testing.assert_close(torch.tensor(diagnostic["layer_cosines"]), torch.tensor(expected_layers))
                self.assertAlmostEqual(record["candidate_similarities"][label], sum(expected_layers) / 3, places=6)
            self.assertEqual(record["cluster"], max(record["candidate_similarities"], key=record["candidate_similarities"].get))
        self.assertGreater(len(selections), len(rates))  # Candidate mappings actually differed.

    def test_cli_factory_and_configuration_are_explicit(self):
        reference = CIFAR10CNN(width=4, groupnorm=True)
        rates = {1: 0, 2: 0.5, 3: 0.75}
        for method in ("heterofl", "fedrolex", "mscfl", "subflot"):
            with self.assertRaisesRegex(ValueError, "requires ClusFLOT"):
                _server(method, reference, rates, clusflot_active_conv1_direction=True)
        with self.assertRaises(ValueError):
            ClusFLOTServer(reference, rates, active_conv1_direction=True)
        with self.assertRaises(ValueError):
            ClusFLOTServer(HARCNN(), rates, active_conv1_direction=True)
        with TemporaryDirectory() as directory:
            archive = Path(directory) / "fixture.tar.gz"
            archive.touch()
            base = ["run_cifar_bench.py", "--method", "clusflot", "--scenario", "label-static",
                    "--archive", str(archive), "--device", "cpu", "--active-conv1-direction"]
            for extra in ([], ["--groupnorm"], ["--embedding-c"],
                          ["--groupnorm", "--embedding-classifier-only"],
                          ["--groupnorm", "--embedding-c", "--warmup-rounds", "5"],
                          ["--groupnorm", "--embedding-c", "--method", "heterofl"]):
                with (patch("sys.argv", base + extra), patch("sys.stderr", new_callable=StringIO),
                      self.assertRaises(SystemExit) as failure):
                    run_cifar_bench._args()
                self.assertEqual(failure.exception.code, 2)
            clients = {i: Mock() for i in range(1, 31)}
            argv = base + ["--groupnorm", "--embedding-c", "--sar-lambda", "0.01", "--alpha", "0.7"]
            with (patch("sys.argv", argv), patch.object(run_cifar_bench, "load_cifar10_clients",
                    return_value=(clients, {"partition": "label", "assignment_sha256": "fixture"})),
                  patch.object(run_cifar_bench, "_run") as run):
                run_cifar_bench.main()
            settings = run.call_args.args[5]["method_settings"]
            self.assertTrue(run.call_args.args[0].active_conv1_direction)
            self.assertEqual(settings["anchor_projection_layers"], 3)
            self.assertEqual(settings["direction_layers"], list(NAMES))
            self.assertEqual(settings["warmup_embedding"], "round1_embedding_c")
            self.assertEqual(settings["sar_lambda"], 0.01)
            self.assertEqual(settings["alpha"], 0.7)
