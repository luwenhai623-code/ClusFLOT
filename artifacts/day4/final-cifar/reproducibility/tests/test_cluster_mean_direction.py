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
from clusflot.models.prunable_models import CIFAR10CNN, HARCNN
import run_cifar_bench
from run_har_bench import _server


NAMES = ("features.0", "features.9", "classifier")
INDICES = (0, 3, 4)


def manual_direction(model, mean_model, selections):
    values = []
    for index, name in zip(INDICES, NAMES, strict=True):
        layer, anchor = model.get_submodule(name), mean_model.get_submodule(name)
        weight, bias = layer.weight - anchor.weight, layer.bias - anchor.bias
        if index < 4:
            weight = weight.index_select(0, selections[index])
            bias = bias.index_select(0, selections[index])
        if index:
            weight = weight.index_select(1, selections[index - 1])
        values.append(torch.cat((weight.flatten(), bias.flatten())))
    return values


class ClusterMeanDirectionTest(TestCase):
    @torch.no_grad()
    def test_mean_is_equal_per_cluster_including_empty_and_is_a_snapshot(self):
        models = {8: CIFAR10CNN(width=4, groupnorm=True),
                  1: CIFAR10CNN(width=4, groupnorm=True),
                  4: CIFAR10CNN(width=4, groupnorm=True)}
        # Model 8 may have no clients; it must still receive exactly 1/3 weight.
        for label, value in ((1, 0.0), (4, 3.0), (8, 9.0)):
            for p in models[label].parameters():
                p.fill_(value)
        mean_model = module._equal_cluster_mean(models)
        for p in mean_model.parameters():
            torch.testing.assert_close(p, torch.full_like(p, 4.0), rtol=0, atol=0)
        for p in models[8].parameters():
            p.add_(100)
        for p in mean_model.parameters():
            torch.testing.assert_close(p, torch.full_like(p, 4.0), rtol=0, atol=0)
        reverse = {label: models[label] for label in reversed(models)}
        expected = module._equal_cluster_mean(models)
        actual = module._equal_cluster_mean(reverse)
        for a, b in zip(actual.parameters(), expected.parameters(), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            module._equal_cluster_mean({})

    @torch.no_grad()
    def test_centered_directions_sum_to_zero_and_ignore_common_parameter_shift(self):
        torch.manual_seed(51)
        models = {k: CIFAR10CNN(width=4, groupnorm=True).double() for k in range(3)}
        mean_model = module._equal_cluster_mean(models)
        old = {k: module._aligned_update(m, mean_model, layer_indices=INDICES) for k,m in models.items()}
        for layers in zip(*old.values(), strict=True):
            torch.testing.assert_close(sum(layers), torch.zeros_like(layers[0]), rtol=0, atol=1e-14)
        shifts = {name: torch.randn_like(value) * 4 for name, value in models[0].named_parameters()}
        shifted = deepcopy(models)
        for model in shifted.values():
            for name, value in model.named_parameters():
                value.add_(shifts[name])
        new_mean = module._equal_cluster_mean(shifted)
        for label, model in shifted.items():
            new = module._aligned_update(model, new_mean, layer_indices=INDICES)
            for a,b in zip(old[label], new, strict=True):
                torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-14)

    @torch.no_grad()
    def test_r1_exact_and_single_cluster_falls_back_after_training(self):
        torch.manual_seed(52)
        reference = CIFAR10CNN(width=4, groupnorm=True)
        rates = {1: 0, 2: 0.25, 3: 0.5, 4: 0.75}
        for clusters in (1, 3):
            old = ClusFLOTServer(reference, rates, clusters=clusters, embedding_c=True,
                                active_conv1_direction=True, alpha=0.7)
            new = ClusFLOTServer(reference, rates, clusters=clusters, embedding_c=True,
                                active_conv1_direction=True, cluster_mean_direction=True, alpha=0.7)
            for round_id in range(1, 3 if clusters == 1 else 2):
                a = {i: old.dispatch(round_id, i) for i in rates}
                b = {i: new.dispatch(round_id, i) for i in rates}
                uploads = {}
                for i, packet in a.items():
                    local = deepcopy(packet.model)
                    for p in local.parameters():
                        p.add_(torch.randn_like(p) / 30)
                    uploads[i] = Upload(local, i)
                baseline = old.finish_round(round_id, a, uploads)
                with (patch.object(module, "_equal_cluster_mean", side_effect=AssertionError("K=1 uses W0")),
                      patch.object(ot_align, "_solve", wraps=ot_align._solve) as solve):
                    result = new.finish_round(round_id, b, uploads)
                self.assertEqual(solve.call_count, 16 if round_id == 1 else 0)
                stripped = deepcopy(result)
                for record in stripped["clients"].values():
                    self.assertEqual(record.pop("direction_reference_diagnostic"), {
                        "type": "initial_model_fallback", "cluster_count": 1,
                        "frozen_before_aggregation": True})
                self.assertEqual(stripped, baseline)
                for label in old.models:
                    for name, value in old.models[label].state_dict().items():
                        torch.testing.assert_close(value, new.models[label].state_dict()[name], rtol=0, atol=0)

    @torch.no_grad()
    def test_source_and_all_candidates_share_one_frozen_mean_and_own_cache(self):
        torch.manual_seed(53)
        reference = CIFAR10CNN(width=4, groupnorm=True)
        rates = {1: 0.25, 2: 0.5, 3: 0.75}
        server = ClusFLOTServer(reference, rates, embedding_c=True, active_conv1_direction=True,
                               cluster_mean_direction=True)
        packets = {i: server.dispatch(1, i) for i in rates}
        uploads = {}
        for i, packet in packets.items():
            local = deepcopy(packet.model)
            for p in local.parameters():
                p.add_(torch.randn_like(p) / 10)
            uploads[i] = Upload(local, 10 ** i)
        server.finish_round(1, packets, uploads)
        models = deepcopy(server.models)
        expected_mean = deepcopy(models[0])
        for name, parameter in expected_mean.named_parameters():
            parameter.copy_(sum(dict(models[k].named_parameters())[name] for k in range(3)) / 3)
        for i, state in server.clients.items():
            server.clients[i] = replace(state, costs=(0.0,) * server.window)
        packets = {i: server.dispatch(2, i) for i in rates}
        uploads = {}
        for i, packet in packets.items():
            local = deepcopy(packet.model)
            for p in local.parameters():
                p.add_(torch.randn_like(p) / 10)
            uploads[i] = Upload(local, 10 ** i)
        with (patch.object(module, "_equal_cluster_mean", wraps=module._equal_cluster_mean) as mean_call,
              patch.object(module, "_aligned_update", wraps=module._aligned_update) as directions,
              patch.object(ot_align, "_solve", wraps=ot_align._solve) as solve):
            result = server.finish_round(2, packets, uploads)
        self.assertEqual(mean_call.call_count, 1)
        self.assertEqual(solve.call_count, 3 * 4 * len(rates))
        anchors = [call.args[1] for call in directions.call_args_list]
        self.assertEqual(len(anchors), 4 * len(rates))
        self.assertTrue(all(value is anchors[0] for value in anchors))
        for name, value in expected_mean.state_dict().items():
            torch.testing.assert_close(value, anchors[0].state_dict()[name])
        for i, record in result["clients"].items():
            self.assertTrue(record["triggered"])
            self.assertEqual(record["direction_reference_diagnostic"], {
                "type": "cluster_mean", "cluster_count": 3, "frozen_before_aggregation": True})
            local_delta = [torch.cat(((uploads[i].model.get_submodule(n).weight - packets[i].model.get_submodule(n).weight).flatten(),
                                     (uploads[i].model.get_submodule(n).bias - packets[i].model.get_submodule(n).bias).flatten())) for n in NAMES]
            entries = [(record["source_cluster"], record["direction_diagnostic"], record["direction_cosine"])]
            entries += [(k, d, record["candidate_similarities"][k]) for k,d in record["candidate_direction_diagnostics"].items()]
            for label, d, score in entries:
                selected = tuple(torch.tensor(x) for x in d["selected_channels"])
                expected = manual_direction(models[label], expected_mean, selected)
                cosines = [float(cosine_similarity(a,b,dim=0,eps=1e-12)) for a,b in zip(local_delta, expected, strict=True)]
                torch.testing.assert_close(torch.tensor(d["layer_cosines"]), torch.tensor(cosines))
                self.assertAlmostEqual(score, sum(cosines)/3, places=6)

    def test_cli_factory_and_config_are_explicit_and_default_is_unchanged(self):
        model = CIFAR10CNN(width=4, groupnorm=True)
        rates = {1: 0, 2: 0.5, 3: 0.75}
        for method in ("heterofl", "fedrolex", "mscfl", "subflot"):
            with self.assertRaisesRegex(ValueError, "requires ClusFLOT"):
                _server(method, model, rates, clusflot_cluster_mean_direction=True)
        for kwargs in ({}, {"embedding_c": True}):
            with self.assertRaises(ValueError):
                ClusFLOTServer(model, rates, cluster_mean_direction=True, **kwargs)
        with self.assertRaises(ValueError):
            ClusFLOTServer(HARCNN(), rates, cluster_mean_direction=True, active_conv1_direction=True)
        with TemporaryDirectory() as directory:
            archive = Path(directory)/"fixture.tar.gz"; archive.touch()
            base = ["run_cifar_bench.py", "--method", "clusflot", "--scenario", "label-static",
                    "--archive", str(archive), "--device", "cpu", "--groupnorm", "--embedding-c"]
            with (patch("sys.argv",base+["--cluster-mean-direction"]), patch("sys.stderr",new_callable=StringIO),
                  self.assertRaises(SystemExit) as error):
                run_cifar_bench._args()
            self.assertEqual(error.exception.code, 2)
            configs=[]
            for extra in ([], ["--cluster-mean-direction"]):
                with (patch("sys.argv",base+["--active-conv1-direction","--sar-lambda","0.01","--alpha","0.7"]+extra),
                      patch.object(run_cifar_bench,"load_cifar10_clients",return_value=({i:Mock() for i in range(1,31)}, {"partition":"label","assignment_sha256":"fixture"})),
                      patch.object(run_cifar_bench,"_run") as run):
                    run_cifar_bench.main()
                self.assertEqual(run.call_args.args[0].cluster_mean_direction,bool(extra))
                configs.append(run.call_args.args[5]["method_settings"])
            old,new=configs
            expected=dict(old,cluster_mean_direction=True,
                direction_reference="candidate_cluster_minus_current_equal_cluster_mean_on_same_selected_coordinates",
                direction_cluster_mean_weighting="equal_per_cluster",
                direction_cluster_mean_timing="frozen_at_round_start_before_aggregation",
                direction_single_cluster_reference="initial_model")
            self.assertEqual(new,expected)
            self.assertNotIn("cluster_mean_direction",old)
