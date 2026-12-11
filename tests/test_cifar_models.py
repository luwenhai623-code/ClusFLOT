from copy import deepcopy
from unittest import TestCase

import torch

from clusflot.baselines.accounting import channel_mask_payload_bytes, conv_linear_training_flops, model_params
from clusflot.baselines.mscfl import MSCFLServer, MSCFLUpload, _prune_trained_model
from clusflot.baselines.slicing import SlicingServer
from clusflot.core.server import Upload
from clusflot.models.prunable_models import CIFAR10CNN, HARCNN, build_submodel, channel_widths


class CIFARModelTest(TestCase):
    def test_four_layers_and_fixed_class_axis_across_budgets(self):
        model = CIFAR10CNN()
        x = torch.rand(2, 3, 32, 32)
        counts = (390986, 220666, 98730, 25178)
        for rate, first_width, params in zip((0.0, 0.25, 0.5, 0.75), (32, 24, 16, 8), counts, strict=True):
            narrow = build_submodel(model, rate)
            self.assertEqual(channel_widths(narrow), tuple(first_width * factor for factor in (1, 2, 4, 8)))
            self.assertEqual(model_params(narrow), params)
            self.assertEqual(narrow(x).shape, (2, 10))
            torch.testing.assert_close(narrow.classifier.bias, model.classifier.bias)
            if not rate:
                torch.testing.assert_close(narrow(x), model(x), atol=0, rtol=0)
        narrow(x).sum().backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in narrow.parameters()))
        self.assertEqual(channel_mask_payload_bytes(model), 60)
        self.assertEqual(conv_linear_training_flops(model), 88488960)
        self.assertEqual(conv_linear_training_flops(HARCNN()), 3098880)

    def test_rolling_scatter_wraps_both_axes_of_deep_convolution(self):
        reference = CIFAR10CNN(width=4)
        server = SlicingServer(reference, {1: 0.5, 2: 0.75}, rolling=True)
        server.completed_round = 31
        packets = {i: server.dispatch(32, i) for i in (1, 2)}
        conv = reference.features[9]
        torch.testing.assert_close(packets[1].model.features[9].weight[0, 0], conv.weight[31, 15])
        torch.testing.assert_close(packets[1].model.features[9].weight[1, 1], conv.weight[0, 0])
        uploads = {}
        with torch.no_grad():
            for i, samples in ((1, 1), (2, 3)):
                model = deepcopy(packets[i].model)
                model.features[9].weight.fill_(4 * i)
                uploads[i] = Upload(model, samples)
        server.finish_round(32, packets, uploads)
        updated = server.model.features[9].weight
        self.assertTrue((updated[31, 15] == 7).all())
        self.assertTrue((updated[6, 6] == 4).all())
        torch.testing.assert_close(updated[26, 10], conv.weight[26, 10], atol=0, rtol=0)

    def test_mscfl_selects_each_full_layer_before_masked_aggregation(self):
        reference = CIFAR10CNN(width=4)
        with torch.no_grad():
            for p in reference.parameters():
                p.zero_()
            reference.features[0].weight[3].fill_(5)
            reference.features[3].weight[7, 0].fill_(10)
            reference.features[3].weight[0, 3].fill_(1)
        local, indices = _prune_trained_model(reference, 0.75)
        self.assertEqual([index.tolist() for index in indices], [[3], [0, 7], list(range(4)), list(range(8))])
        self.assertTrue((local.features[3].weight[1] == 0).all())
        server = MSCFLServer(reference, {1: 0.75}, clusters=1)
        packet = server.dispatch(1, 1)
        with torch.no_grad():
            local.features[3].weight.fill_(2)
        result = server.finish_round(1, {1: packet}, {1: MSCFLUpload(local, 2, indices)})
        updated = server.models[0].features[3].weight
        self.assertEqual(result["clients"][1]["mask_bits"], 60)
        self.assertTrue((updated[7, 3] == 2).all())
        torch.testing.assert_close(updated[7, 0], reference.features[3].weight[7, 0], atol=0, rtol=0)
