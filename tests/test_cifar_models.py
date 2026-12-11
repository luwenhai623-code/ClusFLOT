from copy import deepcopy
from unittest import TestCase

import torch

from clusflot.baselines.accounting import (
    channel_mask_payload_bytes, conv_linear_training_flops, model_params, model_payload_bytes,
)
from clusflot.baselines.mscfl import MSCFLServer, MSCFLUpload, _prune_trained_model, train_mscfl_client
from clusflot.baselines.slicing import SlicingServer
from clusflot.baselines.subflot import SubFLOTServer
from clusflot.core.server import ClusFLOTServer, Upload
from clusflot.models.prunable_models import CIFAR10CNN, HARCNN, build_submodel, channel_widths, shared_model_state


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

    def test_ot_servers_keep_local_batchnorm_out_of_projection_and_aggregation(self):
        reference = CIFAR10CNN(width=4, local_batchnorm=True)
        self.assertEqual(model_payload_bytes(reference), model_payload_bytes(CIFAR10CNN(width=4)))
        self.assertEqual([norm.num_features for norm in reference.local_norms], [4, 8, 16, 32])
        rates = {1: 0.5, 2: 0.5}
        for server in (ClusFLOTServer(reference, rates, clusters=1), SubFLOTServer(reference, rates)):
            with self.subTest(server=type(server).__name__):
                packets = {client: server.dispatch(1, client) for client in rates}
                uploads = {}
                with torch.no_grad():
                    for client, packet in packets.items():
                        trained = deepcopy(packet.model)
                        for norm in trained.local_norms:
                            norm.weight.fill_(10 * client)
                            norm.running_var.fill_(3 * client)
                            norm.num_batches_tracked.fill_(client)
                        trained.classifier.bias.fill_(client)
                        uploads[client] = Upload(trained, 1)
                server.finish_round(1, packets, uploads)
                aggregate = server.models[0] if isinstance(server, ClusFLOTServer) else server.model
                torch.testing.assert_close(aggregate.classifier.bias, torch.full_like(aggregate.classifier.bias, 1.5))
                for client in rates:
                    model = server.dispatch(2, client).model
                    for norm in model.local_norms:
                        self.assertTrue((norm.weight == 10 * client).all())
                        self.assertTrue((norm.running_var == 3 * client).all())
                        self.assertEqual(norm.num_batches_tracked.item(), client)
                for norm in aggregate.local_norms:
                    self.assertTrue((norm.running_var == 1).all())

    def test_rolling_local_batchnorm_uses_persistent_channel_id(self):
        reference = CIFAR10CNN(width=4, local_batchnorm=True)
        server = SlicingServer(reference, {1: 0.5, 2: 0.5}, rolling=True)
        packets = {client: server.dispatch(1, client) for client in (1, 2)}
        uploads = {}
        for client, packet in packets.items():
            trained = deepcopy(packet.model)
            trained.local_norms[0].running_mean.copy_(torch.tensor([client * 10, client * 10 + 1.0]))
            uploads[client] = Upload(trained, 1)
        server.finish_round(1, packets, uploads)
        for client in (1, 2):
            second = server.dispatch(2, client).model
            torch.testing.assert_close(second.local_norms[0].running_mean, torch.tensor([client * 10 + 1.0, 0.0]))
        torch.testing.assert_close(server.model.local_norms[0].running_mean, torch.zeros(4))

    def test_mscfl_updates_only_selected_channels_from_the_pruned_bn_phase(self):
        reference = CIFAR10CNN(width=4, local_batchnorm=True)
        server = MSCFLServer(reference, {1: 0.5}, clusters=1)
        packet = server.dispatch(1, 1)
        images = torch.rand(4, 3, 32, 32).numpy()
        labels = torch.arange(4).numpy()
        upload, _ = train_mscfl_client(packet.model, (images, labels), "cpu", 0.5,
                                       pre_epochs=1, local_epochs=2, batch_size=2, lr=0.002, seed=42)
        server.finish_round(1, {1: packet}, {1: upload})
        next_model = server.dispatch(2, 1).model
        for full, compact, indices in zip(next_model.local_norms, upload.model.local_norms,
                                          upload.channel_indices, strict=True):
            torch.testing.assert_close(full.running_var[indices], compact.running_var)
            torch.testing.assert_close(full.weight[indices], compact.weight)
            self.assertEqual(full.num_batches_tracked.item(), 4)
        for tensor in shared_model_state(next_model).values():
            self.assertTrue(tensor.isfinite().all())
