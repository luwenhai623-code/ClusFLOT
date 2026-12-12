from unittest import TestCase

import torch
from torch import nn

from clusflot.baselines.mscfl import MSCFLServer, train_mscfl_client
from clusflot.baselines.slicing import SlicingServer
from clusflot.baselines.subflot import SubFLOTServer
from clusflot.core.client import train_client
from clusflot.core.server import ClusFLOTServer, Upload
from clusflot.models.prunable_models import CIFAR10CNN, build_submodel, channel_widths


class GroupNormModelsTest(TestCase):
    def test_groupnorm_preserves_initial_weights_and_rebuilds_each_budget(self):
        torch.manual_seed(20)
        plain = CIFAR10CNN(width=4)
        torch.manual_seed(20)
        reference = CIFAR10CNN(width=4, groupnorm=True).eval()
        self.assertEqual(list(plain.state_dict()), list(reference.state_dict()))
        for name, tensor in plain.state_dict().items():
            torch.testing.assert_close(reference.state_dict()[name], tensor, rtol=0, atol=0)
        self.assertFalse(reference.local_norms)
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            CIFAR10CNN(width=4, groupnorm=True, local_batchnorm=True)

        for rho, width in zip((0.0, 0.25, 0.5, 0.75), (4, 3, 2, 1), strict=True):
            with self.subTest(rho=rho):
                compact = build_submodel(reference, rho)
                self.assertFalse(compact.training)
                self.assertFalse(compact.local_norms)
                self.assertEqual(len(compact.group_norms), 4)
                self.assertEqual(channel_widths(compact), (width, 2 * width, 4 * width, 8 * width))
                for i, norm in zip((0, 3, 6, 9), compact.group_norms, strict=True):
                    self.assertIsInstance(norm, nn.GroupNorm)
                    self.assertEqual(norm.num_groups, 1)
                    self.assertEqual(norm.num_channels, compact.features[i].out_channels)
                    self.assertFalse(norm.affine)
                    self.assertFalse(norm.state_dict())
                self.assertEqual(list(compact.state_dict()), list(reference.state_dict()))

    def test_groupnorm_is_channel_permutation_equivariant_and_uses_population_variance(self):
        model = CIFAR10CNN(width=4, groupnorm=True)
        norm = model.group_norms[0]
        x = torch.linspace(-3, 4, 120, dtype=torch.float64).reshape(2, 4, 3, 5)
        x[0] *= 0.02  # Keep epsilon's effect visible in the expected output variance.
        permutation = torch.tensor([2, 0, 3, 1])
        y = norm(x)
        torch.testing.assert_close(norm(x[:, permutation]), y[:, permutation])
        self.assertFalse(torch.allclose(y[:, permutation], y))
        axes = (1, 2, 3)
        raw_var = x.var(dim=axes, unbiased=False)
        torch.testing.assert_close(y.mean(dim=axes), torch.zeros(2, dtype=y.dtype), atol=1e-12, rtol=0)
        torch.testing.assert_close(y.var(dim=axes, unbiased=False), raw_var / (raw_var + norm.eps))

    def test_groupnorm_runs_between_every_conv_and_relu(self):
        model = CIFAR10CNN(width=4, groupnorm=True)
        sequence = []
        handles = []
        for block, index in enumerate((0, 3, 6, 9)):
            for layer, kind in ((model.features[index], "conv"), (model.group_norms[block], "gn"),
                                (model.features[index + 1], "relu")):
                handles.append(layer.register_forward_hook(
                    lambda _layer, _inputs, _output, k=kind, b=block: sequence.append((b, k))
                ))
        try:
            logits = model(torch.rand(2, 3, 32, 32))
            self.assertEqual(logits.shape, (2, 10))
            logits.square().mean().backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()))
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(sequence, [(b, kind) for b in range(4) for kind in ("conv", "gn", "relu")])

    def test_five_servers_dispatch_train_and_aggregate_the_same_groupnorm_architecture(self):
        reference = CIFAR10CNN(width=4, groupnorm=True)
        rates = {1: 0.0, 2: 0.75}
        arrays = (torch.rand(2, 3, 32, 32), torch.tensor([1, 3]))
        servers = {
            "heterofl": SlicingServer(reference, rates, rolling=False),
            "fedrolex": SlicingServer(reference, rates, rolling=True),
            "mscfl": MSCFLServer(reference, rates, clusters=1),
            "subflot": SubFLOTServer(reference, rates),
            "clusflot": ClusFLOTServer(reference, rates, clusters=1),
        }
        for method, server in servers.items():
            with self.subTest(method=method):
                dispatches = {client: server.dispatch(1, client) for client in rates}
                uploads = {}
                for client, packet in dispatches.items():
                    self.assertEqual(len(packet.model.group_norms), 4)
                    if method == "mscfl":
                        upload, stats = train_mscfl_client(
                            packet.model, arrays, "cpu", packet.rho, pre_epochs=1, local_epochs=2,
                            batch_size=2, lr=0.01, seed=42,
                        )
                    else:
                        model, stats = train_client(
                            packet.model, arrays, "cpu", packet.rho, packet.migration_age,
                            local_epochs=1, batch_size=2, lr=0.01, seed=42,
                        )
                        upload = Upload(model, len(arrays[1]))
                    self.assertGreater(stats["loss"], 0)
                    self.assertFalse(torch.equal(packet.model.classifier.bias, upload.model.classifier.bias))
                    self.assertEqual([norm.num_channels for norm in upload.model.group_norms],
                                     list(channel_widths(upload.model)))
                    uploads[client] = upload
                feedback = server.finish_round(1, dispatches, uploads)
                self.assertEqual(sum(feedback["cluster_sizes"].values()), len(rates))
                next_model = server.dispatch(2, 2).model
                self.assertEqual([norm.num_channels for norm in next_model.group_norms],
                                 list(channel_widths(next_model)))
                self.assertTrue(next_model(arrays[0]).isfinite().all())
