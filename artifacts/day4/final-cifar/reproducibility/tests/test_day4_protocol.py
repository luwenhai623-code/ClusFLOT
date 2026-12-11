import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from clusflot.core.client import _loader
from clusflot.core.server import Dispatch
from clusflot.models.prunable_models import CIFAR10CNN
from run_har_bench import _gradual_results, _one_client


class Day4ProtocolTest(unittest.TestCase):
    def test_tensor_batches_preserve_seeded_minibatch_order(self):
        arrays = torch.arange(33.0).reshape(-1, 3, 1, 1), torch.arange(11)
        reference = _loader(arrays, 4, seed=43)
        batched = _loader(arrays, 4, seed=43, tensor_device=torch.device("cpu"))
        for _ in range(3):
            for (actual, labels), (expected, expected_labels) in zip(batched, reference, strict=True):
                torch.testing.assert_close(labels, expected_labels)
                torch.testing.assert_close(actual, expected)

    def test_gradual_remapping_nests_exact_fractions_per_split(self):
        windows = torch.zeros(20, 9, 128)
        labels = torch.zeros(20, dtype=torch.long)
        original = {i: ((windows, labels), (windows, labels), 0, False) for i in (1, 2)}
        remapped = (windows, torch.ones_like(labels))
        shifted = {1: (remapped, remapped, 1, True), 2: original[2]}
        stages = _gradual_results(original, shifted, {1})
        for split in (0, 1):
            previous = torch.zeros_like(labels).bool()
            for stage in range(6):
                selected = stages[stage][1][split][1].bool()
                self.assertEqual(selected.sum().item(), 4 * stage)
                self.assertTrue(torch.all(selected[previous]))
                self.assertIs(stages[stage][2][split][1], labels)
                previous = selected

    def test_shared_runner_passes_sgd_settings_to_every_local_training_phase(self):
        arrays = torch.ones(4, 3, 32, 32), torch.arange(4)
        packet = Dispatch(CIFAR10CNN(width=4, local_batchnorm=True), 0, 0.0, 0.5, 3)
        for method in ("clusflot", "subflot", "heterofl", "mscfl"):
            with self.subTest(method=method), patch("torch.optim.SGD", wraps=torch.optim.SGD) as optimizer:
                args = SimpleNamespace(method=method, device="cpu", seed=42, batch_size=2,
                                       local_epochs=3, mscfl_pre_epochs=1, lr=0.02,
                                       sar_lambda=0.01, optimizer="sgd")
                _one_client(packet, arrays, arrays, round_id=1, client_id=1, args=args)
                self.assertEqual(optimizer.call_count, 2 if method == "mscfl" else 1)
                for call in optimizer.call_args_list:
                    self.assertEqual(call.kwargs, {"lr": 0.02, "momentum": 0.9, "weight_decay": 5e-4})


if __name__ == "__main__":
    unittest.main()
