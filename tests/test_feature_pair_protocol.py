"""Shared-prefix replay must equal independent scenario runs for every method."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from clusflot.models.prunable_models import CIFAR10CNN
from run_har_bench import METHODS, _model_digest, _server, _write_run
from run_har_smoke import DriftScenario


class FeaturePairProtocolTest(unittest.TestCase):
    def test_all_five_methods_pair_replays_independent_branches(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            self._check_all_methods()
        finally:
            torch.set_num_threads(previous_threads)

    def _check_all_methods(self):
        torch.manual_seed(42)
        initial = CIFAR10CNN(width=4, groupnorm=True)
        rates = {1: 0.0, 2: 0.25, 3: 0.5, 4: 0.75}
        clients = dict.fromkeys(rates)
        scenario = DriftScenario({1: 0, 2: 1, 3: 2, 4: 0}, {2})
        generator = torch.Generator().manual_seed(114)
        arrays = {i: (torch.randn(4, 3, 32, 32, generator=generator),
                      torch.tensor([i, i+1, i+2, i+3]).remainder(10)) for i in clients}
        results = {}
        for shifted, offsets in ((False, scenario.initial_offsets), (True, scenario.post_shift_offsets)):
            results[shifted] = {}
            for i, (images, labels) in arrays.items():
                data = (torch.rot90(images, offsets[i], (-2, -1)), labels)
                results[shifted][i] = (data, data, offsets[i], shifted and i in scenario.shifted_subjects)

        def make_server(method):
            return _server(method, initial, rates, clusflot_alpha=0.7,
                           clusflot_embedding_c=method == "clusflot",
                           clusflot_active_conv1_direction=method == "clusflot",
                           clusflot_cluster_mean_direction=method == "clusflot")[0]

        def model_hashes(server):
            models = server.models if hasattr(server, "models") else {0: server.model}
            return {i: _model_digest(m) for i, m in models.items()}

        with TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            for method in METHODS:
                with self.subTest(method=method):
                    common = dict(method=method, device="cpu", seed=42, batch_size=2,
                                  local_epochs=3, mscfl_pre_epochs=1, lr=0.01,
                                  sar_lambda=0.01, optimizer="sgd", rounds=4, drift_after=2,
                                  vision_fast_path=False)
                    independent = {}
                    for name in ("feature-static", "feature-drift"):
                        server = make_server(method)
                        dest = Path(temp)/method/"independent"/name
                        dest.mkdir(parents=True)
                        _write_run(server, clients, scenario, SimpleNamespace(scenario=name, **common),
                                   results, {}, dest)
                        independent[name] = (json.loads((dest/"summary.json").read_text()),
                            (dest/"clients.jsonl").read_text(), model_hashes(server))

                    static = make_server(method)
                    dest = Path(temp)/method/"paired"/"feature-static"
                    dest.mkdir(parents=True)
                    checkpoint, prefix = _write_run(static, clients, scenario,
                        SimpleNamespace(scenario="feature-static", **common), results, {}, dest, fork_at=2)
                    self.assertEqual(checkpoint.completed_round, 2)
                    self.assertEqual(len(prefix), 2)
                    self.assertEqual((dest/"clients.jsonl").read_text(), independent["feature-static"][1])
                    self.assertEqual(model_hashes(static), independent["feature-static"][2])
                    before_static = model_hashes(static)

                    dest = Path(temp)/method/"paired"/"feature-drift"
                    dest.mkdir(parents=True)
                    _write_run(checkpoint, clients, scenario,
                        SimpleNamespace(scenario="feature-drift", **common), results, {}, dest, prefix=prefix)
                    self.assertEqual((dest/"clients.jsonl").read_text(), independent["feature-drift"][1])
                    self.assertEqual(model_hashes(checkpoint), independent["feature-drift"][2])
                    self.assertEqual(model_hashes(static), before_static, "Branch checkpoint must not alias static state")
                    summary = json.loads((dest/"summary.json").read_text())
                    self.assertEqual(summary["total_emd_solves"], independent["feature-drift"][0]["total_emd_solves"])
                    self.assertEqual(summary["rounds_completed"], 4)


if __name__ == "__main__":
    unittest.main()
