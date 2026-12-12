"""Offline unit tests using synthetic uploads. No forward pass or training."""
from copy import deepcopy
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "runtime"))
import torch
from clusflot.baselines.mscfl import MSCFLServer, MSCFLUpload
from clusflot.baselines.slicing import SlicingServer
from clusflot.core.server import Upload
from clusflot.models.prunable_models import (
    HARCNN, CIFAR10CNN, build_submodel, channel_widths, retained_channel_widths,
)
from partial_baselines import build


@torch.no_grad()
def packets(server, t, ids, shifts=None):
    dispatches = {i: server.dispatch(t, i) for i in ids}
    uploads = {}
    for i, p in dispatches.items():
        if isinstance(server, MSCFLServer):
            offset = (shifts or {}).get(i, 0)
            indices = tuple((torch.arange(n) + offset).remainder(w).sort().values
                            for w, n in zip(channel_widths(p.model),
                                            retained_channel_widths(p.model, p.rho), strict=True))
            local = build_submodel(p.model, p.rho, channel_indices=indices)
            upload = MSCFLUpload(local, i, indices)
        else:
            upload = Upload(deepcopy(p.model), i)
        for value in upload.model.parameters():
            value.fill_(i + 10*t)
        uploads[i] = upload
    return dispatches, uploads


class PartialBaselines(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.rates = {i: ((i - 1) % 4) / 4 for i in range(1, 31)}

    def same_model(self, x, y):
        for name, tensor in x.state_dict().items():
            self.assertTrue(torch.equal(tensor, y.state_dict()[name]), name)

    def test_full_matches_original(self):
        rates = {i: self.rates[i] for i in range(1, 9)}
        for model in (HARCNN(4), CIFAR10CNN(4, groupnorm=True)):
            for method in ("mscfl", "heterofl"):
                partial = build(method, model, rates)
                original = (MSCFLServer(model, rates) if method == "mscfl" else
                            SlicingServer(model, rates, rolling=False))
                for t in range(1, 5):
                    offsets = {i: (i if t == 3 else 0) for i in rates}
                    ds, us = packets(partial, t, reversed(rates), offsets)
                    ds0, us0 = packets(original, t, rates, offsets)
                    for i in rates:
                        self.same_model(ds[i].model, ds0[i].model)
                    a, b = partial.finish_round(t, ds, us), original.finish_round(t, ds0, us0)
                    for k, value in b.items():
                        if k != "clients":
                            self.assertEqual(a[k], value)
                    for i, rc in b["clients"].items():
                        self.assertEqual({k: a["clients"][i][k] for k in rc}, rc)
                    if method == "mscfl":
                        for c in range(3):
                            self.same_model(partial.models[c], original.models[c])
                    else:
                        self.same_model(partial.model, original.model)

    def test_heterofl_observed_coordinates(self):
        server = build("heterofl", HARCNN(4), self.rates)
        untouched = server.model.features[0].bias[2:].detach().clone()
        out = server.finish_round(1, *packets(server, 1, [4, 3]))
        self.assertEqual(set(out["clients"]), {3, 4})
        self.assertEqual(out["cluster_sizes"], {0: 2})
        values = server.model.features[0].bias
        self.assertAlmostEqual(values[0].item(), (4*14 + 3*13) / 7, places=5)
        self.assertEqual(values[1].item(), 13)
        self.assertTrue(torch.equal(values[2:], untouched))
        server.finish_round(2, *packets(server, 2, [1]))
        out = server.finish_round(3, *packets(server, 3, [4]))
        self.assertFalse(out["clients"][4]["first_seen"])
        self.assertEqual(server.model.features[0].bias.tolist(), [34., 21., 21., 21.])

    def test_absence_empty_clusters_and_alarm_age(self):
        server = build("mscfl", HARCNN(4), self.rates)
        first = server.finish_round(1, *packets(server, 1, [4, 6, 7]))
        self.assertEqual(set(first["partial"]["seen_assignments"]), {4, 6, 7})
        self.assertFalse(first["reclustered"])
        old = deepcopy(server.models)
        other = first["clients"][6]["cluster"]
        second = server.finish_round(2, *packets(server, 2, [6]))
        self.assertEqual(second["cluster_sizes"][other], 1)
        for k in range(3):
            if k != other:
                self.same_model(server.models[k], old[k])
        self.assertNotIn(4, server._hamming)
        ds, us = packets(server, 3, [4, 8])
        self.assertEqual(ds[8].cluster, 0)
        self.same_model(ds[8].model, server.models[0])
        third = server.finish_round(3, ds, us)
        self.assertEqual(third["partial"]["first_seen"], [8])
        self.assertTrue(third["partial"]["cold_recluster"])
        self.assertFalse(third["partial"]["alarm_recluster"])
        self.assertFalse(third["clients"][8]["migrated"])
        self.assertFalse(third["clients"][4]["eligible"])
        self.assertEqual(third["clients"][4]["hamming_distance"], 0)
        server.finish_round(4, *packets(server, 4, [6]))
        fifth = server.finish_round(5, *packets(server, 5, [4], {4: 1}))
        p = fifth["clients"][4]
        self.assertEqual((p["previous_active_round"], p["hamming_distance"], p["threshold"]), (3, 4, 0))
        self.assertTrue(p["eligible"] and p["triggered"])
        self.assertTrue(fifth["partial"]["alarm_recluster"])
        self.assertFalse(fifth["partial"]["cold_recluster"])

    def test_seen_pool_and_inactive_moves(self):
        server = build("mscfl", HARCNN(4), self.rates)
        rng = random.Random(412)
        labels, counts = {}, {}
        inactive_moves = 0
        for t in range(1, 41):
            ids = rng.sample(list(self.rates), 18)
            shifts = {i: rng.randrange(8) for i in ids}
            ds, us = packets(server, t, ids, shifts)
            for i in ids:
                self.assertEqual(ds[i].cluster, labels.get(i, 0))
            out = server.finish_round(t, ds, us)
            events = out["partial"]
            self.assertEqual(set(out["clients"]), set(ids))
            self.assertEqual(sum(out["cluster_sizes"].values()), 18)
            self.assertEqual(set(events["first_seen"]), set(ids)-labels.keys())
            seen = events["seen_assignments"]
            self.assertEqual(set(seen), set(ids) | labels.keys())
            expected = {i: (labels[i], seen[i]) for i in labels.keys()-set(ids) if labels[i] != seen[i]}
            self.assertEqual(events["inactive_moves"], len(expected))
            self.assertEqual({x["client"]: (x["source_cluster"], x["cluster"])
                              for x in events["inactive_changes"]}, expected)
            inactive_moves += len(expected)
            for i in ids:
                p = out["clients"][i]
                self.assertEqual(p["migrated"], i in labels and labels[i] != seen[i])
                self.assertEqual(p["eligible"], counts.get(i, 0) >= 2)
                counts[i] = counts.get(i, 0) + 1
            labels = dict(seen)
        self.assertGreater(inactive_moves, 0)

    def test_invalid_rosters(self):
        for method in ("mscfl", "heterofl"):
            s = build(method, HARCNN(4), self.rates)
            ds, us = packets(s, 1, [1, 2, 3])
            with self.assertRaises(ValueError):
                s.finish_round(1, ds, {1: us[1]})
            with self.assertRaises(ValueError):
                s.finish_round(2, ds, us)
            self.assertEqual(s.completed_round, 0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
