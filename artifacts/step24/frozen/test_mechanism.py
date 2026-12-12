"""CPU-only synthetic upload checks. No dataset, optimizer or training is used."""
import json
import sys
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'runtime'))

import ot
import torch
from clusflot.core.server import ClusFLOTServer, Upload, _equal_cluster_mean
from clusflot.core import prefix
from clusflot.core.ot_align import ot_align_upload
from clusflot.models.prunable_models import HARCNN, CIFAR10CNN, build_submodel
from mechanism import Mechanism, _score, _choose


def synthetic(packets, t):
    uploads = {}
    for i, packet in packets.items():
        model = deepcopy(packet.model)
        rng = torch.Generator().manual_seed(t * 100 + i)
        with torch.no_grad():
            for param in model.parameters():
                param.add_(torch.randn(param.shape, generator=rng), alpha=.003)
        uploads[i] = Upload(model, i+1)
    return uploads


def execute(server, active=None):
    t = server.completed_round + 1
    packs = {i: server.dispatch(t, i) for i in (server.clients if active is None else active)}
    with patch.object(ot, 'emd', wraps=ot.emd) as observed:
        out = server.finish_round(t, packs, synthetic(packs, t))
    assert observed.call_count == out['emd_solves'] == sum(p['emd_solves'] for p in out['clients'].values())
    json.dumps(out, allow_nan=False)
    return out


def force_next(server, i):
    server.clients[i] = replace(server.clients[i], costs=(0.,) * 5, reset_round=None)


class MechanismTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(102)
        torch.set_num_threads(1)
        self.rates = {i: ((i-1) % 4) / 4 for i in range(1, 9)}

    def same_model(self, a, b):
        self.assertEqual(list(a.state_dict()), list(b.state_dict()))
        for name, x in a.state_dict().items():
            self.assertTrue(torch.equal(x, b.state_dict()[name]), name)

    def test_step19_bitwise(self):
        for method in ['clusflot', 'prefix']:
            initial = CIFAR10CNN(width=4, groupnorm=True)
            ref = ClusFLOTServer(initial, self.rates, alpha=.7, embedding_c=True,
                                 active_conv1_direction=True, cluster_mean_direction=True)
            ref.prefix_alignment = method == 'prefix'
            ext = Mechanism(initial, self.rates, method)
            for t in range(1, 9):
                if t == 6:
                    for server in [ref, ext]:
                        force_next(server, 4)
                a = {i: ref.dispatch(t, i) for i in ref.clients}
                b = {i: ext.dispatch(t, i) for i in ext.clients}
                for i in a:
                    self.same_model(a[i].model, b[i].model)
                    self.assertEqual(a[i].migration_age, b[i].migration_age)
                    self.assertEqual(a[i].alpha, b[i].alpha)
                uploads = synthetic(a, t)
                expected = ref.finish_round(t, a, uploads)
                actual = ext.finish_round(t, b, deepcopy(uploads))
                for k in ('cluster_sizes', 'emd_solves', 'strategy'):
                    self.assertEqual(expected[k], actual[k])
                for i, old in expected['clients'].items():
                    new = actual['clients'][i]
                    for key, value in old.items():
                        if key == 'embedding_diagnostic':
                            self.assertEqual(value, {k: new[key][k] for k in value})
                        else:
                            self.assertEqual(value, new[key], (t, i, key))
                for k in ref.models:
                    self.same_model(ref.models[k], ext.models[k])
                if t == 6:
                    self.assertTrue(actual['clients'][4]['triggered'])
                if t == 7:
                    self.assertEqual(b[4].alpha, .9)

    def test_scores_and_ties(self):
        self.assertAlmostEqual(_score('composite', .25, -.5), .875)
        self.assertAlmostEqual(_score('direction', .25, -.5), 1.5)
        self.assertAlmostEqual(_score('residual', .25, -.5), .25)
        sims, costs = {2: .1, 0: .8, 1: .5}, {2: .4, 0: .7, 1: .3}
        self.assertEqual([_choose(rule, 2, sims, costs) for rule in ['stay', 'min', 'direction']], [2, 1, 0])
        for rule in ['min', 'direction']:
            ties = dict.fromkeys([2, 0, 1], 1.)
            self.assertEqual(_choose(rule, 2, ties, ties), 2)

    @torch.no_grad()
    def test_har_branches_and_hybrid(self):
        initial = HARCNN(width=4)
        base = Mechanism(initial, self.rates, 'hybrid')
        first = execute(base)
        self.assertEqual(first['emd_solves'], 4)
        for i, p in first['clients'].items():
            self.assertEqual(p['ot_active'], self.rates[i] == .75)
            self.assertEqual(p['emd_solves'], 2 if p['ot_active'] else 0)
            self.assertEqual(p['dispatch_alpha'], .5)
            self.assertEqual(p['direction_diagnostic']['layers'], ['features.0', 'features.3', 'classifier'])
        for i in (3, 4):
            force_next(base, i)
        for rule in ['stay', 'min', 'direction']:
            server = deepcopy(base)
            server.rule = rule
            output = execute(server)
            self.assertEqual(output['emd_solves'], 6)
            for i in (3, 4):
                p = output['clients'][i]
                self.assertTrue(p['triggered'])
                self.assertEqual(len(p['candidate_residuals']), 3)
                self.assertEqual(len(p['candidate_similarities']), 3)
                for k, residual in p['candidate_residuals'].items():
                    align = ot_align_upload if i == 4 else prefix.align
                    self.assertEqual(residual, align(server.clients[i].proxy, base.models[k], sparse=True)[2])
                chosen = _choose(rule, p['source_cluster'], p['candidate_similarities'], p['candidate_residuals'])
                self.assertEqual(p['cluster'], chosen)
                self.assertEqual(server.clients[i].costs, ())
                self.assertEqual(server.dispatch(3, i).alpha, .9)
                self.assertEqual(server.dispatch(3, i).migration_age, 0)
            self.assertFalse(execute(server)['clients'][4]['eligible'])
        self.assertEqual(base.completed_round, 1)

    def test_partial_and_clocks(self):
        rates = {i: ((i - 1) % 4) / 4 for i in range(1, 31)}
        for clock in ('participation', 'round'):
            server = Mechanism(HARCNN(width=4), rates, 'hybrid', partial=True,
                               clock=clock, rule='stay')
            active = list(range(1, 19))
            r1 = execute(server, active)
            self.assertEqual(set(r1['clients']), set(active))
            self.assertEqual(sum(r1['cluster_sizes'].values()), 18)
            self.assertEqual(r1['emd_solves'], 8)
            # Exclude one cluster entirely from the next aggregation.
            smallest = min(r1['cluster_sizes'], key=r1['cluster_sizes'].get)
            keep = [i for i in active if server.clients[i].cluster != smallest]
            old_model = deepcopy(server.models[smallest])
            omitted = set(active) - set(keep)
            states = {i: server.clients[i] for i in omitted}
            r2 = execute(server, keep)
            self.assertEqual(r2['cluster_sizes'][smallest], 0)
            self.same_model(server.models[smallest], old_model)
            for i in omitted:
                self.assertIs(states[i], server.clients[i])
            force_next(server, 4)
            r3 = execute(server, active)
            self.assertTrue(r3['clients'][4]['triggered'])
            mean = _equal_cluster_mean(server.models)
            expected = build_submodel(mean, rates[20], channel_indices=prefix.indices(mean, rates[20]))
            self.same_model(server.dispatch(4, 20).model, expected)
            cohort = list(range(13, 31))
            r4 = execute(server, cohort)
            for i in range(19, 31):
                p = r4['clients'][i]
                self.assertTrue(p['late_join'])
                self.assertFalse(p['eligible'] or p['migrated'])
                self.assertEqual(p['source_cluster'], -1)
                self.assertEqual(p['cluster'], min(p['late_distances'], key=p['late_distances'].get))
                self.assertEqual(p['emd_solves'], 2 if p['ot_active'] else 0)
                self.assertEqual(server.clients[i].costs, (p['cost'],))
            execute(server, cohort)
            r6 = execute(server, active)
            p = r6['clients'][4]
            self.assertTrue(p['reset_applied'])
            self.assertEqual(p['dispatch_alpha'], .9)
            self.assertEqual(p['migration_age'], 0 if clock == 'participation' else 2)
            self.assertEqual(p['scheduled'], clock == 'round')
            self.assertEqual(server.dispatch(7, 4).alpha, .5)

    def test_only_conv_changes_and_scores(self):
        initial = HARCNN(width=4)
        for method in ('clusflot', 'prefix'):
            logs = []
            for center in (True, False):
                result = execute(Mechanism(initial, self.rates, method, center=center))
                logs.append([p['embedding_diagnostic'] for p in result['clients'].values()])
            self.assertEqual([p['input_sha256'] for p in logs[0]], [p['input_sha256'] for p in logs[1]])
            self.assertEqual([p['centered_l2'][1] for p in logs[0]], [p['centered_l2'][1] for p in logs[1]])
            self.assertNotEqual([p['centered_l2'][0] for p in logs[0]], [p['centered_l2'][0] for p in logs[1]])
            for score in ('direction', 'residual', 'composite'):
                r = execute(Mechanism(initial, self.rates, method, score=score))
                for p in r['clients'].values():
                    self.assertEqual(p['cost'], _score(score, p['transport_cost'], p['direction_cosine']))


if __name__ == '__main__':
    unittest.main(verbosity=2)
