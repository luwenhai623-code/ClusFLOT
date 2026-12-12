"""CPU synthetic Step 23 intervention checks. No dataset or optimizer needed."""
import sys
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/'frozen'), str(ROOT/'frozen/runtime')]
import torch
from clusflot.core.server import Upload, _weighted_aggregate
from clusflot.core.ot_align import ot_align_upload, _project_model
from clusflot.models.prunable_models import CIFAR10CNN, HARCNN
from mechanism import Mechanism
from mech23 import convert, _confirm, _non_source
from run21 import state
from test_mechanism import execute, synthetic


def force(server, ids):
    """Set history only in the synthetic fixture. Force exactly ids to alarm."""
    server._pending.clear()
    for i, old in list(server.clients.items()):
        server.clients[i] = replace(old, costs=(0. if i in ids else 100.,)*5, reset_round=None)


def scripted_affinity(values):
    def score(self, alignment, anchor, reference, origin):
        return next((values[k], {}) for k, v in self.models.items() if v is reference)
    return score


class Mechanisms23(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        torch.set_num_threads(1)
        self.rates = {i: ((i-1) % 4)/4 for i in range(1, 9)}

    def fixture(self, model=None, method='clusflot'):
        s = Mechanism(model or HARCNN(width=4), self.rates, method)
        execute(s)  # frozen test helper checks emd Solves against actual POT calls
        # Jump over intervening rounds in this synthetic cache fixture.
        s.completed_round = 20
        s.participation = dict.fromkeys(s.clients, 20)
        force(s, [1, 3])
        return s

    def fork(self, s, variant, **kwargs):
        branch = convert(deepcopy(s), variant, **kwargs)
        self.assertEqual(state(branch), state(s))
        return branch

    def test_refresh_switch(self):
        for model, H in ((HARCNN(width=4), 2), (CIFAR10CNN(width=4, groupnorm=True), 4)):
            s = self.fixture(model)
            on, off = (self.fork(s, 'base', scheduled=b) for b in [True, False])
            ref, left, right = map(execute, (s, on, off))
            self.assertEqual(ref, left)
            self.assertEqual(state(s), state(on))
            self.assertEqual(left['emd_solves'], H*(8+2*2))
            self.assertEqual(right['emd_solves'], H*(2*3))
            for i, rec in left['clients'].items():
                other = right['clients'][i]
                self.assertTrue(rec['scheduled'])
                self.assertFalse(other['scheduled'])
                self.assertEqual(rec['triggered'], i in (1, 3))
                for key in ('triggered', 'cost', 'cluster', 'candidate_residuals',
                            'candidate_similarities', 'proxy_reset_queued'):
                    self.assertEqual(rec[key], other[key])

    def test_non_source_and_matching(self):
        for method in ('clusflot', 'prefix'):
            s = self.fixture(method=method)
            force(s, s.clients)
            matched = self.fork(s, 'min_nonsrc_matched')
            all_move = self.fork(s, 'min_nonsrc_all')
            with patch.object(Mechanism, '_affinity', scripted_affinity([.5, .1, .1])):
                ref, primary, other = map(execute, (s, matched, all_move))
                for i, r in ref['clients'].items():
                    m, a = primary['clients'][i], other['clients'][i]
                    self.assertTrue(r['triggered'] and m['triggered'] and a['triggered'])
                    for new in (m, a):
                        self.assertEqual(r['candidate_residuals'], new['candidate_residuals'])
                        self.assertEqual(r['candidate_similarities'], new['candidate_similarities'])
                        self.assertTrue(new['proxy_reset_queued'])
                    costs = dict(r['candidate_residuals'])
                    del costs[r['source_cluster']]
                    best = min(costs, key=costs.get)
                    self.assertEqual(r['migrated'], m['migrated'])
                    self.assertEqual(m['cluster'], best if r['migrated'] else r['source_cluster'])
                    self.assertEqual(a['cluster'], best)
                force(matched, matched.clients)
                self.assertTrue(all(p['migrated'] for p in execute(matched)['clients'].values()))
        ties = {2: .3, 0: .3, 1: .3}
        self.assertEqual(_non_source('min_nonsrc_matched', 21, 2, ties, ties), 2)
        self.assertEqual(_non_source('min_nonsrc_matched', 22, 2, ties, ties), 0)

    def test_deferral_then_confirmation(self):
        s = self.fixture()
        force(s, [])
        execute(s)
        force(s, [1])
        original = s.clients[1].cluster
        first, second = sorted(set(s.models)-{original})
        for variant in ('confirm2_cross', 'confirm2_margin005'):
            branch = self.fork(s, variant)
            sims = {first:.91, original:.89, second:.80}
            with patch.object(type(branch), '_affinity', scripted_affinity(sims)):
                p = execute(branch)['clients'][1]
            self.assertTrue(p['triggered'] and p['deferred'] and not p['migrated'])
            self.assertEqual(p['pending_target'], first)
            self.assertFalse(p['proxy_reset_queued'])
            self.assertEqual(branch.clients[1].costs, (0.,)*4+(p['cost'],))
            self.assertEqual(branch.dispatch(23, 1).alpha, .5)
            self.assertEqual(branch.dispatch(23, 1).migration_age, 3)
            alternate = deepcopy(branch)
            force(alternate, [])
            expired = execute(alternate)['clients'][1]
            self.assertEqual(expired['previous_target'], first)
            self.assertNotIn(1, alternate._deferred23)
            sims = {first:-.7, original:-1., second:-.1}
            with patch.object(type(branch), '_affinity', scripted_affinity(sims)):
                q = execute(branch)['clients'][1]
            self.assertTrue(q['confirmed'] and q['migrated'] and q['proxy_reset_queued'])
            self.assertEqual(q['previous_target'], first)
            self.assertEqual(q['cluster'], second)
            self.assertEqual(branch.clients[1].costs, ())
            self.assertEqual(branch.dispatch(24, 1).alpha, .9)
            self.assertEqual(branch.dispatch(24, 1).migration_age, 0)

    def test_same_source_and_exploratory_margin(self):
        s = self.fixture()
        force(s, [1])
        source = s.clients[1].cluster
        guarded = self.fork(s, 'confirm2_cross')
        sims = {k:(.3 if k == source else .1) for k in s.models}
        with patch.object(type(guarded), '_affinity', scripted_affinity(sims)):
            p = execute(guarded)['clients'][1]
        self.assertTrue(p['triggered'] and p['proxy_reset_queued'] and not p['deferred'])
        self.assertEqual(guarded.dispatch(22, 1).alpha, .9)
        sims = {0: .0, 1:.05, 2:-.1}
        self.assertEqual(_confirm('confirm2_cross', 0, sims, None)[0], 0)
        self.assertEqual(_confirm('confirm2_margin005', 0, sims, None)[0], 1)

    @torch.no_grad()
    def test_dense_common_initialization_and_full_aggregation(self):
        initial = HARCNN(width=4)
        ref = Mechanism(initial, self.rates, 'clusflot')
        dense = self.fork(ref, 'dense')
        packs = {i:ref.dispatch(1, i) for i in ref.clients}
        self.assertEqual(state(packs), state({i:dense.dispatch(1, i) for i in dense.clients}))
        ups = synthetic(packs, 1)
        a = ref.finish_round(1, packs, ups)
        b = dense.finish_round(1, packs, deepcopy(ups))
        groups = {k:[] for k in dense.models}
        for i, p in b['clients'].items():
            self.assertEqual(p['embedding_diagnostic'], a['clients'][i]['embedding_diagnostic'])
            self.assertEqual(p['cluster'], a['clients'][i]['cluster'])
            self.assertEqual(p['direction_diagnostic']['coordinate_rule'], 'dense')
            lifted, cache, _ = ot_align_upload(ups[i].model, initial, sparse=False)
            groups[p['cluster']].append(Upload(lifted, ups[i].samples))
            expected = _project_model(dense.models[p['cluster']], ups[i].model, cache,
                                      downlink=True, hard_downlink=False, alpha=.5)
            self.assertEqual(state(expected), state(dense.dispatch(2, i).model))
        for k, members in groups.items():
            self.assertEqual(state(_weighted_aggregate(initial, members)), state(dense.models[k]))

    def test_guards(self):
        s = Mechanism(HARCNN(width=4), self.rates, 'clusflot')
        with self.assertRaises(ValueError):
            convert(s, 'min_nonsrc_matched')
        with self.assertRaises(ValueError):
            convert(s, 'base', scheduled=True)
        with self.assertRaises(ValueError):
            convert(self.fixture(), 'dense')
        with self.assertRaises(ValueError):
            convert(self.fixture(), 'confirm2_cross', scheduled=False)


if __name__ == '__main__':
    unittest.main(verbosity=2)
