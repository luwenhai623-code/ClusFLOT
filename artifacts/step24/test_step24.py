"""Synthetic tests for the frozen Step 24 receive kernels and actual EMD calls."""
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch
import math
import unittest

from mech24 import convert, frozen, mech23, SWAP, TAU
from clusflot.models.prunable_models import HARCNN, CIFAR10CNN
from run21 import state
from test_mechanism import execute
import torch


def affinity(values):
    """Control only the candidate cosines. The real projections and EMDs still run."""
    def lookup(self, alignment, anchor, reference, origin):
        k = next(k for k, v in self.models.items() if v is reference)
        return values[k], {}
    return lookup


def seed_window(server, selected):
    """Set a known five-point history before a synthetic detector test."""
    server._pending.clear()
    for i, item in server.clients.items():
        server.clients[i] = replace(item, costs=(0. if i in selected else 100.,)*5, reset_round=None)


class Mechanisms24(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(241)
        self.rates = {i: ((i-1) % 4)/4 for i in range(1,9)}

    def fixture(self, variant='base', method='clusflot'):
        server = frozen.Mechanism(HARCNN(width=4), self.rates, method, score='direction')
        convert(server, variant)
        execute(server)
        server.completed_round = 20
        server.participation = dict.fromkeys(self.rates, 20)
        seed_window(server, [1])
        return server

    def observe(self, server, values):
        with patch.object(frozen.Mechanism, '_affinity', affinity(values)):
            return execute(server)['clients'][1]

    def test_confirm2_frozen_tau_flat_score(self):
        initial = frozen.Mechanism(HARCNN(width=4), self.rates, 'clusflot', score='direction')
        old = convert(deepcopy(initial), 'confirm2_cross')
        guard = convert(deepcopy(initial), TAU)
        for server in (old, guard):
            execute(server)
            seed_window(server, [1])
        src = guard.clients[1].cluster
        dst, other = sorted(set(guard.models)-{src})
        values = {src:0., dst:1., other:.5}
        first = self.observe(guard, values)
        prior = self.observe(old, values)
        self.assertEqual(first['cost'], 1.)
        self.assertTrue(prior['deferred'] and first['deferred'])
        self.assertFalse(first['frozen_threshold_used'] or first['proxy_reset_queued'])
        self.assertIsNone(first['same_target'])
        self.assertEqual(guard._pending24, {1:(first['threshold'], dst)})
        self.assertEqual(guard.clients[1].costs, (0.,0.,0.,0.,1.))
        self.assertEqual(state(guard.clients), state(old.clients))
        self.assertEqual(state(guard.models), state(old.models))
        alternate = deepcopy(guard)
        second = self.observe(guard, values)
        miss = self.observe(old, values)
        self.assertEqual(miss['cost'], second['cost'])
        self.assertEqual(miss['cost'], first['cost'])
        self.assertEqual(miss['threshold'], second['standard_threshold'])
        self.assertGreaterEqual(miss['threshold'], second['cost'])
        self.assertFalse(miss['triggered'] or miss['migrated'])
        self.assertEqual(second['threshold'], first['threshold'])
        self.assertTrue(second['eligible'] and second['frozen_threshold_used'])
        self.assertTrue(second['triggered'] and second['confirmed'] and second['same_target'])
        self.assertTrue(second['migrated'] and second['proxy_reset_queued'])
        self.assertEqual(second['cluster'], dst)
        self.assertFalse(second['expired'] or second['deferred'])
        self.assertEqual(guard.clients[1].costs, ())
        self.assertEqual(guard._pending24, {})
        self.assertEqual(guard.dispatch(4,1).alpha, .9)
        self.assertEqual(guard.dispatch(4,1).migration_age, 0)
        switched = self.observe(alternate, {src:0., dst:.5, other:1.})
        self.assertTrue(switched['confirmed'] and switched['migrated'])
        self.assertFalse(switched['same_target'])
        self.assertEqual((switched['previous_target'], switched['cluster']), (dst,other))

    def test_confirm2_frozen_tau_single_round_expiry(self):
        s = self.fixture(TAU)
        src = s.clients[1].cluster
        cross = {k:float(k!=src) for k in s.models}
        p = self.observe(s,cross)
        self.assertTrue(p['deferred'])
        q = self.observe(s,dict.fromkeys(s.models,1.))
        self.assertTrue(q['expired'] and q['frozen_threshold_used'])
        self.assertLessEqual(q['cost'],q['threshold'])
        self.assertEqual(q['threshold'],p['threshold'])
        self.assertFalse(q['proxy_reset_queued'] or q['triggered'] or q['migrated'])
        self.assertIsNone(q['proposal'])
        self.assertEqual(s._pending24,{})
        self.assertNotIn(1,s._pending)
        expected = s._threshold(s.clients[1].costs)
        fresh = self.observe(s,cross)
        self.assertEqual(fresh['standard_threshold'], expected)
        self.assertEqual(fresh['threshold'], expected)
        self.assertNotEqual(expected, p['threshold'])
        self.assertFalse(fresh['frozen_threshold_used'] or fresh['confirmed'] or fresh['expired'])
        self.assertIsNone(fresh['previous_target'])

    def test_confirm2_frozen_tau_same_cluster_unchanged(self):
        for pending in (False,True):
            with self.subTest(pending=pending):
                s = self.fixture(TAU)
                src = s.clients[1].cluster
                if pending:
                    self.assertTrue(self.observe(s,{k:float(k!=src) for k in s.models})['deferred'])
                # The incumbent wins a three-way tie.
                q = self.observe(s,dict.fromkeys(s.models,0.))
                self.assertTrue(q['triggered'] and q['proxy_reset_queued'])
                self.assertEqual(q['frozen_threshold_used'],pending)
                self.assertFalse(q['migrated'] or q['deferred'] or q['confirmed'] or q['expired'])
                self.assertEqual(q['proposal'],src)
                self.assertIsNone(q['same_target'])
                self.assertEqual(s.clients[1].costs,())
                self.assertNotIn(1,s._pending24)
                self.assertIn(1,s._pending)
                self.assertEqual(s.dispatch(s.completed_round+1,1).migration_age,0)

    def test_r21_swap_policy_switch(self):
        for method in ('clusflot','prefix'):
            with self.subTest(method=method):
                s = self.fixture(method=method)
                seed_window(s,s.clients)
                swap = convert(deepcopy(s),SWAP)
                match = mech23.convert(deepcopy(s),'min_nonsrc_matched')
                self.assertEqual(state(swap),state(s))
                with patch.object(frozen.Mechanism,'_affinity',affinity({0:.6,1:.2,2:.2})):
                    base, intervention, prior = map(execute,(s,swap,match))
                self.assertEqual(intervention,prior)
                self.assertEqual(state(swap),state(match))
                moves = []
                for i,p in intervention['clients'].items():
                    source = p['source_cluster']
                    residuals = p['candidate_residuals']
                    moves.append(p['migrated'])
                    self.assertEqual(p['migrated'],base['clients'][i]['migrated'])
                    dest = min((k for k in residuals if k!=source), key=residuals.get)
                    self.assertEqual(p['cluster'], dest if p['migrated'] else source)
                self.assertTrue(any(moves) and not all(moves))
                # Reopen detector eligibility in this synthetic test to exercise
                # the rule switch immediately, including a tie won by the source.
                seed_window(swap,swap.clients)
                seed_window(match,match.clients)
                directional = deepcopy(swap)
                directional.__class__ = frozen.Mechanism
                with patch.object(frozen.Mechanism,'_affinity',affinity(dict.fromkeys(s.models,0.))):
                    result = execute(swap)
                    self.assertEqual(result, execute(directional))
                    self.assertTrue(all(p['triggered'] and not p['migrated']
                                        for p in result['clients'].values()))
                    self.assertTrue(all(p['migrated'] for p in execute(match)['clients'].values()))
                self.assertEqual(state(directional),state(swap))

    def test_k_misspec_clusters_and_emd(self):
        # execute() wraps the actual POT solver and reconciles each call to the
        # server and per-client counters. R6 and R7 test both overlaps with P.
        for model,H in ((HARCNN(width=4),2),(CIFAR10CNN(width=4,groupnorm=True),4)):
            for k in (2,4):
                for m in ('clusflot','prefix'):
                    with self.subTest(model=type(model).__name__,K=k,method=m):
                        server = frozen.Mechanism(deepcopy(model),self.rates,m)
                        server.cluster_count = k
                        A = B = emds = 0
                        for t in range(1,8):
                            if t in (6,7):
                                seed_window(server,[1,4])
                            out = execute(server)
                            self.assertEqual(set(out['cluster_sizes']),set(range(k)))
                            self.assertEqual(sum(out['cluster_sizes'].values()),len(self.rates))
                            if t==1:
                                self.assertEqual(len(server._centroids),k)
                                self.assertTrue(all(out['cluster_sizes'].values()))
                                self.assertTrue(all(p['embedding_diagnostic']['embedding']=='C'
                                                    for p in out['clients'].values()))
                            emds += out['emd_solves']
                            for p in out['clients'].values():
                                alarm = p['triggered'] and p['ot_active']
                                A += int(alarm)
                                B += int(alarm and p['scheduled'])
                        N = len(self.rates) if m=='clusflot' else 0
                        self.assertEqual((A,B),(4,2) if N else (0,0))
                        self.assertEqual(emds,H*(N*math.ceil(7/server.cache_period)+k*A-B))


if __name__=='__main__':
    unittest.main()
