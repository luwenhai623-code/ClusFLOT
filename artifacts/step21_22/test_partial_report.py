"""Offline tests for Step 22 reporting, with synthetic events only."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

import partial_report as pr


def observation(t, seq, clock, alarm=False, broken=False):
    n = len(seq)+1
    tick = n if clock == 'participation' else t
    age = 3 if n <= 6 else (n-7 if clock == 'participation' else t-7)
    upcoming = n == 7
    scheduled = (tick-1) % 5 == 0
    score = .8 if alarm else .5
    gamma = min(1., age/3)
    p = dict(ot_active=True, rule='direction', score_kind='composite', clock=clock, clock_value=tick,
             participation=n, first_seen=n == 1, late_join=False, late_distances={}, migration_age=age,
             dispatch_alpha=.9 if upcoming else .7, rho=.75, reset_applied=upcoming and not broken,
             proxy_reset_queued=alarm, training=dict(migration_age=age, gamma_mig=gamma, sar_weight=gamma*.0075),
             eligible=n == 6, triggered=alarm, threshold=.58 if n == 6 else None, cost=score,
             transport_cost=score, direction_cosine=1.-score, source_cluster=1, cluster=1, score_cluster=1,
             candidate_similarities={'0': .1, '1': .8, '2': .7} if alarm else {},
             candidate_residuals={'0': .2, '1': .3, '2': .5} if alarm else {},
             scheduled=scheduled, migrated=False, emd_solves=12 if alarm else (4 if scheduled else 0))
    detail = pr._clock(p, seq, t, 'clusflot', clock, 'fixture')
    return dict(round=t, count=n, alarm=alarm, **detail)


def mock_cell(folder, rep, method, variant):
    """Synthetic data only. The production replay and roster locks are tested separately."""
    rows, events, hc = [], [], []
    history = {i: [] for i in pr.IDS}
    for t in range(1, 41):
        group = {}
        for n in range(18):
            i = str(1+(n+t) % 30)
            count = len(history[i])+1
            active_ot = method == 'clusflot' or (method == 'hybrid' and int(i) % 4 == 0)
            refresh = active_ot and count % 5 == 1
            p = dict(round=t, client=int(i), shift=int(i) % 3 == 0, rho=.75, count=count, first=count == 1,
                     pre=.5, post=t/100, eligible=count > 5, alarm=False, move=False, ot=active_ot,
                     scheduled=count%5 == 1, refresh=refresh, emd=4*refresh, reset=False,
                     plan_age_rounds=2 if active_ot else None, plan_age_visits=1 if active_ot else None,
                     age=3, gap=1)
            events.append(p)
            history[i].append(p)
            group[i] = p
        rows.append(dict(round=t, **pr._round_values(group), server_s=.1, emd=sum(p['emd'] for p in group.values())))
        if method == 'mscfl':
            hc.append(dict(round=t, recluster=False, cold_only=False, alarm_only=False, both=False, inactive_moves=0))
    return rows, events, hc, history


class PartialReport(unittest.TestCase):
    def test_clock_gap_and_pending_reset(self):
        for clock, age in [('participation', 0), ('round', 3)]:
            seq = []
            for t in range(1,7):
                seq.append(observation(t, seq, clock, t == 6))
            self.assertEqual(seq[-1]['emd'], 12)
            row = observation(10, seq, clock)
            self.assertEqual(row['age'], age)
            self.assertEqual((row['plan_age_rounds'], row['plan_age_visits']), (4, 1))
            self.assertTrue(row['reset'])
            with self.assertRaisesRegex(ValueError, 'reset_applied'):
                observation(10, seq, clock, broken=True)
            row2 = observation(11, seq+[row], clock)
            self.assertEqual(row2['scheduled'], clock == 'round')
            self.assertEqual(row2['emd'], 4 if clock == 'round' else 0)

    def test_cold_and_alarm_union(self):
        prior = {'1': 1, '2': 0}
        events = dict(seen_assignments={'1': 2, '2': 1, '3': 0}, first_seen=[3],
                      inactive_changes=[dict(client=2, source_cluster=0, cluster=1)],
                      inactive_moves=1, cold_recluster=True, alarm_recluster=True)
        group = {'1': dict(dst=2, alarm=True, move=True), '3': dict(dst=0, alarm=False, move=False)}
        row = pr._mscfl(dict(round=4, partial=events), group, prior, 'mscfl')
        self.assertEqual((row['recluster'], row['both'], row['inactive_moves'], prior['2']), (True, True, 1, 1))
        self.assertEqual(row['active_moves'], 1)

    def test_denominators(self):
        events = [dict(round=t, client=i, shift=(i==1), eligible=elig, alarm=alert, move=False)
                  for t,i,elig,alert in [(1,1,False,False),(10,2,True,False),(21,2,True,True),
                                          (22,1,False,False),(26,1,True,True)]]
        p = pr._exposure(events, True)
        self.assertEqual((p['before']['eligible'], p['control']['alarms']), (1, 1))
        self.assertEqual(p['r21_shift']['active_events'], 0)
        self.assertEqual(p['first_shift_visit']['eligible'], 0)
        self.assertEqual(p['shift']['eligible'], 1)
        self.assertIsNone(pr._exposure(events, False)['shift']['alarms'])

    def test_latest_and_format(self):
        with TemporaryDirectory() as tmp, patch.object(pr, '_one', mock_cell):
            report, audit = pr.analyze(Path(tmp), Path(tmp))
            self.assertEqual(audit['visits'], 12960)
            self.assertEqual(audit['latest_observations'], 540)
            self.assertIn('40.00 ± 0.00', report)
            self.assertEqual(len(list(Path(tmp).glob('partial_*.csv'))), 7)
            json.dumps(audit, allow_nan=False)
            _, _, _, hist = mock_cell(None, 0, 'heterofl', 'partial')
            last = pr._latest(hist)
            self.assertEqual(sum(x['staleness']==0 for x in last), 18)
            self.assertTrue(all(x['latest_post'] == x['last_round']/100 for x in last))


if __name__ == '__main__':
    unittest.main(verbosity=2)
