"""Pure-stdlib tests for the Step 23C reader and event denominators."""
from copy import deepcopy
from pathlib import Path
import unittest

import table_c as tc


ROOT = Path(__file__).resolve().parent


def base(ds,rep):
    wave = ds=='cifar'
    folder = ROOT/'frozen/results'/f"{ds}-r{rep}-clusflot-{'two' if wave else 'base'}"
    return tc.inspect_run(ROOT,folder,ds,rep,'base',wave,archive=True)


class Reader23C(unittest.TestCase):
    def test_har_frozen_controls(self):
        for rep in range(3):
            log,cfg,receipt=base('har',rep)
            self.assertEqual(receipt['r21_inputs_sha256'],cfg['r21_inputs_sha256'])
            row,curve,clients=tc.control_report(log,cfg,dict(rep=rep))
            self.assertEqual([x['round'] for x in curve], list(range(20,41)))
            self.assertEqual(len(clients),21)
            self.assertEqual(row['r22_control_alarms'],[14,11,7][rep])
            self.assertEqual(row['r22_control_move_ids'],'13 17 19' if rep==0 else '')
            self.assertEqual(row['r23_control_pre_pct'],curve[3]['control_pre_pct'])

    def test_cifar_wave_frozen(self):
        log,cfg,_=base('cifar',0)
        rows,details=tc.wave_report(log,cfg,{})
        self.assertEqual(len(details),9)
        self.assertEqual([row['alarm_first_n'] for row in rows],[3,3])
        self.assertEqual([row['alarm_censored_n'] for row in rows],[1,2])
        self.assertEqual([row['phase_control_eligible'] for row in rows],[210,315])
        self.assertEqual(rows[0]['r40_all_post_pct'],rows[1]['r40_all_post_pct'])
        self.assertEqual(sum(1 for x in details if x['alarm_delay'] is None),3)
        # Inputs to the metric are the immutable nine shifted IDs, never the
        # subset that happened to become eligible on a particular round.
        broken=deepcopy(cfg)
        broken['shifts']['26'][0]=broken['shifts']['16'][0]
        with self.assertRaisesRegex(ValueError,'wave partition'):
            tc.cohorts(broken,True)

    def test_delay_censoring(self):
        a=tc._delay_stats([0,1,3,None],'alarm')
        self.assertEqual(a['alarm_first_pct'],25.)
        self.assertEqual(a['alarm_within2_pct'],50.)
        self.assertEqual(a['alarm_mean_delay_detected'],4/3)
        self.assertEqual(a['alarm_censored_n'],1)
        b=tc._delay_stats([None,None],'move')
        self.assertIsNone(b['move_mean_delay_detected'])
        self.assertEqual(b['move_within2_n'],0)

    def test_raw_alarm_vs_queued_reset_vs_move(self):
        p=dict(source_cluster=1,score_cluster=1,cluster=1,migration_age=3,
               reset_applied=False,dispatch_alpha=.5,threshold=.116,cost=.65,
               transport_cost=.3,direction_cosine=0.,eligible=True,triggered=True,
               score_kind='composite',rule='confirm2_cross',
               candidate_similarities={'0':.1,'1':.0,'2':.3},
               candidate_residuals={'0':1.,'1':.8,'2':1.2},margin=.2,
               proposal=2,confirmed=False,deferred=True,pending_target=2,previous_target=None,
               migrated=False,proxy_reset_queued=False,emd_solves=6,ot_active=True,scheduled=False)
        prior=(1,[.1]*5,None,None)
        nxt=tc.replay(p,22,prior,'cross',False,'fixture')
        self.assertEqual(nxt,(1,[.1]*4+[.65],None,2))
        with self.assertRaisesRegex(ValueError,'decision'):
            tc.replay(dict(p,proxy_reset_queued=True),22,prior,'cross',False,'fixture')
        with self.assertRaisesRegex(ValueError,'confirmation'):
            tc.replay(dict(p,pending_target=0),22,prior,'cross',False,'fixture')
        # Tied source wins even when serialized dictionaries sort ID 0 first.
        p.update(candidate_similarities={'0':.3,'1':.3,'2':.1}, margin=0.,proposal=1,
                 deferred=False,pending_target=None,proxy_reset_queued=True)
        self.assertEqual(tc.replay(p,22,prior,'cross',False,'fixture'),(1,[],22,None))

    def test_branch_must_share_r22_predecision(self):
        ref=base('har',0)
        log,cfg,receipt=deepcopy(ref)
        cfg.update(r20_clients_sha256=cfg['shared_clients_sha256'],r22_witness_sha256='w')
        tc._fork(ref,cfg,log,receipt,'w')
        log[22]['13']['pre']['correct']-=1
        with self.assertRaisesRegex(ValueError,'R22 observation'):
            tc._fork(ref,cfg,log,receipt,'w')

    def test_scope_separation_and_paired_differences(self):
        rows=[]
        for scope,rep,y in [('rep0–2',0,2.),('rep3–4',3,-3.)]:
            for k,delta in [('direction',0),('confirm2_cross',y)]:
                rows.append(dict(scope=scope,rep=rep,dataset='har',rule=k,r23_control_pre_pct=50.+delta))
        differences=tc._paired(rows)
        self.assertEqual([r['r23_control_pre_pp'] for r in differences],[2.,-3.])
        self.assertEqual([x['mean'] for x in tc._summary(differences)],[2.,-3.])


if __name__ == '__main__':
    unittest.main(verbosity=2)
