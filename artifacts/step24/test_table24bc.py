"""Independent checks of the Step 24B and 24C offline measurement conventions."""
from copy import deepcopy
import json
from pathlib import Path
from statistics import mean
import unittest

if __package__:
    from . import table24b as b, table24c as c
else:
    import table24b as b
    import table24c as c


ROOT=Path(__file__).resolve().parent


class ForkReplay(unittest.TestCase):
    def test_switch_and_tie(self):
        sims={'0':.85,'1':.18,'2':.83}
        res={'0':.19,'1':.05,'2':.01}
        self.assertEqual(b.decision('swap',21,2,sims,res,3),1)
        self.assertEqual(b.decision('swap',22,2,sims,res,3),0)
        sims['2']=sims['0']
        for t in (20,21,22):
            self.assertEqual(b.decision('swap',t,2,sims,res,3),2)
        self.assertEqual(b.decision(b.MATCH,22,2,sims,res,3),1)
        with self.assertRaises(ValueError):
            b.decision('swap',22,2,sims,{},3)

    def test_fingerprints_reject_changes(self):
        fields=list(b.HASHFIELDS)+['r1_uploads_sha256','r1_embedding_inputs_sha256','lock_sha256',
                    'initial_model_sha256','r21_train_eval_sha256','r21_log_sha256','r22_train_eval_sha256']
        panel={v:dict.fromkeys(fields,'a'*64) for v in b.LABELS}
        panel['base']['r21_log_sha256']='b'*64
        panel['base']['r22_train_eval_sha256']='b'*64
        self.assertEqual(b.digest_fields(panel)['r21_movers_sha256'],'a'*64)
        for k in fields:
            bad=deepcopy(panel)
            bad['swap'][k]='c'*64
            with self.assertRaises(ValueError):
                b.digest_fields(bad)

    def test_dual_denominators(self):
        vals=[dict(r22_movers_pre_pct=acc,r22_movers_n=n) for acc,n in [(0.,6),(100.,8),(0.,6)]]
        self.assertAlmostEqual(b.pooled(vals,'r22_movers_pre_pct'),40.)
        self.assertAlmostEqual(b.stat(x['r22_movers_pre_pct'] for x in vals)['mean'],100/3)
        self.assertIsNone(b.pooled([dict(r22_movers_pre_pct=None,r22_movers_n=0)],'r22_movers_pre_pct'))
        self.assertEqual(b.direction_wins([.4,.1,0.,None,-.03]),dict(wins=2,ties=1,losses=1,comparisons=4))

    def test_reference_rosters(self):
        expected={('har','clusflot'):[9,9,9],('har','prefix'):[9,9,9],
                  ('cifar','clusflot'):[6,6,6],('cifar','prefix'):[6,8,6]}
        for (ds,m),movers in expected.items():
            for rep,n in enumerate(movers):
                panels=[]
                for v in ['base',b.MATCH]:
                    path=ROOT/'reference'/f'{ds}-r{rep}-{m}-{v}'
                    data=json.loads((path/'clients.jsonl').read_bytes().splitlines()[20])['clients']
                    self.assertEqual(sum(p['in_shift_group'] and p['migrated'] for p in data.values()),n)
                    panels.append(b.r21_proof(data))
                self.assertEqual(*panels)

    def test_replayed_reference(self):
        logs,stats,proof=b.trajectory(ROOT,'cifar','prefix',1,'base')
        target=b.mapping(logs[20])
        obs,people=b.measure(logs,stats,target['target_by_domain'])
        movers=[x for x in people if x['shift'] and x['r21_move']]
        self.assertEqual(obs['r22_shift_n'],9)
        self.assertEqual(obs['r22_movers_n'],8)
        self.assertAlmostEqual(obs['r22_movers_pre_pct'],mean(x['r22_pre_pct'] for x in movers))
        self.assertAlmostEqual(obs['r22_shift_pre_pct'],stats[22]['shift_pre'])
        self.assertEqual(proof['origin'],'reference')

    def test_grouped_statistics(self):
        rows=[dict(K=2,rep=r,value=r*2.) for r in (0,1,2)]
        q,=b.summaries(rows,['K'],['value'])
        self.assertEqual((q['mean'],q['std'],q['n']),(2.,2.,3))
        self.assertEqual(b.triplet(rows,'value'),'0.00 / 2.00 / 4.00<br>2.00 ± 2.00')
        with self.assertRaises(ValueError):b.triplet(rows[::-1],'value')
        for bad in (rows[:2],rows+rows[:1]):
            with self.assertRaises(ValueError):b.summaries(bad,['K'],['value'])


class Misspecification(unittest.TestCase):
    def test_empty_cluster_purity(self):
        people={i:dict(dst=j,domain=d) for i,(j,d) in enumerate([(0,2),(0,2),(0,1),(1,0),(1,1)])}
        for k in (2,4):
            result=c.shape(people,k)
            self.assertEqual(result['empty'],k-2)
            self.assertEqual(result['sizes'],[3,2]+[0]*(k-2))
            self.assertEqual(result['purity_pct'],60.)

    def test_overlap_discount(self):
        self.assertEqual(c.solves(2,30,2,10,8),504)
        self.assertEqual(c.solves(4,30,4,10,8),1088)
        self.assertEqual(c.solves(4,0,4,0,0),0)
        self.assertEqual(c.solves(2,30,3,1,1,rounds=6),124)
        with self.assertRaises(ValueError):c.solves(2,0,4,1,0)

    def test_denominator_and_tamper(self):
        data,metrics,_=b.trajectory(ROOT,'har','clusflot',0,'base')
        obs,arrays,panel,actual=c.measure(data,metrics,'har','clusflot',3)
        self.assertEqual(obs['r21_rho0_shift_n']+obs['r21_rho_gt0_shift_n'],9)
        self.assertEqual(obs['r22_40_control_moves'],3)
        self.assertEqual(obs['non_drift_eligible'],obs['r1_20_eligible']+obs['r21_40_control_eligible'])
        self.assertEqual(actual['actual_emd'],624)
        self.assertEqual(actual['diff'],0)
        self.assertEqual(len(panel),40)
        self.assertEqual(json.loads(arrays['cluster_sizes_r40']),metrics[40]['sizes'])
        self.assertAlmostEqual(obs['r2_40_server_mean_s'],mean(metrics[t]['server_s'] for t in range(2,41)))
        metrics[21]['emd']+=2
        with self.assertRaises(ValueError):c.audit_schedule(data,metrics,'har','clusflot',3)


if __name__=='__main__':
    unittest.main()
