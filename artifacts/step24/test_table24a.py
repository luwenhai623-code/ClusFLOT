"""Step 24A replay and denominator checks. No training or raw data required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import unittest

import table24a as mod


ROOT=Path(__file__).resolve().parent


def example(tau,score,alarm,prior=None,proposed=1,policy=mod.FROZEN):
    f=prior is not None and policy==mod.FROZEN
    s=prior[0] if f else tau
    cross=alarm and proposed!=0
    defer=cross and prior is None
    confirm=cross and not defer
    return dict(source_cluster=0,score_cluster=0,cluster=proposed if confirm else 0,rule=policy,
                score_kind='composite',migration_age=3,dispatch_alpha=.5,reset_applied=False,
                cost=score,transport_cost=2*score,direction_cosine=1.,threshold=s,eligible=True,
                triggered=alarm,candidate_similarities={str(i):float(proposed==i) for i in range(3)} if alarm else {},
                candidate_residuals={str(i):0. for i in range(3)} if alarm else {},
                proposal=proposed if alarm else None,previous_target=prior[1] if prior else None,
                pending_target=proposed if defer else None,deferred=defer,confirmed=confirm,
                same_target=(proposed==prior[1]) if confirm else None,
                frozen_threshold_used=f,standard_threshold=tau,expired=f and not alarm,
                proxy_reset_queued=alarm and not defer,migrated=confirm,scheduled=False,
                emd_solves=6 if alarm else 0,ot_active=True)


class Replay24A(unittest.TestCase):
    def test_state_machine_and_equal_threshold(self):
        h=[.390625]*5
        first=example(mod.standard(h),1.,True)
        state=mod.replay(first,7,(0,h,None,None),mod.FROZEN,False,'defer')
        self.assertEqual(state[1],h[1:]+[1.])
        self.assertEqual(state[3],(mod.standard(h),1))
        self.assertAlmostEqual(mod.standard(state[1]),1.)
        next_record=example(mod.standard(state[1]),1.,True,state[3],2)
        self.assertEqual(mod.replay(next_record,8,state,mod.FROZEN,False,'second'),(2,[],8,None))
        metrics=mod.delayed(first,next_record)
        self.assertTrue(metrics['next_over_frozen'])
        self.assertFalse(metrics['next_over_rolling'])
        self.assertFalse(metrics['same_target'])
        expired=example(mod.standard(state[1]),state[3][0],False,state[3])
        self.assertIsNone(mod.replay(expired,8,state,mod.FROZEN,False,'expiry')[3])
        tampered=dict(expired,threshold=expired['standard_threshold'])
        with self.assertRaises(ValueError):
            mod.replay(tampered,8,state,mod.FROZEN,False,'late')
        same=example(mod.standard(state[1]),1.,True,state[3],0)
        self.assertEqual(mod.replay(same,8,state,mod.FROZEN,False,'return'),(0,[],8,None))

    def test_target_mapping_and_reached_once(self):
        people={j:dict(cluster=j%3,label_offset=(j+2)%3) for j in range(30)}
        fit=mod.match(people)
        self.assertEqual(fit['target_by_domain'],(1,2,0))
        self.assertEqual(fit['matched'],30)
        tie=mod.match({0:dict(cluster=0,label_offset=0)})
        self.assertEqual(tie['optimal_count'],2)
        self.assertEqual(tie['target_by_domain'],(0,1,2))
        self.assertFalse(mod.reach(2,2,2,2)['arrival_within2'])
        self.assertTrue(mod.reach(2,1,2,2)['wrong_exit'])
        self.assertTrue(mod.reach(0,2,1,2)['arrival_within2'])
        self.assertFalse(mod.reach(0,2,1,2)['retained2'])

    def test_summary_keeps_holdouts_separate(self):
        rows=[]
        for rep in range(5):
            for rule,value in [(mod.BASE,2.),(mod.FROZEN,rep+2.)]:
                rows.append(dict(dataset='har',scope='rep0-2' if rep<3 else 'rep3-4',onset=21,
                                 rep=rep,seed=42+rep,rule=rule,run='one',pre_pct=value,
                                 conditional_pct=None if rule==mod.BASE else .2))
        pairs=mod.paired(rows)
        stats=mod.summarize(pairs)
        main,hold=[x for x in stats if x['metric']=='pre_pp']
        self.assertEqual((main['mean'],main['std'],main['n']),(1.,1.,3))
        self.assertEqual((hold['mean'],hold['n']),(3.5,2))
        self.assertIsNone(pairs[0]['conditional_pp'])
        self.assertIsNone(mod.ratio(0,0))
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'pairs.csv'
            mod.write(p,pairs)
            self.assertEqual(len(list(csv.DictReader(p.read_text().splitlines()))),5)

    def test_historical_two_wave_scores(self):
        details=[]
        for rep in range(3):
            log,groups,ctl,timing,receipt=mod.inspect(ROOT,'har',rep,'wave_cross')
            self.assertTrue(receipt['archived'])
            for start in groups:
                info=dict(dataset='har',scope='rep0-2',seed=42+rep,rep=rep,onset=start,rule=mod.CROSS,run='control')
                row,people,fit=mod.observation(log,groups,ctl,info,timing)
                self.assertEqual(row['phase_control_n'],21)
                self.assertEqual(row['phase_unshifted_n'],26 if start==16 else 21)
                self.assertEqual(fit['reference_round'],start-1)
                details.extend(people)
        self.assertEqual(sum(p['deferred'] for p in details),27)
        self.assertEqual(sum(p['next_over_frozen'] for p in details),27)
        self.assertEqual(sum(p['next_over_rolling'] for p in details),1)


if __name__=='__main__':
    unittest.main()
