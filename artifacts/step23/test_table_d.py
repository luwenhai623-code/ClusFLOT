"""No GPU, datasets or network required for this replay suite."""
import csv
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import table_d as t


ROOT=Path(__file__).resolve().parent


def fixture(seed=0):
    # Simple exact arithmetic fixture used only by tests, never a published result.
    rows=[]
    for round_id in range(1,41):
        rows.append({str(i):dict(rho=(i-1)%4/4,cluster=(i+1)%3,label_offset=i%3,
                      r1_upload_sha256=f'fixture-{seed}-{i}',in_shift_group=i<=9,
                      shifted=round_id>=21 and i<=9, eligible=round_id>5,
                      triggered=round_id==21 and i<=3,
                      pre={'accuracy':(round_id-1)/40},post={'accuracy':round_id/40})
                     for i in range(1,31)})
    return rows


class TableD(unittest.TestCase):
    def test_archived_schedule(self):
        counts=[]
        for r in range(3):
            name=f'cifar-r{r}-clusflot-'
            ref=ROOT/'frozen/results'
            _,a,_=t.trajectory(ROOT,ref/(name+'partial'),'cifar',r,'clusflot','partial')
            _,b,_=t.trajectory(ROOT,ref/(name+'base'),'cifar',r,'clusflot','base')
            self.assertEqual(t.roster([sorted(map(int,x)) for x in a]), t.ROSTERS[r])
            common=set(a[0])
            self.assertEqual({k:v['r1_upload_sha256'] for k,v in a[0].items()},
                             {k:b[0][k]['r1_upload_sha256'] for k in common})
            counts.append((t.match(a[0],common),t.match(b[0],b[0])))
        self.assertEqual(counts,[(13,26),(17,29),(11,23)])

    def test_observation_mask(self):
        a=fixture()
        ids=set(map(str,range(1,19)))
        schedule=[t.IDS]+[ids]*39
        seen=t.score_on_schedule(a,schedule)
        m=t.partial_series(seen,ids,True)
        self.assertEqual(m['r1_common18_correct'],18)
        self.assertEqual(m['r1_match_pct'],100.)
        self.assertEqual(m['r40_active_post_pct'],100.)
        self.assertEqual(m['latest_all_post_pct'],61.)
        self.assertEqual(m['latest_late12_post_pct'],2.5)
        self.assertEqual(m['latest_max_age_rounds'],39)
        self.assertEqual(m['r21_40_active_pre_pct'],100*mean(range(20,40))/40)
        self.assertIsNone(t.partial_series(seen,ids,False)['r1_correct'])
        self.assertEqual(len(a[-1]),30)

    def test_shift_denominators(self):
        a=fixture()
        a[20]['9']['eligible']=False
        a[20]['10']['triggered']=True
        a[8]['20']['triggered']=True
        x=t.detect(a,False)
        self.assertEqual((x['r21_hits'],x['r21_shift'],x['r21_eligible']),(3,9,8))
        self.assertEqual((x['before_eligible'],x['control_eligible'],x['combined_false']),(450,420,2))
        y=t.detect(a,True)
        self.assertEqual((y['r21_hits'],y['r21_shift']),(2,6))
        self.assertTrue(t.common_positive([x,x,x]))
        self.assertFalse(t.common_positive([x,x,dict(x,r21_hits=1)]))
        self.assertFalse(t.common_positive([dict(x,r21_hits=0)]*3))
        with self.assertRaises(ValueError):
            t.common_positive([x,y,x])

    def test_eligibility_and_cooldown(self):
        prior=[dict(triggered=False,cost=1.) for _ in range(5)]
        cfg=dict(dataset='cifar',arm='hybrid',score='residual',kappa=3.,alpha=.7,sar_lambda=.01)
        p=dict(transport_cost=1.25,direction_cosine=0.,cost=1.25,rho=.75,threshold=1.24,
               clock='participation',score_kind='residual',rule='direction',training={'sar_weight':.0075},
               score_cluster=1,scheduled=True,triggered=True,eligible=True,proxy_reset_queued=True,
               reset_applied=False,migration_age=3,participation=6,clock_value=6,ot_active=True,
               dispatch_alpha=.7,emd_solves=12)
        self.assertEqual(t.audit_clock(p,cfg,prior,'valid'),12)
        with self.assertRaises(ValueError):
            t.audit_clock(p,dict(cfg,kappa=2.),prior,'wrong kappa')
        q=dict(p,threshold=None,triggered=False,proxy_reset_queued=False,reset_applied=True,
               migration_age=0,participation=7,clock_value=7,scheduled=False,eligible=False,emd_solves=0,
               dispatch_alpha=.9,training={'sar_weight':0.})
        self.assertEqual(t.audit_clock(q,cfg,prior+[p],'reset'),0)
        with self.assertRaises(ValueError):
            t.audit_clock(dict(q,eligible=True),cfg,prior+[p],'unexpected eligibility')

    def test_pairing_and_temporary_exports(self):
        def fake_run(root,folder,ds,r,m,v):
            a=fixture(r)
            if v in ('partial','warm'):
                sched=[[str((x+2*j)%30+1) for x in range(18)] for j in range(40)]
                if v=='warm':sched[0]=t.IDS
                a=t.score_on_schedule(a,sched)
            cfg=dict(initial_model_sha256='mock',lock_sha256='mock',sar_lambda=0. if ds=='har' else .01,kappa=2.,score=v[2:])
            return cfg,a,dict(total_emd={'clusflot':20,'prefix':0,'heterofl':0,'hybrid':5}[m],
                              server_mean_excl_r1_s=.2)
        original_sha=t.sha
        with TemporaryDirectory() as tmp, patch.object(t,'trajectory',fake_run), patch.object(
                t,'sha',lambda p:'test' if p.name=='summary.json' else original_sha(p)):
            out=Path(tmp)
            md,a=t.analyze(ROOT,out)
            self.assertEqual((a['new_runs'],a['raw_runs']),(36,57))
            self.assertEqual(a['observations'],57024)
            self.assertIn('rep3、rep4',md)
            self.assertEqual(len(list(out.glob('*.csv'))),9)
            with (out/'holdout_rep34.csv').open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),12)
            self.assertEqual({x['rep'] for x in rows},{'3','4'})
            self.assertEqual(float(rows[0]['r21_40_narrow_post_pct']),76.25)
            json.dumps(a,allow_nan=False)


if __name__=='__main__':
    unittest.main()
