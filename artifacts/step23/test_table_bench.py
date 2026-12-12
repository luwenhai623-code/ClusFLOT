import unittest
from table_bench import check_trials, summarize


class BenchChecks(unittest.TestCase):
    def setUp(self):
        self.data=[]
        for j in range(11):
            for order in (0,1):
                on=(order+j)%2==0
                self.data.append(dict(trial=j,order=order,scheduled=on,warmup=j==0,
                   alarms=[1,2],actual_emd=68 if on else 12,elapsed_ns=(100 if j==0 else j)*1000000000,
                   terminal_sha256=str(on)))

    def test_exclude_warmup(self):
        check_trials(self.data,'har',0,[1,2],'True')
        q=summarize('har',0,self.data)
        self.assertEqual(q['n_per_arm'],10)
        self.assertAlmostEqual(q['off_median_s'],5.5)
        self.assertEqual(q['on_max_s'],10.)
        self.assertEqual(q['on_minus_off_emd'],56)

    def test_reject_wrong_emd_or_input(self):
        for name,bad in [('actual_emd',1),('alarms',[1]),('terminal_sha256','wrong'),('warmup',False)]:
            rows=[dict(t) for t in self.data]
            rows[0][name]=bad
            with self.assertRaises(ValueError):
                check_trials(rows,'har',0,[1,2],'True')
