"""Pure standard-library tests. Only synthetic training events are required."""
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import routes


def fixture(root, var):
    old = {i: (int(i)-1)//10 for i in routes.IDS}
    shifted = {i for i in old if (int(i)-1) % 10 < 3}
    new = {i: (d+int(i in shifted)) % 3 for i, d in old.items()}
    rates = {i: ((int(i)-1) % 4)*.25 for i in old}
    config = dict(initial_label_offsets=old, post_shift_label_offsets=new, pruning_rates=rates,
                  shifted_subjects=sorted(shifted))
    (root/'config.json').write_text(json.dumps(config))
    prior = {}
    with (root/'clients.jsonl').open('w') as f:
        for t in range(1, 41):
            data = {}
            for i in routes.IDS:
                src = prior.get(i, 0)
                pulse = i in shifted and t == 21
                cost = 1. if pulse else .5
                threshold = None if t <= 5 or i in shifted and 22 <= t <= 26 else .58
                age = (t-22) if t >= 22 and i in shifted else 3
                sims = {str(j): float(j == new[i]) for j in range(3)} if pulse else {}
                residuals = {str(j): float(j != (new[i]+1) % 3) for j in range(3)} if pulse else {}
                dst = old[i] if t == 1 else src
                if pulse and var != 'stay':
                    dst = (new[i]+int(var == 'min')) % 3
                data[i] = dict(rho=rates[i], in_shift_group=i in shifted, shifted=i in shifted and t > 20,
                               label_offset=(new if t >= 21 else old)[i], source_cluster=src, cluster=dst,
                               triggered=pulse, eligible=threshold is not None, cost=cost, threshold=threshold,
                               migration_age=age, migrated=t > 1 and dst != src, transport_cost=cost,
                               direction_cosine=1.-cost, candidate_similarities=sims, candidate_residuals=residuals)
                prior[i] = dst
            f.write(json.dumps(dict(round=t, clients=data))+'\n')


class RouteTests(unittest.TestCase):
    def test_budget_ties_and_strict_threshold(self):
        k, n = routes._point([0., 3., 3., 5.], 2)
        self.assertEqual(n, 1)
        self.assertEqual(k, math.nextafter(5., -math.inf))
        self.assertEqual(routes._point([2., 2.], 2), (math.nextafter(2., -math.inf), 2))
        self.assertEqual(routes._point([0., -3.], 2), (0., 0))
        self.assertEqual(routes._point([1., 2., 2.], 0), (2., 0))
        self.assertEqual(routes._point([], 4), (0., 0))

    def test_ambiguous_and_departure(self):
        row = {str(3*c+d): dict(dst=c, domain=d) for c in range(3) for d in range(3)}
        mapping = routes._mapping(row)
        self.assertEqual(mapping['optimal_count'], 6)
        self.assertEqual(mapping['ambiguous_by_domain'], [True]*3)
        logs = {t: {'1': dict(src=int(t >= 22), dst=int(t >= 21), domain=0, shift=True,
                              eligible=True, alarm=t == 21, rho=0., fresh_cosines='{}', fresh_residuals='{}')}
                for t in range(20, 41)}
        person = routes._track(logs, mapping, '1')
        totals = routes._summary([person])
        self.assertEqual(totals['already'], 1)
        self.assertEqual(totals['departed'], 1)
        self.assertEqual(totals['r21_40_exits'], 1)
        self.assertIsNone(totals['arrival_rate'])

    def test_check_branch_inputs(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            fixture(root, 'base')
            original = routes._read(root, 'base')
            fixture(root, 'min')
            other = routes._read(root, 'min')
            routes._shared(original, other, 'ok')
            other[21]['1']['alarm'] = False
            with self.assertRaisesRegex(ValueError, 'shared R21'):
                routes._shared(original, other, 'bad')

    def test_end_to_end_without_test_fields(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            for var in ('base', 'min', 'stay', 'direction', 'residual'):
                sample = root/var
                sample.mkdir()
                fixture(sample, var)
                for ds in routes.DS:
                    for r in range(3):
                        for m in routes.METHODS:
                            if var in ('direction', 'residual') and (r or m == 'prefix'):
                                continue
                            path = root/f'{ds}-r{r}-{m}-{var}'
                            path.mkdir()
                            for name in ('config.json', 'clients.jsonl'):
                                (path/name).write_bytes((sample/name).read_bytes())
            out = root/'out'
            text, audit = routes.analyze(root, out)
            self.assertIn('目标簇', text)
            self.assertEqual(audit['cells'], 40)
            self.assertEqual(audit['shared_triplets'], 12)
            self.assertEqual(audit['unmatched'], [])
            self.assertEqual(audit['rows']['route_clients'], 1080)
            self.assertEqual(audit['rows']['detector_scores'], 7200)
            self.assertEqual(audit['rows']['detector_points'], 18)
            with (out/'route_summary.csv').open() as f:
                for row in csv.DictReader(f):
                    if row['cohort'] == 'shift':
                        col = {'base': 'arrived', 'min': 'wrong_move', 'stay': 'wrong_stay'}[row['variant']]
                        self.assertEqual(row[col], row['n'])
            with (out/'detector_points.csv').open() as f:
                for row in csv.DictReader(f):
                    self.assertEqual(row['budget'], '9')
                    self.assertEqual(row['before_eligible'], '450')
                    self.assertEqual(row['after_control_eligible'], '420')


if __name__ == '__main__':
    unittest.main(verbosity=2)
