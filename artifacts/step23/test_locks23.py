"""Offline holdout lock checks. They never train a model or require CUDA."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import json
from hashlib import sha256
import importlib.util

import os
ROOT = Path(__file__).resolve().parent
DATA = Path(os.getenv('CLUSFLOT_DATA',str(ROOT/'../../data')))
LOCKS = ROOT/'locks'
HAS_ML = all(importlib.util.find_spec(x) is not None for x in ('torch', 'numpy', 'ot','scipy'))


class LockTests(unittest.TestCase):
    def test_receipt(self):
        audit = json.loads((LOCKS/'holdout.json').read_bytes())
        self.assertEqual(audit['independent_streams_including_original'], 35)
        self.assertEqual(len(audit['files']), 7)
        for rel, want in audit['files'].items():
            self.assertEqual(sha256((LOCKS/rel).read_bytes()).hexdigest(), want)
        for row in audit['cohorts']:
            self.assertIn(row['rep'], (3, 4))
            self.assertEqual(row['seed'], 42 + row['rep'])
            self.assertEqual(len(set(row['shift'])), 9)

    @unittest.skipUnless(HAS_ML, 'Frozen runtime modules required to regenerate the allocation')
    def test_replay(self):
        import locks23 as loader
        self.assertEqual(loader.enc(loader.verify_design()), (LOCKS/'holdout.json').read_bytes())
        for ds in ('har','cifar'):
            self.assertEqual(set(loader.thresholds(ds)), {'composite','direction','residual'})
            with self.assertRaises((ValueError, RuntimeError, AssertionError)):
                loader.load23(ds, Path('nonexistent'), 0)
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/'frozen.lock'
            loader.write_lock(p, b'first')
            loader.write_lock(p, b'first')
            with self.assertRaises((ValueError, RuntimeError, AssertionError)):
                loader.write_lock(p, b'different')
            self.assertEqual(p.read_bytes(), b'first')

    @unittest.skipUnless(HAS_ML and (DATA/'uci-har.zip').exists(), 'Requires local UCI HAR archive')
    def test_har_arrays(self):
        import locks23 as loader
        for r in (3,4):
            clients, rates, domain, view, lock = loader.load23('har', DATA/'uci-har.zip', r)
            self.assertEqual(set(clients), set(rates))
            self.assertEqual(domain.shifted_subjects, set(lock['shifted_subjects']))
            for after in (False,True):
                self.assertEqual(sum(len(x[0][1]) for x in view[after].values()), 7954)
                self.assertEqual(sum(len(x[1][1]) for x in view[after].values()), 1985)
                self.assertEqual({i for i,p in view[after].items() if p[3]}, domain.shifted_subjects if after else set())

    @unittest.skipUnless(HAS_ML and (DATA/'cifar-10-python.tar.gz').exists(), 'Requires local CIFAR archive')
    def test_cifar_ownership(self):
        import locks23 as loader
        archive = DATA/'cifar-10-python.tar.gz'
        for r in (3,4):
            with TemporaryDirectory() as tmp:
                lock = loader.run19.plan(r, archive, Path(tmp))[0]
                path = LOCKS/'cifar'/f'rep{r}.u8'
                self.assertEqual((Path(tmp)/path.name).read_bytes(), path.read_bytes())
                self.assertEqual(loader.index_digest(path.read_bytes()), lock['manifest_sha256'])
                # CPU replay tests only ownership. The frozen GPU host verifies initialization.
                for key, value in json.loads(path.with_suffix('.json').read_bytes()).items():
                    if key != 'initial_model_sha256':
                        self.assertEqual(json.loads(loader.enc(lock))[key], value)


if __name__ == '__main__':
    unittest.main()
