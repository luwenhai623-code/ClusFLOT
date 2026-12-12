"""Check that portability is opt-in and never weakens the input locks."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import reproduce_portable as replay
import run24


class PortableTests(unittest.TestCase):
    def test_portable_env_mode(self):
        old=run24.read(run24.ROOT/'locks/cifar/worker.json')['environment']
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(run24.torch.cuda,'is_available',return_value=True), \
             patch.object(run24.torch.cuda,'device_count',return_value=1), \
             patch.object(run24.torch.cuda,'get_device_properties',return_value=SimpleNamespace(uuid='synthetic-uuid')), \
             patch.object(run24.torch.cuda,'get_device_name',return_value=old['gpu']), \
             patch.object(run24.torch.cuda,'is_bf16_supported',return_value=True), \
             patch.object(run24.torch,'__version__',old['torch']), \
             patch.object(run24.torch.version,'cuda',old['cuda']), \
             patch.object(run24.ot,'__version__',old['pot']):
            out=Path(tmp)
            with self.assertRaisesRegex(ValueError,'gpu_uuid_sha256'):
                replay.prepare(replay.HERE,out,True,'auto')
            self.assertFalse((out/'environment_actual.json').exists())
            actual,_=replay.prepare(replay.HERE,out,False,'auto')
            self.assertEqual(actual['differences'],['gpu_uuid_sha256'])
            self.assertEqual(json.loads((out/'environment_actual.json').read_text()),actual)
            self.assertFalse('synthetic-uuid' in (out/'environment_actual.json').read_text())

    def test_paired_matrix(self):
        jobs=list(run24.matrix())
        self.assertEqual(56,len({run24.key(j) for j in jobs}))
        self.assertEqual(12,sum(j[-1]=='swap' for j in jobs))
        self.assertEqual(24,sum(j[-1] in ('k2','k4') for j in jobs))
        self.assertEqual(20,sum(j[-1].startswith(('single','wave')) for j in jobs))

    def test_tolerance_is_not_accuracy_tuning(self):
        same=dict(metrics_pct={'p':60.},clients_sha256='orig',initial_sha256='init',emd=100,lock_sha256='lock')
        small=dict(same,metrics_pct={'p':58.5},clients_sha256='other',emd=112)
        self.assertTrue(replay.compare(small,same,False)['within_tolerance'])
        self.assertFalse(replay.compare(small,same,True)['within_tolerance'])
        self.assertFalse(replay.compare(dict(small,metrics_pct={'p':58.49}),same,False)['within_tolerance'])
        with self.assertRaises(ValueError):replay.compare(dict(small,lock_sha256='different'),same,False)
