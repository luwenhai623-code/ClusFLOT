"""Synthetic control checks for the branching, capture, and benchmarking code."""
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch
from copy import deepcopy
from types import SimpleNamespace
import run23 as worker
from test_mechanism import synthetic, execute
from test_mech23 import force


class Worker(unittest.TestCase):
    def setUp(self):
        worker.torch.set_num_threads(1)
        worker.torch.manual_seed(137)
        self.rates={i:((i-1)%4)/4 for i in range(1,31)}

    def test_benchmark(self):
        pre=worker.Mechanism(worker.HARCNN(width=4),self.rates,'clusflot')
        execute(pre)
        pre.completed_round=20
        pre.participation=dict.fromkeys(pre.clients,20)
        force(pre,{1,4,8})
        s=deepcopy(pre)
        packets={i:s.dispatch(21,i) for i in s.clients}
        uploads=synthetic(packets,21)
        people=s.finish_round(21,packets,uploads)['clients']
        for i,p in people.items():p['r21_upload_sha256']=worker.hb._model_digest(uploads[i].model)
        cfg=dict(r20_state_sha256=worker.state(pre),r21_state_sha256=worker.state(s))
        with TemporaryDirectory() as tmp,patch.object(worker,'OUT',Path(tmp)),patch.object(worker,'package'):
            worker.bench('har',0,pre,packets,uploads,cfg,worker.compact({'clients':people}))
            result=worker.read(Path(tmp)/'bench-har-r0/trials.json')
            self.assertEqual(len(result['trials']),22)
            self.assertEqual({t['actual_emd'] for t in result['trials']},{72,18})
            self.assertEqual(worker.state(pre),cfg['r20_state_sha256'])

    def test_lock_lookup(self):
        ref=worker.REF['har-r0-clusflot-base']
        domain=SimpleNamespace(shifted_subjects={1,2},initial_offsets={},post_shift_offsets={})
        with patch.object(worker.worker21,'env',return_value=ref['environment']), \
             patch.object(worker.hb,'_model_digest',return_value=ref['initial_model_sha256']), \
             patch.object(worker,'PICK',worker.BASE/'reference23.json'):
            for r in (0,3):
                s,o,c=worker.init('har',r,'clusflot','base',0.,(None,self.rates,domain,None,{}))
                self.assertEqual(c['lock_sha256'],worker.digest((worker.ROOT if r==0 else worker.BASE)/f'locks/har/rep{r}.json'))

    def test_selection(self):
        scores={'test':{k:[0.37]*3 for k in worker.GRID}}
        self.assertEqual(worker.choose(scores),{'test':0.})
        scores['test']['val01'][0]=.38
        self.assertEqual(worker.choose(scores),{'test':.01})
