"""CIFAR cohort identities retain numeric ordering of client IDs."""
import json
import unittest
from pathlib import Path
from resume23 import check_serialization,worker


class SerializationTests(unittest.TestCase):
    def test_both_cifar_receipts(self):
        for rep in (3,4):
            raw=(Path(__file__).parent/f'locks/cifar/rep{rep}.json').read_bytes()
            decoded=json.loads(raw)
            proof=decoded.copy()
            for k in ('initial_label_offsets','post_shift_label_offsets','pruning_rates'):
                proof[k]={int(i):v for i,v in decoded[k].items()}
            self.assertNotEqual(worker.enc(decoded),raw)
            self.assertEqual(worker.enc(proof),raw)
            check_serialization(proof,raw,decoded)
            with self.assertRaises(ValueError):
                check_serialization(proof,raw+b' ',decoded)
            with self.assertRaises(ValueError):
                check_serialization(proof,raw,dict(decoded,seed=900))
            with self.assertRaises(ValueError):
                check_serialization(dict(proof,index_sha256='bad'),raw,decoded)
