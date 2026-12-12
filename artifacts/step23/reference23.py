"""Extract historical fingerprints only. No outcome or class label is a policy input."""
from hashlib import sha256
from pathlib import Path
import json


def sha(raw):
    return sha256(raw).hexdigest()


def reference(path):
    cfg = json.loads((path/'config.json').read_bytes())
    rows = (path/'clients.jsonl').read_bytes().splitlines(keepends=True)
    people = json.loads(rows[20])['clients']
    keys = ['r20_state_sha256', 'shared_clients_sha256', 'r21_inputs_sha256',
            'initial_model_sha256', 'lock_sha256', 'environment']
    out = {k:cfg[k] for k in keys if k in cfg}
    out.update(r21_clients_sha256=sha(b''.join(rows[:21])), r22_row_sha256=sha(rows[21]),
               clients_sha256=sha(b''.join(rows)),
               departures=sorted(int(i) for i,p in people.items() if p['migrated']),
               r1_assignments={i:[p['r1_upload_sha256'],p['cluster']]
                               for i,p in json.loads(rows[0])['clients'].items()})
    return out


def extract(frozen):
    keys = [f'{ds}-r{r}-{m}-base' for ds in ('har','cifar')
            for m in ('clusflot','prefix') for r in range(3)]
    return {k:reference(frozen/'results'/k) for k in keys+['cifar-r0-clusflot-two']}


if __name__=='__main__':
    root = Path(__file__).resolve().parent
    (root/'reference23.json').write_bytes((json.dumps(extract(root/'frozen'),indent=2,sort_keys=True)+'\n').encode())
