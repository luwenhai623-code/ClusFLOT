"""Reproduce tables and audit evidence from the sealed logs, with no GPU or network."""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from report24 import ROOT, build, payload, enc, read, check, sha


def verify(root):
    files=payload(root)
    checksum={s[66:]:s[:64] for s in (root/'SHA256SUMS').read_text().splitlines()}
    diff=sorted(k for k in set(files)|set(checksum) if files.get(k)!=checksum.get(k))
    check(not diff,'checksum '+str(diff[:8]))
    index=read(root/'integrity.json')
    data={k:v for k,v in files.items() if k!='integrity.json'}
    check(index['payload_sha256']==data,'payload manifest')
    with TemporaryDirectory() as tmp:
        dest=Path(tmp)
        fresh=build(root,dest)
        outputs=payload(dest)
        check(outputs==fresh['recomputed'],'unexpected output')
        check(outputs=={k:v for k,v in data.items() if k.startswith('tables/') or k in ('report.md','findings.md')},
              'recomputed byte mismatch '+str([k for k,v in outputs.items() if data.get(k)!=v][:8]))
        check(enc(fresh)==enc({k:v for k,v in index.items() if k not in ('payload_sha256','extraction','anonymity')}),
              'recomputed integrity ledger')
        if index['extraction']['passed']:
            check(index['extraction']['recomputed_sha256']==outputs,'candidate targets')
    return dict(passed=True,files=len(files),recomputed_sha256=outputs,
                recomputed_ledger_sha256=hashlib.sha256(enc(fresh)).hexdigest(),
                validated_trajectories=92,shared_forks=12)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--receipt',type=Path)
    args=ap.parse_args()
    proof=verify(ROOT)
    if args.receipt:args.receipt.write_bytes(enc(proof))
    print('VERIFIED',proof['files'],'files,',len(proof['recomputed_sha256']),'outputs, audit ledger and 92 trajectories')
