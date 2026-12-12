"""Run offline tests, build a candidate, recheck it after extraction, then seal and check the final ZIP."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json
import os
import subprocess
import sys
import zipfile
from report23 import HERE,build,check,digest,encode,read
from verify_bundle import payload


def run_tests(p):
    cmd=[sys.executable,'-B','-m','unittest','discover','-s','.', '-p','test_*.py','-v']
    r=subprocess.run(cmd,cwd=p,capture_output=True,text=True,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1',
                    'CLUSFLOT_DATA':os.environ.get('CLUSFLOT_DATA',str(HERE.parent.parent/'data'))})
    if r.returncode:raise ValueError(r.stderr[-3000:])
    names=sorted(s.split(' ... ')[0] for s in r.stderr.splitlines() if s.endswith(' ... ok'))
    check(len(names)>=33 and 'OK' in r.stderr and 'skipped' not in r.stderr,'unexpected unit test output')
    return dict(passed=True,tests=len(names),names=names,device='CPU, synthetic or offline',external_archive_tests=['test_cifar_ownership','test_har_arrays'])


def seal(root,path):
    files=payload(root)
    check(all(not x.endswith(('.zip','.zip.tmp','.logcache','.dl','.pth','.pt','.pem','.env'))
              and not (root/x).is_symlink() for x in files),'unexpected artifact')
    (root/'SHA256SUMS').write_bytes(''.join(f'{v}  {k}\n' for k,v in files.items()).encode())
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as archive:
        for name in sorted([*files,'SHA256SUMS']):
            info=zipfile.ZipInfo('step23/'+name)
            info.external_attr=0o100644<<16
            archive.writestr(info,(root/name).read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=7)


def replay(path):
    with TemporaryDirectory() as tmp:
        with zipfile.ZipFile(path) as z:
            check(z.testzip() is None,'CRC')
            z.extractall(tmp)
        step=Path(tmp)/'step23'
        receipt=Path(tmp)/'receipt.json'
        subprocess.run([sys.executable,'-B','verify_bundle.py','--receipt',str(receipt)],cwd=step,check=True)
        check(read(step/'checks/unit.json')==run_tests(step),'unit replay')
        return read(receipt)


def main(out):
    out=out.resolve()
    check(not out.is_relative_to(HERE),'write the ZIP outside the payload')
    checks=HERE/'checks'
    checks.mkdir(exist_ok=True)
    (checks/'unit.json').write_bytes(encode(run_tests(HERE)))
    (HERE/'selection_step23.json').write_bytes((HERE/'results/selection/selection_step23.json').read_bytes())
    print(build(HERE,HERE),flush=True)
    with TemporaryDirectory() as tmp:
        trial=Path(tmp)/'candidate.zip'
        seal(HERE,trial)
        proof=replay(trial)
        # Self-reference is excluded. Advancing from candidate to final adds only this receipt.
        proof.pop('checked_files')
        proof.update(extracted_zip=True,extracted_unit_tests=True,
                     method='Recomputed the tables, report and integrity ledger after extraction. Receipt excludes itself.')
        (checks/'recompute.json').write_bytes(encode(proof))
        seal(HERE,out)
        final=replay(out)
        check(final['recomputed']==proof['recomputed'],'post-seal mismatch')
        out.with_suffix('.zip.sha256').write_bytes((digest(out)+'  '+out.name+'\n').encode())
        print('ZIP',out.name,digest(out),final['checked_files'],'members + manifest')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,default=HERE.parent.parent/'ClusFLOT-Step23.zip')
    main(ap.parse_args().output)
