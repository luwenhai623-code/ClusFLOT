"""Seal, extract and reproduce a candidate. Repeat on the final ZIP with its receipts."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile
from report24 import ROOT,build,sha,read,enc,payload,check
from check_anonymity import scan


def units(path):
    cmd=[sys.executable,'-B','-m','unittest','discover','-s','.', '-p','test_*.py','-v']
    run=subprocess.run(cmd,cwd=path,text=True,capture_output=True)
    if run.returncode:raise ValueError(run.stderr[-2500:])
    names=sorted(line.split(' ... ')[0] for line in run.stderr.splitlines() if line.endswith(' ... ok'))
    required=['test_confirm2_frozen_tau_flat_score','test_confirm2_frozen_tau_single_round_expiry',
              'test_confirm2_frozen_tau_same_cluster_unchanged','test_r21_swap_policy_switch',
              'test_k_misspec_clusters_and_emd','test_portable_env_mode']
    check(all(any(n.startswith(key+' ') for n in names) for key in required),'missing test')
    check('skipped' not in run.stderr and 'OK' in run.stderr,'unit outcome')
    return dict(passed=True,tests=len(names),names=names,required=required)


def seal(blob,proof,anonymity):
    data={k:v for k,v in payload(ROOT).items() if k!='integrity.json'}
    for k in data:
        check(not (ROOT/k).is_symlink() and not k.endswith(('.pem','.env','.zip','.dl','.pt','.pth')),'unexpected file')
    ledger=dict(proof,payload_sha256=data)
    ledger['anonymity']=anonymity
    (ROOT/'integrity.json').write_bytes(enc(ledger))
    data['integrity.json']=sha(ROOT/'integrity.json')
    (ROOT/'SHA256SUMS').write_bytes(''.join(f'{v}  {k}\n' for k,v in sorted(data.items())).encode())
    with zipfile.ZipFile(blob,'w') as z:
        for name in sorted([*data,'SHA256SUMS']):
            info=zipfile.ZipInfo('step24/'+name)
            info.external_attr=0o100644<<16
            z.writestr(info,(ROOT/name).read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)


def verify_extracted(blob):
    with TemporaryDirectory() as tmp:
        with zipfile.ZipFile(blob) as z:
            check(z.testzip() is None,'ZIP CRC')
            z.extractall(tmp)
        extracted=Path(tmp)/'step24'
        receipt=Path(tmp)/'extraction.json'
        subprocess.run([sys.executable,'-B','verify_bundle.py','--receipt',str(receipt)],cwd=extracted,check=True)
        check(units(extracted)==read(extracted/'checks/unit.json'),'unit replay')
        return read(receipt)


def main(blob,terms):
    check(not blob.is_relative_to(ROOT),'ZIP must be outside package')
    (ROOT/'checks/unit.json').write_bytes(enc(units(ROOT)))
    proof=build(ROOT,ROOT)
    print('BUILT',len(proof['recomputed']),'report files',flush=True)
    with TemporaryDirectory() as tmp:
        candidate=Path(tmp)/'preflight.zip'
        seal(candidate,dict(proof,extraction={'passed':False}),{'passed':False})
        first=verify_extracted(candidate)
        receipt=dict(first,unpacked_unit_tests=True,method='Extracted candidate before adding self-referential receipts. The final ZIP must pass the same checks again.')
        anon=scan(candidate,terms)
        check(anon['passed'],str(anon['hits'][:12]))
        anon['record_scope']='Candidate payload. A second scan runs on the final ZIP including the audit ledger.'
        seal(blob,dict(proof,extraction=receipt),anon)
        final=verify_extracted(blob)
        check(final==first,'byte replay after sealing')
        last=scan(blob,terms)
        check(last['passed'],str(last['hits'][:12]))
        blob.with_suffix('.zip.sha256').write_bytes((sha(blob)+'  '+blob.name+'\n').encode())
        blob.with_suffix('.verification.json').write_bytes(enc(dict(zip_sha256=sha(blob),extraction=final,unit=proof['unit_tests'],
                                                                   anonymity=last,passed=True)))
        print('SEALED',sha(blob),last['hit_count'],'identifying matches,',last['files_scanned'],'members')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,default=ROOT.parent.parent/'ClusFLOT-Step24.zip')
    ap.add_argument('--terms-file',type=Path,required=True)
    a=ap.parse_args()
    check(not a.terms_file.resolve().is_relative_to(ROOT),'keep identity terms external')
    main(a.output.resolve(),a.terms_file.read_text(encoding='utf8').splitlines())
