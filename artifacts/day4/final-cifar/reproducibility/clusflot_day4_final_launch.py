"""Prepare or attach to the durable, source-locked Day4 final CIFAR worker."""
from __future__ import annotations
import argparse
from base64 import b64encode
from gzip import compress
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from zipfile import ZipFile

TASK='day4-final-cifar'
JOB='clusflot-day4-final-cifar'
WORK=Path('/private/tmp')/JOB
ROOT=Path.cwd()
BASE='clusflot-day4-diagnosis-cluster-mean-direction'
SOURCE_SHA='d4d2103966333d69b4986af153c284e16db97a3e05d4fb3ec5b56a238025c028'
DATA_SHA='6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce'
REPOSITORY='https://github.com/luwenhai623-code/ClusFLOT'
METHODS=('clusflot','heterofl','fedrolex','mscfl','subflot')
COMMAND_LIMIT=7600
PART_SIZE=2400
HELPERS=('clusflot_day4_final_worker.py','clusflot_day4_final_watch.py')


def sha(data):return hashlib.sha256(data).hexdigest()


def trials():
    output=[]
    for method in METHODS:
        for scenario,short in (('feature-pair','feature-pair'),('label-static','label')):
            extra=[]
            if method=='clusflot':extra=['--embedding-c','--active-conv1-direction','--cluster-mean-direction','--alpha','0.7','--sar-lambda','0.01']
            elif method=='subflot':extra=['--sar-lambda','0.01']
            arguments=['--scenario',scenario,'--method',method,'--beta','0.3','--device','cuda','--seed','42',
                '--rounds','40','--drift-after','20','--groupnorm','--local-epochs','3','--mscfl-pre-epochs','1',
                '--batch-size','128','--optimizer','sgd','--lr','0.01','--archive','CIFAR_ARCHIVE','--output','results',*extra]
            output.append({'name':f'{short}-{method}','method':method,'scenario':scenario,
                'outputs':['feature-static','feature-drift'] if scenario=='feature-pair' else ['label-static'],'args':arguments})
    return output


def encode(script):
    packed=b64encode(compress(script.encode(),mtime=0)).decode()
    value=f"$m=[IO.MemoryStream]::new([Convert]::FromBase64String('{packed}')); $z=[IO.Compression.GzipStream]::new($m,[IO.Compression.CompressionMode]::Decompress); & ([ScriptBlock]::Create([IO.StreamReader]::new($z).ReadToEnd()))"
    return '"'+value+'"'


def ssh(command,attempt=1):
    options=[] if attempt%2 else ['-o','ProxyCommand=none']
    return ['ssh','-n','-o','BatchMode=yes','-o','ConnectTimeout=17','-o','ServerAliveInterval=10','-o','ServerAliveCountMax=4',*options,'uav-windows','powershell','-NoProfile','-NonInteractive','-Command',command]


def prepare(commit=None,commit_repo=None):
    source=ROOT/'artifacts/day4/hotfix/step15/cluster-mean-direction/reproducibility/source.zip'
    raw=source.read_bytes();assert sha(raw)==SOURCE_SHA
    with ZipFile(source) as z:
        files={name:z.read(name) for name in z.namelist()}
    assert len(files)==17 and all((ROOT/name).read_bytes()==value for name,value in files.items())
    WORK.mkdir(exist_ok=True)
    if commit is None and (WORK/'protocol.json').exists():
        previous=json.loads((WORK/'protocol.json').read_text());commit=previous['source_commit']
    if commit is not None:
        if not re.fullmatch(r'[a-f0-9]{40}',commit):raise ValueError('Require full 40-character source commit SHA')
        if commit_repo is None:
            saved=WORK/'commit-verification.json'
            if not saved.exists():raise ValueError('First prepare/run needs --commit-repo')
            verification=json.loads(saved.read_text());assert verification['commit']==commit
        else:
            for name,content in files.items():
                recorded=subprocess.check_output(['git','-C',str(commit_repo),'show',f'{commit}:{name}'])
                assert recorded==content,('Git commit differs from locked runtime',name)
            verification={'commit':commit,'repository':REPOSITORY,'all_17_runtime_files_equal_git_commit':True,
                'manifest':{name:sha(value) for name,value in files.items()}}
            (WORK/'commit-verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    shutil.copyfile(source,WORK/'source.zip');(WORK/'source.sha256').write_text(SOURCE_SHA+'\n')
    manifest={name:sha(content) for name,content in files.items()}
    (WORK/'source-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    protocol={'task':TASK,'job':JOB,'repository':REPOSITORY,'source_commit':commit,
        'source_sha256':SOURCE_SHA,'source_manifest':manifest,'dataset_archive_sha256':DATA_SHA,
        'trials':trials(),'total_worker_cells':10,'total_result_cells':15,'physical_training_rounds':500,'logical_result_rounds':600,
        'system_accounting_note':'Shared R1-R20 prefix is counted in each scenario summary, but deduplicated in physical totals.'}
    if (WORK/'protocol.json').exists():
        old=json.loads((WORK/'protocol.json').read_text())
        if old.get('source_commit') is not None and old!=protocol:raise ValueError('Cannot change an already bound protocol; use a new job')
    (WORK/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    package={'protocol.json':(WORK/'protocol.json').read_text()}
    for name in HELPERS:
        data=(WORK.parent/name).read_text();compile(data,name,'exec');package[name]=data
        (WORK/name).write_text(data)
    package_raw=json.dumps(package,separators=(',',':')).encode()
    payload=b64encode(compress(package_raw,mtime=0)).decode();digest=sha(payload.encode())
    (WORK/'payload.txt').write_text(payload)
    parts=tuple((f'payload-{digest[:16]}-{i:03d}.txt',payload[n:n+PART_SIZE]) for i,n in enumerate(range(0,len(payload),PART_SIZE)))
    (WORK/'helper-sha256.json').write_text(json.dumps({name:sha(text.encode()) for name,text in package.items()},indent=2)+'\n')
    return protocol,parts,digest


def stage(parts):
    for name,part in parts:
        expected=sha(part.encode())
        code=f"""
$ErrorActionPreference='Stop'
$work=Join-Path $env:USERPROFILE '{JOB}'
New-Item -ItemType Directory -Path $work -Force | Out-Null
$path=Join-Path $work '{name}'
if ((Test-Path -LiteralPath $path) -and ((Get-FileHash -Algorithm SHA256 $path).Hash.ToLower() -ne '{expected}')) {{ throw 'Staging content collision' }}
if (-not (Test-Path -LiteralPath $path)) {{ [IO.File]::WriteAllText($path,'{part}') }}
if ((Get-FileHash -Algorithm SHA256 $path).Hash.ToLower() -ne '{expected}') {{ throw 'Payload part SHA mismatch' }}
Write-Output 'VERIFIED {expected}'
"""
        command=encode(code);assert len(command)<COMMAND_LIMIT
        for attempt in range(1,9):
            try:result=subprocess.run(ssh(command,attempt),capture_output=True,timeout=40)
            except subprocess.TimeoutExpired:continue
            if result.returncode==0 and f'VERIFIED {expected}'.encode() in result.stdout:
                print('Verified '+name,flush=True);break
            if result.returncode not in (0,255):
                sys.stderr.buffer.write(result.stdout+result.stderr);raise RuntimeError('Remote staging rejected payload')
        else:raise RuntimeError('Unable to stage '+name)


def bootstrap(parts,payload_sha):
    names=','.join("'"+name+"'" for name,_ in parts)
    # Application is idempotent only for identical bytes; existing cells are never overwritten.
    apply_code="""import base64,gzip,hashlib,json,os,pathlib,sys
+work=pathlib.Path(sys.argv[1]);base=pathlib.Path(sys.argv[2]);payload=pathlib.Path(sys.argv[3]).read_bytes()
+assert hashlib.sha256(payload).hexdigest()==sys.argv[4]
+package=json.loads(gzip.decompress(base64.b64decode(payload)))
+protocol=json.loads(package['protocol.json']);assert protocol['source_commit']
+for name,expected in protocol['source_manifest'].items():
+ source=base/name;target=work/name;assert hashlib.sha256(source.read_bytes()).hexdigest()==expected
+ if target.exists():assert hashlib.sha256(target.read_bytes()).hexdigest()==expected
+ else:target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(source.read_bytes())
+for name,content in package.items():
+ target=work/name;data=content.encode()
+ if target.exists():assert target.read_bytes()==data,(name,'existing helper/protocol mismatch')
+ else:target.write_bytes(data)
+sys.path.insert(0,str(work))
+from clusflot_day4_final_worker import process_identity
+state=work/'worker.process.json'
+info=json.loads(state.read_text()) if state.exists() else {}
+alive=bool(info.get('creation') and process_identity(info['pid'])==info['creation'])
+print('ALIVE' if alive else 'STARTABLE',flush=True)
+""".replace('\n+','\n')
    encoded=b64encode(apply_code.encode()).decode()
    code=f"""
$ErrorActionPreference='Stop'
$work=Join-Path $env:USERPROFILE '{JOB}'
$base=Join-Path $env:USERPROFILE '{BASE}'
$python=Join-Path $env:USERPROFILE 'ClusFLOT-Day1/.venv-gpu/Scripts/python.exe'
$payload=Join-Path $work 'payload.txt'
$content=(@({names}) | ForEach-Object {{[IO.File]::ReadAllText((Join-Path $work $_))}}) -join ''
if ((Test-Path $payload) -and ((Get-FileHash -Algorithm SHA256 $payload).Hash.ToLower() -ne '{payload_sha}')) {{throw 'Bound payload mismatch'}}
[IO.File]::WriteAllText($payload,$content)
$status=& $python -c "import base64;exec(base64.b64decode('{encoded}'))" $work $base $payload '{payload_sha}'
if ($LASTEXITCODE -ne 0) {{throw 'Runtime preparation failed'}}
if (Test-Path (Join-Path $work 'worker.failed.json')) {{throw 'Worker failed; inspect preserved outputs before any further action'}}
$worker=Join-Path $work 'clusflot_day4_final_worker.py'
if ((-not (Test-Path (Join-Path $work 'worker.done.json'))) -and ($status -contains 'STARTABLE')) {{
    Start-Process -FilePath $python -ArgumentList @('-u', $worker) -WorkingDirectory $work -WindowStyle Hidden -RedirectStandardOutput (Join-Path $work 'supervisor.stdout.log') -RedirectStandardError (Join-Path $work 'supervisor.stderr.log') | Out-Null
}}
Write-Output 'READY {TASK}'
"""
    (WORK/'bootstrap.ps1').write_text(code)
    command=encode(code);assert len(command)<COMMAND_LIMIT,len(command)
    return command


def watch(offset,attempt):
    code=f"""
$ErrorActionPreference='Stop'
$work=Join-Path $env:USERPROFILE '{JOB}'
$python=Join-Path $env:USERPROFILE 'ClusFLOT-Day1/.venv-gpu/Scripts/python.exe'
& $python -u (Join-Path $work 'clusflot_day4_final_watch.py') --offset {offset}
exit $LASTEXITCODE
"""
    return ssh(encode(code),attempt)


def run(protocol,parts,payload_sha):
    if not protocol['source_commit']:raise ValueError('Run requires --commit and first-time --commit-repo; source must be reviewable')
    stage(parts)
    command=bootstrap(parts,payload_sha)
    for attempt in range(1,9):
        try:result=subprocess.run(ssh(command,attempt),capture_output=True,timeout=45)
        except subprocess.TimeoutExpired:
            print('Bootstrap connection timed out; identical preparation and worker lock make retry safe',flush=True);continue
        if result.returncode==0 and b'READY day4-final-cifar' in result.stdout:
            print(result.stdout.decode(errors='replace').strip(),flush=True);break
        if result.returncode not in (0,255):
            sys.stderr.buffer.write(result.stdout+result.stderr);raise RuntimeError('Remote preparation rejected run')
    else:raise RuntimeError('Unable to attach supervisor')
    progress=WORK/'progress.log'
    for attempt in range(1,9):
        offset=progress.stat().st_size if progress.exists() else 0
        print(f'Attaching durable journal from byte {offset}, attempt {attempt}',flush=True)
        with progress.open('ab',buffering=0) as saved,subprocess.Popen(watch(offset,attempt),stdout=subprocess.PIPE) as proc:
            for block in iter(lambda:proc.stdout.read1(16384),b''):
                saved.write(block);sys.stdout.buffer.write(block);sys.stdout.buffer.flush()
            status=proc.wait()
        if status==0:return
        if status not in (255,):raise RuntimeError(f'Journal watcher exited {status}; rerun launcher for a stopped supervisor, never delete cell guards')
    raise RuntimeError('SSH attachment unavailable; durable worker may still be running. Re-run identical launcher to attach.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('prepare','run'),nargs='?',default='prepare')
    p.add_argument('--commit');p.add_argument('--commit-repo',type=Path);args=p.parse_args()
    protocol,parts,payload_sha=prepare(args.commit,args.commit_repo)
    command=bootstrap(parts,payload_sha)
    print(f'Exact Step15 source {SOURCE_SHA}; {len(protocol["trials"])} worker cells / 15 outputs, 500 physical rounds',flush=True)
    print(f'Prepared {len(parts)} staged parts; bootstrap {len(command)} encoded characters',flush=True)
    if args.mode=='run':run(protocol,parts,payload_sha)


if __name__=='__main__':main()
