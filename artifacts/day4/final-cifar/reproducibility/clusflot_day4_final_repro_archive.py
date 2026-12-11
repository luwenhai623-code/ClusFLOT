"""Archive source-locked final CIFAR runtime, commands, tests and live evidence."""
import argparse,hashlib,json,os,re,shutil,subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from clusflot_day4_final_launch import WORK,SOURCE_SHA,DATA_SHA,trials,TASK,JOB
ROOT=Path.cwd();DEST=ROOT/'artifacts/day4/final-cifar/reproducibility'
def digest(data):return hashlib.sha256(data).hexdigest()
def write_json(path,data):path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def refresh():
    p=json.loads((WORK/'protocol.json').read_text());names={x['name'] for x in trials()}
    assert digest((DEST/'source.zip').read_bytes())==p['source_sha256']==SOURCE_SHA
    raw=(WORK/'progress.log').read_bytes() if (WORK/'progress.log').exists() else b''
    text=raw.decode('utf-8',errors='replace').replace('\r\n','\n')
    starts=re.findall(rf'^START {TASK} ([\w-]+) ([a-f0-9]{{64}})$',text,re.M)
    dones=re.findall(rf'^DONE {TASK} ([\w-]+) ([a-f0-9]{{64}})$',text,re.M)
    assert all(n in names and h==SOURCE_SHA for n,h in starts)
    assert len(starts)==len(dict(starts)) and len(dones)==len(dict(dones))
    assert set(dict(dones))<=set(dict(starts))
    verified=f'VERIFIED runtime {SOURCE_SHA} commit {p["source_commit"]}' in text
    assert not starts or verified
    (DEST/'run.log').write_bytes(raw)
    provenance=json.loads((DEST/'source-provenance.json').read_text())
    fallback=WORK/'bootstrap-fallback.json'
    if fallback.exists():
        data=fallback.read_bytes();json.loads(data);(DEST/'bootstrap-fallback.json').write_bytes(data)
        provenance['bootstrap_fallback_sha256']=digest(data)
        evidence={}
        for source in (WORK/'cim-start.ps1',WORK.parent/'clusflot-day4-final-attach.py',WORK.parent/'clusflot-day4-final-launch.log'):
            if source.exists():
                content=source.read_bytes();(DEST/source.name).write_bytes(content);evidence[source.name]=digest(content)
        provenance['bootstrap_fallback_evidence_sha256']=evidence
    provenance.update(observed_start_source_sha256=dict(starts),observed_done_archive_sha256=dict(dones),
      run_complete=set(dict(dones))==names,run_log_sha256=digest(raw),runtime_worker_verified_source=verified,
      observed_done_archive_hash_scope='Worker ZIP hashes; collected/*.json records independently verified raw archive and member hashes.')
    write_json(DEST/'source-provenance.json',provenance)
    print(f'Refreshed {len(starts)} START / {len(dones)} DONE; complete={provenance["run_complete"]}')

def freeze():
    p=json.loads((WORK/'protocol.json').read_text());assert p['source_commit']
    raw=(WORK/'source.zip').read_bytes();assert digest(raw)==SOURCE_SHA
    verification=json.loads((WORK/'commit-verification.json').read_text())
    assert verification['commit']==p['source_commit'] and verification['all_17_runtime_files_equal_git_commit']
    with ZipFile(WORK/'source.zip') as z:source={n:z.read(n) for n in z.namelist()}
    assert len(source)==17 and all((ROOT/n).read_bytes()==b for n,b in source.items())
    assert {n:digest(b) for n,b in source.items()}==p['source_manifest']==verification['manifest']
    assert raw==(ROOT/'artifacts/day4/hotfix/step15/cluster-mean-direction/reproducibility/source.zip').read_bytes()
    DEST.mkdir(parents=True,exist_ok=True)
    for name in ('source.zip','source.sha256','source-manifest.json','protocol.json','commit-verification.json','helper-sha256.json'):
        shutil.copyfile(WORK/name,DEST/name)
    helpers={}
    for action in ('launch','worker','watch','collect','collect_fixture','repro_archive'):
        name=f'clusflot_day4_final_{action}.py';content=(WORK.parent/name).read_bytes();compile(content,name,'exec')
        (DEST/name).write_bytes(content);helpers[name]=digest(content)
    locked=json.loads((WORK/'helper-sha256.json').read_text())
    assert all(helpers[name]==value for name,value in locked.items() if name.endswith('.py'))
    tests={path.relative_to(ROOT).as_posix():path.read_bytes() for path in sorted((ROOT/'tests').glob('test_*.py'))}
    assert 'tests/test_feature_pair_protocol.py' in tests
    for name,data in tests.items():
        path=DEST/name;path.parent.mkdir(exist_ok=True,parents=True);path.write_bytes(data)
    write_json(DEST/'tests-manifest.json',{n:digest(b) for n,b in tests.items()})
    python=str(ROOT/'.venv-day1/bin/python')
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONPATH',None);env.pop('PYTHONHOME',None)
    with TemporaryDirectory(prefix='clusflot-final-repro-',dir='/private/tmp') as tmp:
        folder=Path(tmp)
        for name,data in (source|tests).items():
            path=folder/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
        result=subprocess.run([python,'-m','unittest','discover','-s','tests','-v'],cwd=folder,env=env,capture_output=True,text=True)
        output=result.stdout+result.stderr
        (DEST/'tests.log').write_text(f'Source: source.zip clean extraction\nCommit: {p["source_commit"]}\nSource SHA256: {SOURCE_SHA}\nCommand: python -m unittest discover -s tests -v\nDevice: CPU\n\n'+output)
        counts=re.findall(r'^Ran (\d+) tests in ',output,re.M)
        assert result.returncode==0 and len(counts)==1 and int(counts[0])>=63 and output.rstrip().endswith('OK')
        versions=subprocess.check_output([python,'-c','import json,sys,torch,numpy,scipy,sklearn,ot;print(json.dumps(dict(python=sys.version.split()[0],torch=torch.__version__,numpy=numpy.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,pot=ot.__version__)))'],cwd=folder,env=env,text=True)
    write_json(DEST/'tests-metadata.json',{'count':int(counts[0]),'result':'pass','runtime_archive_sha256':SOURCE_SHA,'test_snapshot_files':len(tests),'device':'cpu','environment':json.loads(versions)})
    # Portable script uses the exact bound arguments, changing only local data/output paths.
    lines=["param([string] $Archive='data/cifar-10-python.tar.gz',[string] $Output='day4-final-rerun',[string] $Python='python')",
      "$ErrorActionPreference='Stop'","$Archive=(Resolve-Path -LiteralPath $Archive).Path",
      f"if ((Get-FileHash -Algorithm SHA256 $Archive).Hash.ToLower() -ne '{DATA_SHA}') {{throw 'Dataset SHA mismatch'}}",
      "if (Test-Path -LiteralPath $Output) {throw 'Choose a fresh output directory'}"]
    for t in p['trials']:
        args=[('$Archive' if a=='CIFAR_ARCHIVE' else '$Output' if i and t['args'][i-1]=='--output' else "'"+a+"'") for i,a in enumerate(t['args'])]
        lines+=['& $Python -u run_cifar_bench.py '+' '.join(args),f"if ($LASTEXITCODE -ne 0) {{throw 'Failed: {t['name']}'}}"]
    (DEST/'run-command.ps1').write_text('\n'.join(lines)+'\n')
    write_json(DEST/'source-provenance.json',{'job':JOB,'source_commit':p['source_commit'],
      'source_commit_url':p['repository']+'/commit/'+p['source_commit'],'runtime_archive_sha256':SOURCE_SHA,
      'runtime_source_files':17,'step15_base_archive_sha256':SOURCE_SHA,'source_delta_paths':[],
      'all_17_runtime_files_equal_git_commit':True,'helper_sha256':helpers,'tests':'tests-metadata.json',
      'worker_cells':10,'logical_result_cells':15,'physical_training_rounds':500,'logical_result_rounds':600,
      'physical_accounting':'Each method trains feature R1-R20 once, static R21-R40 once, drift R21-R40 once, and label R1-R40 once.'})
    (DEST/'README.md').write_text(f'''# Day 4 final CIFAR reproducibility

The source archive contains the exact 17 Step 15 runtime files, unchanged, verified against [source commit]({p['repository']}/commit/{p['source_commit']}). The public result commit can be later because measurements do not exist before execution.

`protocol.json` contains all 10 invocations. Each feature-pair invocation shares only R1–20 and independently completes the static and drift branches. There are 15 logical 40-round results (600 logged rounds), but 500 physical training rounds. Per-scenario statistics include their common prefix; physical totals must deduplicate it. The CPU protocol test compares five methods' paired runs with independent branches, client logs, final model hashes and EMD counts.

`source.zip`, `source.sha256`, `source-manifest.json`, `commit-verification.json` bind the source bytes. `run.log` contains actual START/DONE events. `collected/*.json` binds every verified result ZIP, raw file and command to the source commit. Test snapshots and logs reproduce validation on a clean extraction.

## Portable rerun

Extract `source.zip` to a fresh directory, provide the official CIFAR-10 Python archive, and invoke `run-command.ps1` from that directory. CUDA PyTorch supporting BF16 is required. The script refuses an existing output directory. All five methods use the same GroupNorm backbone, split/rho assignment, SGD options and total local epoch budget. MSCFL allocates 1 epoch to full-model pretraining and 2 to the pruned model; its Pre accuracy is measured with the full model. SubFLOT retains alpha=0.5 and complete OTP/OTA each round; ClusFLOT uses alpha=0.7, Sparse OTA, Embedding C and cluster-mean directions. FLOPs count Conv/Linear operations only.

## Worker recovery

The archived launch/worker/watch/collector scripts document this execution. On this Windows SSH host, Start-Process can be terminated when its bootstrap connection exits; when present, `bootstrap-fallback.json` records the Win32_Process.Create fallback that started the identical worker independently. This changes process launch only, not source, arguments, data or measurements. The worker holds a Windows OS lock, atomically claims each cell, stores child PID and creation time, and hashes every runtime file before training. A disconnected SSH watcher can reattach from its byte offset without restarting training. A restarted supervisor attaches to the existing child or validates its complete outputs. It never automatically retrains a claimed incomplete cell. Do not delete claim or failure files; inspect preserved logs if a cell fails.

The collector can receive a completed worker cell while later cells train. It streams resumable checksummed blocks, validates all raw configurations and 40 rounds, then atomically installs each scenario. It rejects conflicting existing content. `execution.json` describes shared-prefix accounting and observed process wall time; a recovered supervisor omits elapsed time it cannot measure reliably.
''')
    refresh();print(f'Archived {len(source)} source files, {len(tests)} test files, {counts[0]} passing tests')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--refresh-run',action='store_true');args=parser.parse_args()
    refresh() if args.refresh_run else freeze()
