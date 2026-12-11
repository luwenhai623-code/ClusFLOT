"""Durable Day4 supervisor. It never restarts a claimed training cell."""
from __future__ import annotations
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
TASK = 'day4-final-cifar'
FILES = ('config.json','rounds.csv','clients.jsonl','summary.json')


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024), b''):h.update(block)
    return h.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temporary.replace(path)


def emit(line):
    with (ROOT/'progress.log').open('ab',buffering=0) as stream:
        stream.write((line+'\n').encode('utf-8'))


def process_identity(pid):
    """A live PID plus Windows creation time, guarding against PID reuse."""
    if os.name != 'nt':
        try:os.kill(pid,0)
        except (ProcessLookupError,PermissionError):return None
        return str(pid)
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
    kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
    kernel.GetProcessTimes.argtypes=[wintypes.HANDLE,*([ctypes.POINTER(wintypes.FILETIME)]*4)]
    kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    handle=kernel.OpenProcess(0x1000,False,pid)
    if not handle:return None
    try:
        code=wintypes.DWORD()
        if not kernel.GetExitCodeProcess(handle,ctypes.byref(code)) or code.value!=259:return None
        times=[wintypes.FILETIME() for _ in range(4)]
        if not kernel.GetProcessTimes(handle,*[ctypes.byref(t) for t in times]):return None
        return str((times[0].dwHighDateTime<<32)|times[0].dwLowDateTime)
    finally:kernel.CloseHandle(handle)


def validate_outputs(protocol,trial):
    runs=[]
    for scenario in trial['outputs']:
        directory=ROOT/'results'/scenario/trial['method']/'seed-42'
        cfg=json.loads((directory/'config.json').read_text())
        rows=list(csv.DictReader((directory/'rounds.csv').open(newline='',encoding='utf-8')))
        clients=[json.loads(line) for line in (directory/'clients.jsonl').read_text().splitlines()]
        summary=json.loads((directory/'summary.json').read_text())
        assert cfg['scenario']==scenario and cfg['method']==trial['method']
        assert cfg['rounds']==40 and cfg['seed']==42 and cfg['protocol_seed']==42
        assert cfg['paired_feature_prefix_rounds']==(20 if trial['scenario']=='feature-pair' else 0)
        assert [int(x['round']) for x in rows]==[x['round'] for x in clients]==list(range(1,41))
        assert all(len(x['clients'])==30 for x in clients)
        assert summary['rounds_completed']==40 and summary['total_emd_solves']==sum(int(x['emd_solves']) for x in rows)
        runs.append((directory,rows,clients))
    if len(runs)==2:
        assert runs[0][1][:20]==runs[1][1][:20]
        assert runs[0][2][:20]==runs[1][2][:20]
    return runs


def tail_cell(log_path,offset_path):
    offset=int(offset_path.read_text()) if offset_path.exists() else 0
    if not log_path.exists():return
    with log_path.open('rb') as stream:
        stream.seek(offset)
        pending=stream.read()
    if pending:
        with (ROOT/'progress.log').open('ab',buffering=0) as progress:progress.write(pending)
        offset_path.write_text(str(offset+len(pending)),encoding='ascii')


def finalize(protocol,trial,started,exit_code,recovered):
    runs=validate_outputs(protocol,trial)
    name=trial['name']
    execution={
        'trial':name,'method':trial['method'],'invocation_scenario':trial['scenario'],
        'outputs':trial['outputs'],'source_sha256':protocol['source_sha256'],
        'source_commit':protocol['source_commit'],'source_repository':protocol['repository'],
        'args_template':trial['args'],'started_at_utc':started['started_at_utc'],'completed_at_utc':now(),
        'process_exit_code':exit_code,'supervisor_recovered_existing_cell':recovered,
        'physical_training_rounds':60 if trial['scenario']=='feature-pair' else 40,
        'logical_result_rounds':40*len(trial['outputs']),
        'shared_prefix_rounds':20 if trial['scenario']=='feature-pair' else 0,
        'physical_rounds_definition':'R1-R20 is executed once, then static R21-R40 and drift R21-R40 independently',
    }
    if not recovered:execution['process_wall_seconds']=time.time()-started['started_epoch_seconds']
    write_json(ROOT/'cells'/f'{name}.execution.json',execution)
    archive=ROOT/f'{name}.zip'
    temp=archive.with_suffix('.tmp.zip')
    with ZipFile(temp,'w',ZIP_DEFLATED) as z:
        for directory,_,_ in runs:
            for file in FILES:z.write(directory/file,(directory/file).relative_to(ROOT/'results').as_posix())
        z.write(ROOT/'cells'/f'{name}.execution.json','execution.json')
    temp.replace(archive)
    sha=digest(archive)
    write_json(ROOT/'cells'/f'{name}.done.json',{'name':name,'archive_sha256':sha,'execution':execution})
    emit(f'DONE {TASK} {name} {sha}')


def run_trial(protocol,trial):
    name=trial['name'];folder=ROOT/'cells';folder.mkdir(exist_ok=True)
    done=folder/f'{name}.done.json';claim=folder/f'{name}.started.json'
    state=folder/f'{name}.process.json';log_path=folder/f'{name}.log';offset=folder/f'{name}.offset'
    if done.exists():
        saved=json.loads(done.read_text());assert digest(ROOT/f'{name}.zip')==saved['archive_sha256']
        validate_outputs(protocol,trial)
        emit(f'SKIP {TASK} {name} verified_completed')
        return
    child=None;recovered=claim.exists()
    if recovered:
        started=json.loads(claim.read_text())
        assert started['source_commit']==protocol['source_commit'] and started['source_sha256']==protocol['source_sha256']
        if not state.exists():raise RuntimeError(f'{name}: claimed cell has no process identity; inspect manually, never auto-retrain')
        identity=json.loads(state.read_text())
        emit(f'RESUME {TASK} {name} existing_process_or_complete_outputs')
    else:
        for scenario in trial['outputs']:
            if (ROOT/'results'/scenario/trial['method']/'seed-42').exists():raise RuntimeError(f'{name}: unclaimed output collision')
        started={'source_commit':protocol['source_commit'],'source_sha256':protocol['source_sha256'],
                 'started_at_utc':now(),'started_epoch_seconds':time.time()}
        with claim.open('x',encoding='utf-8') as stream:json.dump(started,stream)
        emit(f'START {TASK} {name} {protocol["source_sha256"]}')
        arguments=[str(Path.home()/'clusflot-day4-cifar-gpu.k91sEj-data.tar.gz') if a=='CIFAR_ARCHIVE' else a for a in trial['args']]
        with log_path.open('ab',buffering=0) as log:
            child=subprocess.Popen([sys.executable,'-u','run_cifar_bench.py',*arguments],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        identity={'pid':child.pid,'creation':process_identity(child.pid)}
        write_json(state,identity)
    while True:
        tail_cell(log_path,offset)
        if child is not None:
            exit_code=child.poll()
            if exit_code is not None:break
        elif process_identity(identity['pid'])!=identity['creation'] or identity['creation'] is None:
            exit_code=None
            break
        time.sleep(0.5)
    tail_cell(log_path,offset)
    if exit_code not in (0,None):raise RuntimeError(f'{name}: training exited {exit_code}; output retained, never auto-retrain')
    finalize(protocol,trial,started,exit_code,recovered)


def main():
    import msvcrt
    lock=(ROOT/'worker.lock').open('a+b')
    lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0)
    try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:return 0
    if (ROOT/'worker.failed.json').exists():return 2
    if (ROOT/'worker.done.json').exists():return 0
    write_json(ROOT/'worker.process.json',{'pid':os.getpid(),'creation':process_identity(os.getpid())})
    try:
        protocol=json.loads((ROOT/'protocol.json').read_text())
        for name,expected in protocol['source_manifest'].items():assert digest(ROOT/name)==expected,(name,'runtime mismatch')
        archive=Path.home()/'clusflot-day4-cifar-gpu.k91sEj-data.tar.gz'
        assert digest(archive)==protocol['dataset_archive_sha256']
        emit(f'VERIFIED runtime {protocol["source_sha256"]} commit {protocol["source_commit"]}')
        for trial in protocol['trials']:run_trial(protocol,trial)
        emit(f'COMPLETE {TASK} {len(protocol["trials"])}')
        write_json(ROOT/'worker.done.json',{'source_commit':protocol['source_commit'],'source_sha256':protocol['source_sha256'],
            'completed_trials':[t['name'] for t in protocol['trials']],'completed_at_utc':now()})
        return 0
    except BaseException as error:
        message=''.join(traceback.format_exception(error))
        emit(message.rstrip())
        emit(f'FAILED {TASK} inspect_saved_outputs')
        write_json(ROOT/'worker.failed.json',{'error':str(error),'type':type(error).__name__,'time_utc':now()})
        return 2
    finally:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()


if __name__=='__main__':raise SystemExit(main())
