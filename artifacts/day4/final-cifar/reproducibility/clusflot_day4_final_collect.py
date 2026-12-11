"""Checksum and atomically install completed Day4 cells, without affecting training."""
from base64 import b64decode,b64encode
import argparse,binascii,csv
from gzip import compress
from hashlib import sha256
from io import BytesIO,StringIO
import json
from pathlib import Path
import re,subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from clusflot_day4_final_launch import TASK,JOB,WORK,DATA_SHA,COMMAND_LIMIT,trials
TARGET=Path('artifacts/day4/final-cifar')
TRIALS={x['name']:x for x in trials()}
FILES={'config.json','rounds.csv','clients.jsonl','summary.json'}
CHUNK_BYTES=1024

def _protocol():return json.loads((WORK/'protocol.json').read_text())
def _prefix(name,digest):return f'stream-{name}-{digest[:16]}-'
def _part(name,digest,offset):return WORK/f'{_prefix(name,digest)}{offset}.bin'
def _result_archive(name,digest):return WORK/f'result-{name}-{digest}.zip'
def _marker(name):return TARGET/'reproducibility/collected'/f'{name}.json'
def _relative(name,scenario):return Path(scenario)/TRIALS[name]['method']/'seed-42'
def _files(name):return {'execution.json'}|{(_relative(name,s)/f).as_posix() for s in TRIALS[name]['outputs'] for f in FILES}

def _validate_run(read,name,scenario):
    trial=TRIALS[name];method=trial['method']
    cfg=json.loads(read('config.json'));summary=json.loads(read('summary.json'))
    required={'method':method,'scenario':scenario,'seed':42,'protocol_seed':42,'rounds':40,
      'drift_after':20,'local_epochs':3,'batch_size':128,'optimizer':'sgd','lr':0.01,'device':'cuda',
      'architecture':'CIFAR10CNN+GroupNorm','groupnorm':True,'archive_sha256':DATA_SHA,
      'normalization':{'type':'GroupNorm','num_groups':1,'affine':False,'eps':1e-5,'placement':'after_each_conv_before_relu'},
      'optimizer_options':{'momentum':0.9,'weight_decay':0.0005},'initial_model_params':390986,
      'paired_feature_prefix_rounds':20 if trial['scenario']=='feature-pair' else 0}
    assert all(cfg.get(k)==v for k,v in required.items()),(name,scenario,'common config')
    assert cfg.get('device_name') and cfg['device_name'].lower()!='cpu'
    assert not cfg.get('batchnorm_policy') and not cfg.get('conv1_gradient_monitor')
    assert cfg['pruning_rates']=={'14': 0.0, '26': 0.25, '28': 0.5, '6': 0.75, '11': 0.0, '2': 0.25, '19': 0.5, '7': 0.75, '8': 0.0, '17': 0.25, '30': 0.5, '13': 0.75, '24': 0.0, '3': 0.25, '25': 0.5, '9': 0.75, '12': 0.0, '29': 0.25, '20': 0.5, '27': 0.75, '10': 0.0, '15': 0.25, '18': 0.5, '22': 0.75, '5': 0.0, '21': 0.25, '16': 0.5, '23': 0.75, '1': 0.0, '4': 0.25},'rho assignment'
    partition=cfg['partition'];split=partition['assignment_sha256']
    assert re.fullmatch('[a-f0-9]{64}',split) and cfg['split_sha256']==cfg['manifest_sha256']==split
    assert re.fullmatch('[a-f0-9]{64}',cfg['initial_model_sha256'])
    if scenario=='label-static':assert partition['beta']==.3
    settings=cfg['method_settings']
    if method=='clusflot':
        expected={'alpha':.7,'sar_lambda':.01,'embedding_c':True,'warmup_rounds':1,
          'warmup_embedding':'round1_embedding_c','warmup_linkage':'ward',
          'warmup_initialization':'prefix_slice','downlink_projection':'hard_injective',
          'uplink_projection':'sparse_scatter','aggregation':'sample_weighted_matched_coordinates',
          'active_conv1_direction':True,'cluster_mean_direction':True,
          'direction_layers':['features.0','features.9','classifier'],
          'direction_reference':'candidate_cluster_minus_current_equal_cluster_mean_on_same_selected_coordinates',
          'direction_coordinates':'candidate_cache_selected_output_input_kernel_and_bias',
          'direction_cluster_mean_timing':'frozen_at_round_start_before_aggregation'}
        assert all(settings.get(k)==v for k,v in expected.items()),(name,'Clus config')
        assert not any(settings.get(k) for k in ['embedding_classifier_only','embedding_panel','width_centering','layerwise_centering','bias_rms_embedding'])
    elif method=='subflot':
        assert settings=={'clusters':1,'alpha':.5,'sar_lambda':.01,'transport':'independent_full_otp_and_ota','ot_projection_dtype':'float32','emd_cost_dtype':'float64'}
    elif method in ['heterofl','fedrolex']:
        assert settings=={'rolling_stride':int(method=='fedrolex'),'aggregation':'sample_weighted_available_positions'}
    else:
        assert settings=={'clusters':3,'hamming_threshold':1.1,'aggregation':'client_mean_on_available_mask_intersections','pre_epochs':1,'post_epochs':2}
    rows=list(csv.DictReader(StringIO(read('rounds.csv').decode('utf-8-sig'))))
    clients=[json.loads(line) for line in read('clients.jsonl').splitlines()]
    assert [int(x['round']) for x in rows]==[x['round'] for x in clients]==list(range(1,41))
    assert summary['rounds_completed']==40 and all(len(x['clients'])==30 for x in clients)
    solves=[int(x['emd_solves']) for x in rows]
    assert summary['total_emd_solves']==sum(solves)
    if method=='subflot':assert solves==[240]*40
    elif method=='clusflot':assert solves[0]==120
    else:assert not any(solves)
    initial=cfg['initial_label_offsets'];post=cfg['post_shift_label_offsets'];shifted={str(i) for i in cfg['shifted_subjects']}
    if scenario=='feature-drift':
        assert shifted=={'2','7','9','11','18','22','27','28','29'}
        assert all(post[i]==((v+1)%3 if i in shifted else v) for i,v in initial.items())
    for row in clients:
        offsets=post if scenario=='feature-drift' and row['round']>20 else initial
        for i,c in row['clients'].items():
            assert c['shifted']==(scenario=='feature-drift' and row['round']>20 and i in shifted)
            assert c['label_offset']==offsets[i]
            if method=='clusflot':
                assert c['direction_reference_diagnostic']=={'type':'initial_model_fallback' if row['round']==1 else 'cluster_mean','cluster_count':1 if row['round']==1 else 3,'frozen_before_aggregation':True}
                if row['round']==1:
                    diag=c['embedding_diagnostic'];assert diag['applied'] and diag['embedding']=='C' and diag['cluster']==c['cluster']
    return cfg,rows,clients

def _validate_archive(archive,name):
    names=archive.namelist();assert len(names)==len(set(names)) and set(names)==_files(name)
    protocol=_protocol();trial=TRIALS[name]
    execution=json.loads(archive.read('execution.json'))
    expected={'trial':name,'method':trial['method'],'invocation_scenario':trial['scenario'],'outputs':trial['outputs'],
      'source_sha256':protocol['source_sha256'],'source_commit':protocol['source_commit'],
      'source_repository':protocol['repository'],'args_template':trial['args'],
      'physical_training_rounds':60 if len(trial['outputs'])==2 else 40,
      'logical_result_rounds':40*len(trial['outputs']),'shared_prefix_rounds':20 if len(trial['outputs'])==2 else 0}
    assert all(execution.get(k)==v for k,v in expected.items()),(name,'execution provenance')
    assert execution['process_exit_code']==0 or (execution['process_exit_code'] is None and execution['supervisor_recovered_existing_cell'])
    runs=[]
    for scenario in trial['outputs']:
        prefix=_relative(name,scenario).as_posix()+'/'
        runs.append(_validate_run(lambda f:archive.read(prefix+f),name,scenario))
    if len(runs)==2:assert runs[0][1][:20]==runs[1][1][:20] and runs[0][2][:20]==runs[1][2][:20]
    return execution

def _install_raw(name,digest,raw):
    assert sha256(raw).hexdigest()==digest
    with ZipFile(BytesIO(raw)) as archive:
        execution=_validate_archive(archive,name)
        saved=_result_archive(name,digest);saved.write_bytes(raw)
        for scenario in TRIALS[name]['outputs']:
            relative=_relative(name,scenario);destination=TARGET/relative;prefix=relative.as_posix()+'/'
            if destination.exists():
                assert {p.name for p in destination.iterdir()}==FILES
                assert all((destination/f).read_bytes()==archive.read(prefix+f) for f in FILES)
                continue
            destination.parent.mkdir(parents=True,exist_ok=True)
            with TemporaryDirectory(dir=destination.parent) as temp:
                stage=Path(temp)/'seed-42';stage.mkdir()
                for f in FILES:(stage/f).write_bytes(archive.read(prefix+f))
                stage.rename(destination)
        marker=_marker(name);marker.parent.mkdir(parents=True,exist_ok=True)
        data={'archive_sha256':digest,'files_sha256':{n:sha256(archive.read(n)).hexdigest() for n in archive.namelist()},'execution':execution}
        if marker.exists():assert json.loads(marker.read_text())==data
        else:
            temp=marker.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(marker)
    print(f'Collected {name}, {len(raw)} bytes, SHA-256 {digest}',flush=True)

def _verify_installed(name,digest):
    assert json.loads(_marker(name).read_text())['archive_sha256']==digest
    _install_raw(name,digest,_result_archive(name,digest).read_bytes())

def _install(name,digest,length):
    parts=[_part(name,digest,o) for o in range(0,length,CHUNK_BYTES)]
    if not all(p.exists() for p in parts):return
    raw=b''.join(p.read_bytes() for p in parts)
    if len(raw)!=length or sha256(raw).hexdigest()!=digest:
        for p in parts:p.unlink()
        print(f'Bad transport checksum for {name}; resume from zero',flush=True);return
    _install_raw(name,digest,raw)

def _stream_command(pending: dict[str, str], attempt: int) -> list[str]:
    entries = []
    for name, digest in pending.items():
        prefix = _prefix(name, digest)
        offsets = []
        for part in WORK.glob(f"{prefix}*.bin"):
            offset = part.stem.removeprefix(prefix)
            if offset.isdigit() and part.stat().st_size == CHUNK_BYTES and int(offset) % CHUNK_BYTES == 0:
                offsets.append(int(offset))
        skip = ",".join(str(offset) for offset in sorted(offsets))
        entries.append(f"@{{Name='{name}'; Digest='{digest}'; Skip=@({skip})}}")
    ps = f"""
$ErrorActionPreference='Stop'
Set-Location (Join-Path $env:USERPROFILE '{JOB}')
foreach ($task in @({','.join(entries)})) {{
    $name=$task.Name
    $archive=Join-Path (Get-Location).Path "$name.zip"
    if ((Get-FileHash -Algorithm SHA256 $archive).Hash.ToLower() -ne $task.Digest) {{ throw "Result archive checksum mismatch: $name" }}
    $bytes=[IO.File]::ReadAllBytes($archive)
    for ($i=0; $i -lt $bytes.Length; $i+={CHUNK_BYTES}) {{
        if ($task.Skip -contains $i) {{ continue }}
        $part=[Convert]::ToBase64String($bytes,$i,[Math]::Min({CHUNK_BYTES},$bytes.Length-$i))
        [Console]::Out.WriteLine("$name $i $part")
        [Console]::Out.Flush()
        Start-Sleep -Milliseconds 100
    }}
    [Console]::Out.WriteLine("END $name $($bytes.Length)")
    [Console]::Out.Flush()
}}
"""
    options = [] if attempt % 2 else ["-o", "ProxyCommand=none"]
    compressed = b64encode(compress(ps.encode("utf-8"), mtime=0)).decode("ascii")
    bootstrap = (
        f"$m=[IO.MemoryStream]::new([Convert]::FromBase64String('{compressed}')); "
        "$z=[IO.Compression.GzipStream]::new($m,[IO.Compression.CompressionMode]::Decompress); "
        "& ([ScriptBlock]::Create([IO.StreamReader]::new($z).ReadToEnd()))"
    )
    command = '"' + bootstrap + '"'
    if len(command) > COMMAND_LIMIT:
        raise ValueError("Windows resume command too long; collect one cell at a time with --trial")
    return ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=17",
            "-o", "ServerAliveInterval=8", "-o", "ServerAliveCountMax=3",
            *options, "uav-windows", "powershell", "-NoProfile", "-NonInteractive", "-Command", command]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", choices=tuple(TRIALS), action="append",
                        help="Collect only the named completed cell. May be repeated.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--completed-only", dest="require_all", action="store_false",
                           help="Collect only cells with DONE markers (default).")
    selection.add_argument("--require-all", action="store_true",
                           help="Require the DONE marker before making any request.")
    parser.set_defaults(require_all=False)
    args = parser.parse_args()
    log = (WORK / "progress.log").read_text(encoding="utf-8", errors="replace")
    choices = "|".join(re.escape(name) for name in TRIALS)
    done_markers = re.findall(rf"^DONE {TASK} ({choices}) ([a-f0-9]{{64}})$", log, re.M)
    start_markers = re.findall(rf"^START {TASK} ({choices}) ([a-f0-9]{{64}})$", log, re.M)
    requested = tuple(dict.fromkeys(args.trial or TRIALS))
    all_done = dict(done_markers)
    expected = {name: all_done[name] for name in requested if name in all_done}
    if args.require_all and set(all_done) != set(TRIALS):
        raise RuntimeError("Some cells have not emitted DONE markers")
    not_ready = [name for name in requested if name not in expected]
    if not_ready:
        print(f"Pending DONE markers: {', '.join(not_ready)}", flush=True)
    if not expected:
        return
    local_source = (WORK / "source.sha256").read_text().strip()
    if sha256((WORK / "source.zip").read_bytes()).hexdigest() != local_source:
        raise RuntimeError("The local runtime ZIP does not match its recorded SHA-256")
    for name, digest in expected.items():
        if ({value for marker, value in start_markers if marker == name} != {local_source}
                or {value for marker, value in done_markers if marker == name} != {digest}):
            raise RuntimeError(f"Inconsistent START or DONE digests for {name}")
    for name in expected:
        if _marker(name).exists():
            _verify_installed(name, expected[name])
    for attempt in range(1, 9):
        pending = {name: digest for name, digest in expected.items() if not _marker(name).exists()}
        if not pending:
            break
        print(f"Opening continuous log stream, attempt {attempt}", flush=True)
        with subprocess.Popen(_stream_command(pending, attempt), stdout=subprocess.PIPE) as process:
            for line in process.stdout:
                words = line.split()
                if len(words) != 3:
                    continue
                name_bytes, offset_bytes, data = words
                if name_bytes == b"END" and offset_bytes.decode("ascii", errors="replace") in pending and data.isdigit():
                    name = offset_bytes.decode("ascii")
                    _install(name, pending[name], int(data))
                    continue
                name = name_bytes.decode("ascii", errors="replace")
                if name not in pending or not offset_bytes.isdigit():
                    continue
                offset = int(offset_bytes)
                try:
                    block = b64decode(data, validate=True)
                except binascii.Error:
                    continue
                if offset % CHUNK_BYTES or not 0 < len(block) <= CHUNK_BYTES:
                    raise ValueError(f"Unexpected block offset/size for {name}: {offset}/{len(block)}")
                final = _part(name, pending[name], offset)
                stage = final.with_suffix(".part")
                stage.write_bytes(block)
                stage.replace(final)
            process.wait()
    missing = [name for name in expected if not _marker(name).exists()]
    if missing:
        raise RuntimeError(f"Failed to collect: {', '.join(missing)}")


if __name__ == "__main__":
    main()
