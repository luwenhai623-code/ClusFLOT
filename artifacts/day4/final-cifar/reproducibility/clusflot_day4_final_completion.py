"""Read final durable worker state and recorded process identities; never stop processes."""
import base64,json,subprocess,sys
from pathlib import Path
sys.path.insert(0,'/private/tmp')
from clusflot_day4_final_launch import ssh,encode,JOB,WORK
program='''import datetime,json,pathlib,sys
root=pathlib.Path(sys.argv[1]);sys.path.insert(0,str(root))
from clusflot_day4_final_worker import process_identity
states={}
for file in [root/'worker.process.json',*sorted((root/'cells').glob('*.process.json'))]:
 data=json.loads(file.read_text());states[file.name]={**data,'alive_with_matching_creation_time':bool(data.get('creation') and process_identity(data['pid'])==data['creation'])}
output={'queried_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'worker_done':json.loads((root/'worker.done.json').read_text()),
 'worker_failed_present':(root/'worker.failed.json').exists(),'recorded_process_states':states,
 'remote_files_preserved':True,'action':'read-only state and PID creation-time checks; no training/framework initialization'}
print(json.dumps(output))
'''
encoded=base64.b64encode(program.encode()).decode()
script=f'''$ErrorActionPreference='Stop'
$python=Join-Path $env:USERPROFILE 'ClusFLOT-Day1/.venv-gpu/Scripts/python.exe'
$work=Join-Path $env:USERPROFILE '{JOB}'
& $python -c "import base64;exec(base64.b64decode('{encoded}'))" $work
exit $LASTEXITCODE
'''
for attempt in range(1,9):
 try:r=subprocess.run(ssh(encode(script),attempt),capture_output=True,timeout=40)
 except subprocess.TimeoutExpired:continue
 if r.returncode==0:
  data=json.loads(r.stdout.decode('utf-8-sig'));break
 if r.returncode!=255:raise RuntimeError(r.stderr.decode(errors='replace'))
else:raise RuntimeError('Completion metadata SSH unavailable')
protocol=json.loads((WORK/'protocol.json').read_text());done=data['worker_done']
assert done['source_commit']==protocol['source_commit'] and done['source_sha256']==protocol['source_sha256']
assert done['completed_trials']==[t['name'] for t in protocol['trials']]
assert not data['worker_failed_present'] and len(data['recorded_process_states'])==11
assert not any(p['alive_with_matching_creation_time'] for p in data['recorded_process_states'].values())
p=Path('artifacts/day4/final-cifar/reproducibility/completion.json');p.write_text(json.dumps(data,indent=2)+'\n')
print('Complete: 10 cells, no worker failure, no matching live training/supervisor processes; remote files preserved')
