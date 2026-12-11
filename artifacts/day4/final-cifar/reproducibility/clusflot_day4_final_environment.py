"""Read only Python/package metadata, without importing GPU frameworks."""
import base64,json,subprocess,sys
from pathlib import Path
sys.path.insert(0,'/private/tmp')
from clusflot_day4_final_launch import ssh,encode,WORK
program='''import importlib.metadata as m,json,sys,platform
packages={}
for name in ('torch','torchvision','POT','numpy','scipy','scikit-learn'):
 try:packages[name]=m.version(name)
 except m.PackageNotFoundError:packages[name]=None
print(json.dumps({'python':sys.version,'platform':platform.platform(),'packages':packages,'collection':'importlib.metadata; no torch/torchvision/POT import or GPU initialization'}))
'''
encoded=base64.b64encode(program.encode()).decode()
script=f'''$ErrorActionPreference='Stop'
$python=Join-Path $env:USERPROFILE 'ClusFLOT-Day1/.venv-gpu/Scripts/python.exe'
& $python -c "import base64;exec(base64.b64decode('{encoded}'))"
exit $LASTEXITCODE
'''
for attempt in range(1,9):
 try:r=subprocess.run(ssh(encode(script),attempt),capture_output=True,timeout=40)
 except subprocess.TimeoutExpired:continue
 if r.returncode==0:
  data=json.loads(r.stdout.decode('utf-8-sig'));break
 if r.returncode!=255:raise RuntimeError(r.stderr.decode(errors='replace'))
else:raise RuntimeError('Metadata SSH unavailable')
p=Path('artifacts/day4/final-cifar/reproducibility/environment.json');p.write_text(json.dumps(data,indent=2)+'\n')
print(json.dumps(data,indent=2))
