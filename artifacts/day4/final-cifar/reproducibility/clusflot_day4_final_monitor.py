"""Read the local journal and collect only completed remote result archives."""
import json,re,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,'/private/tmp')
from clusflot_day4_final_launch import WORK,TASK,trials
BASE=Path.cwd();DEST=BASE/'artifacts/day4/final-cifar/reproducibility/collected'
known={t['name'] for t in trials()};collected=set()
while collected!=known:
    journal=(WORK/'progress.log').read_text(errors='replace') if (WORK/'progress.log').exists() else ''
    ready=dict(re.findall(rf'^DONE {TASK} ([\w-]+) ([a-f0-9]{{64}})$',journal,re.M))
    assert set(ready)<=known
    for name in ready:
        if name in collected:continue
        print('COLLECTING '+name,flush=True)
        subprocess.run([sys.executable,'/private/tmp/clusflot_day4_final_collect.py','--trial',name],cwd=BASE,check=True)
        marker=json.loads((DEST/(name+'.json')).read_text());assert marker['archive_sha256']==ready[name]
        collected.add(name)
        print('COLLECTED '+name+' '+str(len(collected))+'/10',flush=True)
        subprocess.run([sys.executable,'/private/tmp/clusflot_day4_final_repro_archive.py','--refresh-run'],cwd=BASE,check=True)
    if 'FAILED '+TASK in journal:raise RuntimeError('Remote worker failed; preserved outputs must be inspected')
    if collected!=known:time.sleep(20)
print('ALL_COLLECTED 10/10',flush=True)
