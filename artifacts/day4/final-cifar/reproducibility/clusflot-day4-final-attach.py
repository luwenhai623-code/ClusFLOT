from pathlib import Path
import subprocess,sys
sys.path.insert(0,'/private/tmp')
from clusflot_day4_final_launch import WORK,watch
for attempt in range(2,10):
    progress=WORK/'progress.log'
    offset=progress.stat().st_size if progress.exists() else 0
    print(f'Attach journal byte {offset} attempt {attempt}',flush=True)
    with progress.open('ab',buffering=0) as saved,subprocess.Popen(watch(offset,attempt),stdout=subprocess.PIPE) as p:
        for block in iter(lambda:p.stdout.read1(16384),b''):
            saved.write(block);sys.stdout.buffer.write(block);sys.stdout.buffer.flush()
        status=p.wait()
    if status==0:break
    if status!=255:raise SystemExit(status)
else:raise SystemExit(255)
