"""Optional queue for a replica with a verified Step 21–22 tree in the parent."""
from pathlib import Path
import sys,time,subprocess,json,hashlib
while True:
    text=Path('grid.log').read_text()
    if 'FINISHED grid' in text:break
    if 'Traceback (' in text:raise SystemExit('Validation failed')
    time.sleep(5)
from reference23 import extract
from locks23 import run19,common21
common21.env()
# Reconstruct byte-identical input receipts on the training host.
data=(json.dumps(extract(Path('../clusflot-step21-22')),indent=2,sort_keys=True)+'\n').encode()
run19.put(Path('reference23.json'),data)
for r in (3,4):
    run19.plan(r,Path(sys.argv[sys.argv.index('--cifar')+1]),Path('locks/cifar'))
for path,h in json.loads(Path('transport23.json').read_bytes()).items():
    if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=h:raise ValueError(path)
subprocess.run([sys.executable,'-B','-u','run23.py',*sys.argv[1:]],check=True)
