"""Attach to a durable worker journal without controlling or restarting training."""
import argparse,json,sys,time
from pathlib import Path
from clusflot_day4_final_worker import process_identity
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--offset',type=int,default=0);a=p.parse_args();offset=a.offset
startup=time.monotonic()
while True:
    log=ROOT/'progress.log'
    if log.exists():
        with log.open('rb') as s:s.seek(offset);block=s.read()
        if block:sys.stdout.buffer.write(block);sys.stdout.buffer.flush();offset+=len(block)
    if (ROOT/'worker.done.json').exists():raise SystemExit(0)
    if (ROOT/'worker.failed.json').exists():raise SystemExit(2)
    state=ROOT/'worker.process.json'
    if state.exists():
        info=json.loads(state.read_text())
        if process_identity(info['pid'])!=info['creation'] and time.monotonic()-startup>30:
            sys.stderr.write('Supervisor stopped; re-run launcher to resume an existing cell, never retrain it.\n')
            raise SystemExit(3)
    elif time.monotonic()-startup>30:raise SystemExit('Worker did not start within 30 seconds')
    time.sleep(0.5)
