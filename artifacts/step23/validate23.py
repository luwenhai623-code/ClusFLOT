"""Step 23A. Read the training-only pool and freeze the two grids before testing."""
import sys
from pathlib import Path
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'frozen'))
from worker21 import *
import worker21
OUT=BASE/'results'
worker21.OUT=OUT
PRIMARY=('subflot','hybrid')

def choose(scores):
    return {m:GRID[max(group,key=lambda v:(statistics.mean(group[v]),-GRID[v]))] for m,group in scores.items()}

def validate(archive):
    machine=env()
    print('ENV',machine,flush=True)
    scores={m:{v:[] for v in GRID} for m in PRIMARY}
    summaries={};ledger={}
    for r in range(3):
        batch=har_data.load(archive,r,validation=True)
        check(sum(len(v[0][1]) for v in batch[3][False].values())==6164,'training pool')
        check(sum(len(v[1][1]) for v in batch[3][False].values())==1430,'validation pool')
        for v,lam in GRID.items():
            for m in PRIMARY:
                key=f'har-r{r}-{m}-{v}'
                folder=OUT/key
                if not done(key):
                    srv,opts,cfg=instance('har',r,m,v,lam,batch)
                    cfg.update(runner_sha256=digest(BASE/'validate23.py'),step='23A',optimizer_selection='train_nested_only')
                    rows,logs=[],[]
                    advance(srv,opts,cfg,batch,1,40,rows,logs)
                    save(key,cfg,rows,logs)
                    del srv;gc.collect()
                stats=read(folder/'summary.json')
                scores[m][v].append(stats['mean_post_21_40'])
                summaries[key]=digest(folder/'summary.json')
                ledger[key]={**stats['files'],'summary.json':summaries[key]}
    best=choose(scores)
    folder=OUT/'selection'
    folder.mkdir(exist_ok=True)
    selection=dict(selected=best,grid=GRID,validation_scores=scores,validation_hashes=summaries,
        validation_sha256=digest(ROOT/'locks/har/validation.json'),manifest_sha256=digest(ROOT/'har_split_clean.json'),
        assignment_locks=[digest(ROOT/f'locks/har/rep{r}.json') for r in range(3)],environment=machine,
        ledger=ledger,files=code(),runner_sha256=digest(BASE/'validate23.py'),
        policy='Maximize the unweighted average of the three R21-40 all-client macro validation Post means. Tie breaks toward smaller lambda.')
    put(folder/'selection_step23.json',enc(selection))
    if not done('selection'):package(folder)
    print('SELECTED',best,flush=True)
    print('FINISHED grid',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--har',required=True,type=Path)
    validate(parser.parse_args().har)
