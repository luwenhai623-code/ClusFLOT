"""Step 23D continuation for the two CIFAR cohorts only.

The original loader compared enc(proof) with enc(read(lock)). The allocator
sorts INTEGER client IDs numerically. JSON decodes these keys to strings, so
a second sort on the decoded dict orders '10' ahead of '2'. Check exact raw
bytes, the parsed object and the per-image vector. Change no assignment.
"""
import argparse
from pathlib import Path
import json
import run23 as worker
import locks23 as locks


def check_serialization(proof,raw,decoded):
    candidate=worker.enc(proof)
    worker.check(candidate==raw,'raw CIFAR cohort lock')
    worker.check(json.loads(candidate)==decoded,'decoded CIFAR cohort lock')


def load_cifar(archive,rep):
    worker.check(rep in (3,4),'held out draws only')
    worker.check(worker.enc(locks.verify_design())==(locks.LOCKS/'holdout.json').read_bytes(),'holdout manifest')
    worker.check(worker.digest(archive)==locks.run19.frozen['rep0']['archive_sha256'],'CIFAR archive')
    parent=locks.LOCKS/'cifar'
    path=parent/f'rep{rep}.json'
    raw=path.read_bytes()
    lock=json.loads(raw)
    proof,clients,_,rates,domain=locks.run19.plan(rep,archive,parent)
    check_serialization(proof,raw,lock)
    worker.check(worker.digest(parent/f'rep{rep}.u8')==lock['index_sha256'],'CIFAR owners')
    data={flag:{i:(p.arrays('train',offsets[i]),p.arrays('test',offsets[i]),
                   offsets[i],flag and i in domain.shifted_subjects) for i,p in clients.items()}
          for flag,offsets in ((False,domain.initial_offsets),(True,domain.post_shift_offsets))}
    print('VERIFIED LOCK',rep,worker.digest(path),lock['index_sha256'],flush=True)
    return clients,rates,domain,data,lock


def main(archive):
    machine=worker.env()
    selection=worker.read(worker.PICK)
    worker.check(machine==selection['environment'] and worker.choose(selection['validation_scores'])==selection['selected'],'validation')
    for key,h in selection['validation_hashes'].items():
        worker.check(worker.digest(worker.OUT/key/'summary.json')==h,'selection SHA')
    original=worker.init
    def init(*a,**kw):
        s,o,c=original(*a,**kw)
        c.update(loader_correction_sha256=worker.digest(Path(__file__)))
        return s,o,c
    worker.init=init
    try:
        for rep in (3,4):
            batch=load_cifar(archive,rep)
            worker.holdout('cifar',rep,batch)
            del batch
            worker.gc.collect()
            print('HOLDOUT COMPLETE cifar',rep,flush=True)
    finally:worker.init=original
    print('FINISHED continuation',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cifar',type=Path,required=True)
    main(parser.parse_args().cifar)
