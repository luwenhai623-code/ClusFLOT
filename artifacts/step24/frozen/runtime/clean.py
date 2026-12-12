"""Freeze one ordered split per subject/activity, then audit actual float32 bytes."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from clusflot.har import UCIHARDataset, CHANNELS
from clusflot.har_split import HARClientData, _pool_hash, _canonical_hash

ARCHIVE = 'c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031'
MANIFEST = Path(__file__).resolve().parent.parent / "har_split_clean.json"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def encode(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def pool(archive):
    require(sha256(archive.read_bytes()).hexdigest()==ARCHIVE, 'archive hash mismatch')
    parts=[UCIHARDataset(archive, split) for split in ('train','test')]
    require([len(part) for part in parts]==[7352,2947], 'unexpected split size')
    require(set(parts[0].subject_ids.tolist()).isdisjoint(parts[1].subject_ids.tolist()), 'mixed subjects')
    x,y,s=[torch.cat([getattr(part,field) for part in parts])
           for field in ('signals','targets','subject_ids')]
    require(tuple(x.shape)==(10299,9,128) and x.dtype==torch.float32 and x.isfinite().all(), 'wrong signals')
    return x,y,s


def make_split(x,y,s):
    signal=x.numpy()
    activity,subject=y.numpy(),s.numpy()
    # Maximal exact half-overlap chains are observed, not session identifiers.
    starts=[0]
    for i in range(1,len(x)):
        if (subject[i]!=subject[i-1] or activity[i]!=activity[i-1] or
                signal[i,:,:64].tobytes()!=signal[i-1,:,64:].tobytes()):
            starts.append(i)
    starts.append(len(x))
    clients={}
    for sid in range(1,31):
        train,gap,test=[],[],[]
        for label in range(6):
            rows=np.flatnonzero((subject==sid)&(activity==label)).tolist()
            n=round(.8*(len(rows)-2))
            require(0<n<len(rows)-2, 'activity too small')
            train.extend(rows[:n])
            gap.extend(rows[n:n+2])
            test.extend(rows[n+2:])
        clients[str(sid)]={key:sorted(rows) for key,rows in
                          [('train_indices',train),('gap_indices',gap),('test_indices',test)]}
    return dict(protocol='har-ordered-within-subject-activity-2-window-gap-v1',
                pool_order='official train then official test, zero-based indices in release order',
                gap=2, train_count_rule='round(0.8*(class_size-2))', num_windows=len(x),
                archive_sha256=ARCHIVE, pool_sha256=_pool_hash(x,y,s), channels=list(CHANNELS),
                chain_offsets=starts, clients=clients, split_sha256=_canonical_hash(clients))


def byte_matches(a,b):
    # Key equality compares the entire byte strings, including signed zeros.
    front=Counter(row[:,:64].tobytes() for row in a)
    back=Counter(row[:,64:].tobytes() for row in a)
    whole=Counter(row.tobytes() for row in a)
    matches=[(back[row[:,:64].tobytes()],front[row[:,64:].tobytes()],whole[row.tobytes()]) for row in b]
    return dict(test_front_train_back=sum(v[0] for v in matches),
                test_back_train_front=sum(v[1] for v in matches),
                full_matches=sum(v[2] for v in matches),
                affected_tests=sum(bool(a or b) for a,b,_ in matches),
                pairs=len(a)*len(b))


def audit(m,x,y,s):
    require(m['split_sha256']==_canonical_hash(m['clients']), 'partition hash mismatch')
    require(m['pool_sha256']==_pool_hash(x,y,s), 'signal pool mismatch')
    group={}
    assignment=np.full(len(x),-1,dtype=int)
    data=np.ascontiguousarray(x.numpy(),dtype='<f4')
    for sid in range(1,31):
        c=m['clients'][str(sid)]
        tr,skip,te=[c[name+'_indices'] for name in ('train','gap','test')]
        require(sorted(tr+skip+te)==np.flatnonzero(s.numpy()==sid).tolist(), 'index coverage')
        for category,indices in enumerate((tr,skip,te)):
            assignment[indices]=category
        counts=[]
        for label in range(6):
            rows=np.flatnonzero((s.numpy()==sid)&(y.numpy()==label))
            a=assignment[rows]
            require(set(a)=={0,1,2} and (np.diff(a)>=0).all() and (a==1).sum()==2, 'chronology or coverage')
            require((a==0).sum()==round(.8*(len(a)-2)), 'bad quota')
            counts.append([int((a==k).sum()) for k in (0,1,2)])
        group[str(sid)]=dict(train=len(tr),test=len(te),discarded=len(skip),
                             by_activity_train_gap_test=counts,**byte_matches(data[tr],data[te]))
    require((assignment>=0).all(),'unassigned windows')
    for a,b in zip(m['chain_offsets'],m['chain_offsets'][1:]):
        require((np.diff(assignment[a:b])>=0).all(), 'noncontiguous run')
    totals={key:sum(c[key] for c in group.values()) for key in group['1'] if key!='by_activity_train_gap_test'}
    require(not any(totals[key] for key in ('test_front_train_back','test_back_train_front','full_matches','affected_tests')),
            f"OVERLAP: {totals}")
    bounds={key:[min(c[key] for c in group.values()),max(c[key] for c in group.values())] for key in ('train','test')}
    retained=[c['train']+c['test'] for c in group.values()]
    bounds['retained']=[min(retained),max(retained)]
    bounds['original']=[min(retained)+12,max(retained)+12]
    return dict(passed=True, clients=group, totals=totals, ranges=bounds, subjects_all_six_both=30,
                exact_contiguous_chains=len(m['chain_offsets'])-1,
                comparison='within subject across all activities, C-order little-endian float32 bytes, nine signals')


def verified(archive, freeze=False):
    x,y,s=pool(archive)
    reference=make_split(x,y,s)
    if freeze and not MANIFEST.exists():
        with MANIFEST.open('xb') as stream:
            stream.write(encode(reference))
    raw=MANIFEST.read_bytes()
    require(raw==encode(reference), 'noncanonical or altered frozen split')
    m=json.loads(raw)
    report=audit(m,x,y,s)
    report.update(manifest_sha256=sha256(raw).hexdigest(),pool_sha256=m['pool_sha256'],archive_sha256=ARCHIVE)
    clients={}
    for sid in range(1,31):
        c=m['clients'][str(sid)]
        clients[sid]=HARClientData(*[(x[c[k]],y[c[k]]) for k in ('train_indices','test_indices')])
    return clients,report


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('--freeze',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    _,result=verified(args.archive,args.freeze)
    if args.freeze:
        MANIFEST.with_name('audit.json').write_bytes(encode(result))
    print(json.dumps({k:v for k,v in result.items() if k!='clients'},indent=2))
