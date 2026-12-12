"""Rebuild the official-image allocation, without training or loading PyTorch."""
import argparse
from collections import Counter
import hashlib,json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'runtime'))
from clusflot.cifar_split import _read_archive

def req(cond,why):
    if not cond:raise ValueError(why)

def verify(archive,results):
    with archive.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    req(sha=='6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce','archive')
    raw=_read_archive(archive)
    output={'archive_sha256':sha,'reconstructed':[]}
    streams=set()
    for rep in range(3):
        plan=json.loads((results/f'rep{rep}.json').read_bytes())
        seed=42+rep
        req(plan['seed']==seed and plan['rep']==rep,'rep')
        seeds=[42,43,44,45] if rep==0 else [
            int(np.random.SeedSequence(seed,spawn_key=(j,)).generate_state(1)[0]) for j in range(4)]
        req(plan['streams']==dict(zip(('partition','width','domain','drift'),seeds)),'streams')
        streams.update(seeds)
        ids=np.arange(1,31)
        w={str(v):i%4*.25 for i,v in enumerate(np.random.default_rng(seeds[1]).permutation(ids))}
        domain=np.random.default_rng(seeds[2]).permutation(ids)
        d={str(v):i//10 for i,v in enumerate(domain)}
        picker=np.random.default_rng(seeds[3])
        cohort=sorted(int(i) for start in (0,10,20) for i in picker.choice(domain[start:start+10],3,replace=False))
        req(w==plan['pruning_rates'] and d==plan['initial_label_offsets'] and
            cohort==plan['shifted_subjects'] and plan['post_shift_label_offsets']==
            {i:(v+int(int(i) in cohort))%3 for i,v in d.items()},'participants')
        raw_assign=(results/f'rep{rep}.u8').read_bytes()
        req(len(raw_assign)==60000,'length')
        h=hashlib.sha256(b'cifar10-client-assignment-v1\0')
        files=[]
        for n,side in enumerate(('train','test'),1):
            labels=raw[side][1]
            seq=np.random.SeedSequence(seeds[0],spawn_key=(n,))
            generator=np.random.default_rng(seq)
            rebuilt=np.zeros(len(labels),dtype='u1')
            for label in range(10):
                indices=generator.permutation(np.flatnonzero(labels==label))
                # Counts follow a rotating remainder across classes, then ascending client IDs.
                recipients=np.sort(np.arange(label*len(indices),(label+1)*len(indices))%30+1)
                rebuilt[indices]=recipients
            truth=raw_assign[:50000] if n==1 else raw_assign[50000:]
            req(rebuilt.tobytes()==truth,side+' person allocation')
            h.update(side.encode()+b'\0'+truth)
            files.append({'split':side,'images':len(labels),'participant_sha256':hashlib.sha256(truth).hexdigest(),
                'counts':{str(i):np.bincount(labels[rebuilt==i],minlength=10).tolist() for i in ids}})
        req(h.hexdigest()==plan['manifest_sha256'],'manifest')
        output['reconstructed'].append(dict(rep=rep,seed=seed,manifest_sha256=h.hexdigest(),splits=files,
            assignments_verified=60000,widths_verified=30,domains_verified=30,shift_verified=cohort))
    req(len(streams)==12,'colliding seeds')
    return output
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--archive',required=True,type=Path)
    p.add_argument('--results',default=ROOT/'results',type=Path)
    p.add_argument('--out',default=ROOT/'allocation_replay.json',type=Path)
    a=p.parse_args()
    check=verify(a.archive,a.results)
    a.out.write_text(json.dumps(check,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    for row in check['reconstructed']:
        print(row['rep'],row['manifest_sha256'],row['shift_verified'])
