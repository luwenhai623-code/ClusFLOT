"""Independent exhaustive overlap replay using raw release rows and a legacy positive control."""
from pathlib import Path
import json, argparse, io
from zipfile import ZipFile
from hashlib import sha256
import numpy as np

ROOT=Path(__file__).resolve().parent


def read_arrays(archive, channels):
    with ZipFile(archive) as outer, ZipFile(io.BytesIO(outer.read('UCI HAR Dataset.zip'))) as z:
        pieces=[]
        for split in ('train','test'):
            root=f'UCI HAR Dataset/{split}/'
            def read(name,dtype):
                return np.fromstring(z.read(root+name).decode('ascii'),sep=' ',dtype=dtype)
            x=np.stack([read(f'Inertial Signals/{name}_{split}.txt','<f4').reshape(-1,128)
                        for name in channels],axis=1)
            pieces.append((x,read(f'y_{split}.txt',int),read(f'subject_{split}.txt',int)))
    return [np.concatenate(parts) for parts in zip(*pieces)]


def check(manifest,x,y,s):
    totals=[0,0,0,0,0]
    for sid in range(1,31):
        p=manifest['clients'][str(sid)]
        tr,te=p['train_indices'],p['test_indices']
        if set(s[tr+te])!={sid} or set(tr)&set(te):
            raise ValueError('index leakage')
        if 'gap_indices' in p:
            g=p['gap_indices']
            for label in range(1,7):
                rows=np.flatnonzero((s==sid)&(y==label)).tolist()
                ordered=[[j for j in a if y[j]==label] for a in (tr,g,te)]
                if not all(ordered) or sum(ordered,[])!=rows or len(ordered[1])!=2:
                    raise ValueError('block order')
        a=x[tr].view('<u4')
        for j in te:
            b=x[j].view('<u4')
            front=(a[:,:,64:]==b[:,:64]).all(axis=(1,2))
            back=(a[:,:,:64]==b[:,64:]).all(axis=(1,2))
            full=(a==b).all(axis=(1,2))
            for k,c in enumerate((front.sum(),back.sum(),full.sum(),front.any() or back.any(),len(tr))):
                totals[k]+=int(c)
    return dict(zip(('test_front_train_back','test_back_train_front','full_matches','affected_tests','pairs'),totals))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    args=parser.parse_args()
    manifest=json.loads((ROOT/'har_split_clean.json').read_bytes())
    data=read_arrays(args.archive,manifest['channels'])
    clean=check(manifest,*data)
    audit=json.loads((ROOT/'audit.json').read_bytes())
    if any(audit['totals'][k]!=v for k,v in clean.items()) or clean['affected_tests'] or clean['full_matches']:
        raise ValueError('byte check failed')
    old=check(json.loads((ROOT/'control'/'har_split.json').read_bytes()),*data)
    if old['affected_tests']!=1940:
        raise ValueError('positive control did not reproduce')
    out=dict(clean=clean,legacy_positive_control=old,
             manifest_sha256=sha256((ROOT/'har_split_clean.json').read_bytes()).hexdigest())
    (ROOT/'independent_audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
