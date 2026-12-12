"""Rebuild all gradual label fractions locally. No optimization steps."""
from pathlib import Path
import argparse
import csv
from hashlib import sha256
from run17 import _assign_clients, verified, inputs, torch, require, MANIFEST
from matrix import SHA

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path, default=Path('gradual_counts.csv'))
    args=parser.parse_args()
    torch.set_num_threads(1)
    require(sha256(MANIFEST.read_bytes()).hexdigest()==SHA,'frozen split')
    clients,audit=verified(args.archive)
    _,sc=_assign_clients(list(clients),42)
    stages=inputs(clients,sc)['gradual']
    rows=[]
    for i in clients:
        for pos,side in enumerate(('train','test')):
            x,old=stages[0][i][pos]
            new=stages[5][i][pos][1]
            marked=torch.zeros_like(old,dtype=torch.bool)
            for phase in range(1,6):
                x2,y=stages[phase][i][pos]
                mask=y.ne(old)
                n=round(len(y)*phase/5) if i in sc.shifted_subjects else 0
                require(torch.equal(x,x2) and (~marked|mask).all().item(),'membership or nesting')
                require(torch.equal(y[mask],new[mask]) and mask.sum().item()==n,'remap size')
                marked=mask
                rows.append(dict(subject=i,split=side,first_round=14+phase*2,phase=phase,
                                 remapped=n,windows=len(y),mask_sha256=sha256(mask.numpy().tobytes()).hexdigest()))
    with args.output.open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for phase in range(1,6):
        print('phase',phase,[(side,sum(r['remapped'] for r in rows if r['phase']==phase and r['split']==side)) for side in ('train','test')])
    print('PASS',len(rows),'subject/split/phase checks',audit['totals'])

if __name__=='__main__':
    main()
