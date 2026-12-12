"""Clean HAR, seed 42. Every entry point rechecks the split before any training."""
import argparse
from hashlib import sha256
from pathlib import Path
import json
import os
import sys
from zipfile import ZipFile, ZIP_DEFLATED
import traceback

import torch
import ot
from clean import MANIFEST, encode, require, verified
from clusflot.har import HARCNN
from run_har_bench import _assign_clients, _model_digest, _round
from step16_server import ARMS, MatchedServer
import csv

ROOT=MANIFEST.parent
FROZEN='634a02ad6637be1aa72c0980a21512c2099b9b92a85da31c5576791096656e46'


def run_arm(arm, clients, audit, output, device):
    torch.manual_seed(42)
    rates,scenario=_assign_clients(list(clients),42)
    initial=HARCNN()
    server=MatchedServer(initial,rates,arm)
    args=argparse.Namespace(seed=42,scenario='drift',drift_after=20,rounds=40,optimizer='adam',
                            method='clusflot',batch_size=64,local_epochs=3,lr=.002,device=device,sar_lambda=1.)
    config=dict(**vars(args),arm=arm,alignment=server.map_kind,direction=server.origin,
                initial_model_sha256=_model_digest(initial),manifest_sha256=audit['manifest_sha256'],
                archive_sha256=audit['archive_sha256'],pool_sha256=audit['pool_sha256'],
                pruning_rates=rates,initial_label_offsets=scenario.initial_offsets,
                post_shift_label_offsets=scenario.post_shift_offsets,
                shifted_subjects=sorted(scenario.shifted_subjects),alpha=.5,reset_alpha=.9,
                cache_period=5,window=5,kappa=2.,direction_layers=['features.0','features.3','classifier'],
                warmup='common prefix, C on pre-routing coordinates, Ward',
                torch=str(torch.__version__),cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if device=='cuda' else None,
                threads=torch.get_num_threads(),pot=ot.__version__)
    data={}
    for after,offsets in [(False,scenario.initial_offsets),(True,scenario.post_shift_offsets)]:
        data[after]={i:(c.arrays('train',offsets[i]),c.arrays('test',offsets[i]),
                        offsets[i],after and i in scenario.shifted_subjects) for i,c in clients.items()}

    output.mkdir(parents=True,exist_ok=False)
    (output/'config.json').write_bytes(encode(config))
    count=0
    real_solver=ot.emd
    def counted(*args,**kwargs):
        nonlocal count
        count+=1
        return real_solver(*args,**kwargs)
    ot.emd=counted
    rows=[]
    try:
        with (output/'rounds.csv').open('w',newline='',encoding='utf-8') as f, (output/'clients.jsonl').open('wb') as out:
            for t in range(1,41):
                start=count
                row,detail=_round(server,clients,scenario,t,args,data)
                require(count-start==row['emd_solves'],'actual vs accounted EMD')
                require(not server.fixed or count==0,'fixed prefix ran EMD')
                if t==1:
                    writer=csv.DictWriter(f,fieldnames=list(row))
                    writer.writeheader()
                    for i,state in server.clients.items():
                        detail[i]['r1_upload_sha256']=_model_digest(state.proxy)
                writer.writerow(row)
                f.flush()
                rows.append(row)
                out.write((json.dumps({'round':t,'clients':detail},allow_nan=False)+'\n').encode())
                out.flush()
                print(f"{arm} R{t:02} macro={row['macro_accuracy']:.5f} shift={row['shift_group_accuracy']:.5f} "
                      f"flags={row['triggered']} moved={row['migrated']} emd={count-start}",flush=True)
    finally:
        ot.emd=real_solver
    (output/'summary.json').write_bytes(encode(dict(rounds_completed=len(rows),total_emd_solves=count,last_round=rows[-1])))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'results')
    parser.add_argument('--only',choices=list(ARMS),nargs='+')
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    args=parser.parse_args()
    torch.set_num_threads(1)
    require(sha256(MANIFEST.read_bytes()).hexdigest()==FROZEN,'Frozen file SHA mismatch')
    clients,audit=verified(args.archive)
    require(encode(audit)==(ROOT/'audit.json').read_bytes(),'Audit reproduction failed')
    args.output.mkdir(exist_ok=True,parents=True)
    receipt=dict(audit=audit,files={p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest()
                                  for p in sorted((ROOT/'runtime').rglob('*.py'))})
    receipt_file=args.output/'worker_audit.json'
    if receipt_file.exists():
        require(receipt_file.read_bytes()==encode(receipt),'Worker source changed')
    else:
        receipt_file.write_bytes(encode(receipt))
    print('AUDIT OK',FROZEN,audit['totals'],flush=True)
    if args.device=='cuda':
        torch.backends.cudnn.deterministic=True
        torch.cuda.init()
    for arm in args.only or ARMS:
        dest=args.output/arm
        if not (dest/'summary.json').exists():
            run_arm(arm,clients,audit,dest,args.device)
        print('COMPLETE',arm,flush=True)
        tmp=args.output/(arm+'.zip.tmp')
        with ZipFile(tmp,'w',ZIP_DEFLATED) as z:
            for file in dest.iterdir():
                z.write(file,arm+'/'+file.name)
            z.write(receipt_file,receipt_file.name)
        tmp.replace(args.output/(arm+'.zip'))


if __name__=='__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
