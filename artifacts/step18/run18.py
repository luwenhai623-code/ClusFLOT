"""Seed-42 matched HAR and CIFAR-10 drift ablations. No CPU or alternate dataset fallback."""
import argparse
import csv
import json
from pathlib import Path
from hashlib import sha256
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED
from matrix18 import ROOT, NEW, LOCK_SHA, HAR_SHA, digest, policy
sys.path.insert(0,str(ROOT/'runtime'))
import torch
import ot
from clean import encode, verified, require
from clusflot.har import HARCNN
from clusflot.cifar_split import load_cifar10_clients
from clusflot.models.prunable_models import CIFAR10CNN
from run_har_bench import _round, _model_digest, _assign_clients
from ablate18 import AblationServer


def verify(args):
    require(digest(ROOT/'locks.json')==LOCK_SHA,'locks changed')
    locks=json.loads((ROOT/'locks.json').read_bytes())
    require(digest(ROOT/'har_split_clean.json')==HAR_SHA==locks['har']['manifest_sha256'],'HAR manifest')
    clients,audit=verified(args.har)
    require(encode(audit)==(ROOT/'audit.json').read_bytes(),'overlap audit')
    require(digest(args.cifar)==locks['cifar']['archive_sha256'],'CIFAR archive')
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported() and torch.cuda.device_count()==1,'CUDA')
    env=dict(gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),cuda=torch.version.cuda,
             pot=ot.__version__,threads=torch.get_num_threads())
    require(env==dict(gpu='NVIDIA GeForce RTX 5060 Ti',torch='2.9.1+cu128',cuda='12.8',
                      pot='0.9.7.post1',threads=1),'environment mismatch')
    paths=[ROOT/x for x in ('ablate18.py','matrix18.py','run18.py','locks.json')]
    paths+=sorted((ROOT/'runtime').rglob('*.py'))
    proof=dict(env=env,audit=audit,files={p.relative_to(ROOT).as_posix():digest(p) for p in paths})
    return clients,locks,proof


def prepare(clients,d,lock):
    people=dict(sorted(clients.items()))
    rates,scenario=_assign_clients(list(people),42)
    for x,k in [(rates,'pruning_rates'),(scenario.initial_offsets,'initial_label_offsets'),
                (scenario.post_shift_offsets,'post_shift_label_offsets')]:
        require({str(i):v for i,v in x.items()}==lock[k],k)
    require(sorted(scenario.shifted_subjects)==lock['shifted_subjects'],'cohort')
    data={}
    for after,offsets in [(False,scenario.initial_offsets),(True,scenario.post_shift_offsets)]:
        data[after]={}
        for i,c in people.items():
            params={'label_offset' if d=='har' else 'rotation_quarters':offsets[i]}
            data[after][i]=(c.arrays('train',**params),c.arrays('test',**params),offsets[i],
                            after and i in scenario.shifted_subjects)
    return people,rates,scenario,data


def run(key,series,lock,proof,folder):
    ds,arm=key.split('-',1)
    people,rates,scenario,data=series
    vision=ds=='cifar'
    torch.manual_seed(42)
    initial=CIFAR10CNN(groupnorm=True) if vision else HARCNN()
    require(_model_digest(initial)==lock['initial_model_sha256'],'initial model')
    settings=policy(ds,arm)
    server=AblationServer(initial,rates,lock['r1_clusters'],settings)
    args=argparse.Namespace(seed=42,scenario='feature-drift' if vision else 'drift',drift_after=20,
        rounds=40,method='clusflot',device='cuda',vision_fast_path=vision,optimizer=lock['optimizer'],
        batch_size=lock['batch_size'],lr=lock['lr'],local_epochs=3,sar_lambda=settings['sar_lambda'])
    cfg={**lock,**vars(args),**proof['env'],'key':key,'policy':settings,
         'detector':dict(window=5,kappa=2.,relative_floor=.08,cooldown=3,refresh=5,
                         layers=[0,3,4] if vision else [0,1,2],reference='cluster_mean'),
         'initialization':'prefix','frozen_labels_source':ds+'-full',
         'optimizer_options':dict(momentum=.9,weight_decay=.0005) if vision else {}}
    folder.mkdir()
    (folder/'config.json').write_bytes(encode(cfg))
    real=ot.emd
    total=0
    def counted(*a,**kw):
        nonlocal total
        total+=1
        return real(*a,**kw)
    ot.emd=counted
    try:
        with (folder/'rounds.csv').open('w',newline='',encoding='utf8') as f,(folder/'clients.jsonl').open('wb') as log:
            for t in range(1,41):
                before=total
                row,persons=_round(server,people,scenario,t,args,data)
                require(total-before==row['emd_solves'],'solver mismatch')
                if t==1:
                    require({str(i):p['pre']['correct'] for i,p in persons.items()}==lock['r1_pre_correct'],'R1 predictions')
                    require({str(i):p['cluster'] for i,p in persons.items()}==lock['r1_clusters'],'R1 partition')
                    writer=csv.DictWriter(f,fieldnames=list(row))
                    writer.writeheader()
                    for i,state in server.clients.items():
                        persons[i]['r1_upload_sha256']=_model_digest(state.proxy)
                writer.writerow(row)
                log.write((json.dumps(dict(round=t,clients=persons),allow_nan=False)+'\n').encode())
                if t in (1,21) or t%5==0:
                    f.flush()
                    log.flush()
                    print('RUN',key,t,round(row['macro_accuracy'],6),total,flush=True)
    finally:
        ot.emd=real
    (folder/'summary.json').write_bytes(encode(dict(rounds_completed=40,last_round=row,total_emd_solves=total)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--har',type=Path,required=True)
    parser.add_argument('--cifar',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=ROOT/'results')
    parser.add_argument('--only',nargs='+',choices=NEW)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic=True
    clients,locks,proof=verify(args)
    print('AUDIT OK',HAR_SHA,proof['env'],flush=True)
    dest=args.output
    dest.mkdir(exist_ok=True,parents=True)
    receipt=dest/'worker18.json'
    if receipt.exists():require(encode(proof)==receipt.read_bytes(),'worker changed')
    else:receipt.write_bytes(encode(proof))
    series={'har':prepare(clients,'har',locks['har'])}
    for key in args.only or NEW:
        ds=key.split('-')[0]
        if ds not in series:
            images,partition=load_cifar10_clients(args.cifar,scenario='feature',seed=42,beta=.3)
            require(partition['assignment_sha256']==locks[ds]['manifest_sha256'],'partition')
            series[ds]=prepare(images,ds,locks[ds])
        final=dest/key
        if not (final/'summary.json').exists():
            tmp=dest/(key+'.partial-'+str(time.time_ns()))
            run(key,series[ds],locks[ds],proof,tmp)
            tmp.rename(final)
        bundle=dest/(key+'.zip')
        if not bundle.exists():
            temp=bundle.with_suffix('.tmp')
            with ZipFile(temp,'w',ZIP_DEFLATED,compresslevel=6) as zip_out:
                for p in sorted(final.iterdir()):zip_out.write(p,key+'/'+p.name)
                zip_out.write(receipt,receipt.name)
            temp.rename(bundle)
        print('DONE',key,digest(bundle),flush=True)
    print('FINISHED',flush=True)


if __name__=='__main__':main()
