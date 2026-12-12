"""Run Step 17 on the frozen CUDA environment. One process, one cell at a time."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'runtime'))
import torch
import numpy as np
import scipy
import ot
from matrix import JOBS, NEW, CORE, SHA
from clean import verified, encode, require, MANIFEST
from clusflot.har import HARCNN
from clusflot.core.server import Dispatch
from clusflot.models.prunable_models import build_submodel
from clusflot.baselines.mscfl import MSCFLServer, MSCFLUpload, _masked_average
from clusflot.baselines.subflot import SubFLOTServer
import prefix
from step16_server import MatchedServer
from run_har_bench import (_model_digest, _round, _server, _assign_clients, _gradual_results,
                           GRADUAL_LEVELS)


def prefix_packet(full, rho, alpha):
    model = build_submodel(full, rho, channel_indices=prefix.indices(full,rho))
    return Dispatch(model, 0, rho, alpha, 3)


class PrefixFirstSubFLOT(SubFLOTServer):
    @torch.no_grad()
    def dispatch(self, round_id, client_id):
        if round_id == 1:
            self._dispatch_solves[client_id] = 0
            return prefix_packet(self.model,self.pruning_rates[client_id],.5)
        return super().dispatch(round_id,client_id)


class PrefixFirstMSCFL:
    """A single common prefix round, then standard MSCFL on learned masks."""
    def __init__(self, model, rates):
        self.engine = MSCFLServer(model, rates, clusters=3, hamming_threshold=1.1)

    @torch.no_grad()
    def dispatch(self, round_id, client_id):
        if round_id == 1:
            return prefix_packet(self.engine.models[0], self.engine.pruning_rates[client_id], 1.)
        return self.engine.dispatch(round_id-1,client_id)

    @torch.no_grad()
    def finish_round(self, round_id, dispatches, uploads):
        if round_id > 1:
            return self.engine.finish_round(round_id-1, dispatches, uploads)
        ref = self.engine.models[0]
        members = [MSCFLUpload(u.model,u.samples,prefix.indices(ref, dispatches[i].rho))
                   for i,u in uploads.items()]
        self.engine.models[0] = _masked_average(ref,members)
        # The leading positions are known at the server. No L1 mask exists in this round.
        records = {i:dict(source_cluster=0, cluster=0, hamming_distance=None, threshold=None,
                          triggered=False, migrated=False, dispatch_alpha=1.,migration_age=3) for i in uploads}
        return dict(emd_solves=0, strategy='common_prefix', cluster_sizes={0:len(records)},
                    reclustered=False,clients=records)


def server_for(method, initial, rates):
    if method in CORE:
        return MatchedServer(initial, rates, method)
    if method == 'MSCFL':
        return PrefixFirstMSCFL(initial, rates)
    if method == 'SubFLOT':
        return PrefixFirstSubFLOT(initial, rates)
    return _server(method.lower(), initial, rates)[0]


def receipt(archive):
    require(sha256(MANIFEST.read_bytes()).hexdigest()==SHA, 'split digest')
    data, audit = verified(archive)
    require(audit['passed'] and (ROOT/'audit.json').read_bytes()==encode(audit),'failed audit')
    require(torch.cuda.is_available() and torch.cuda.device_count()==1, 'single GPU required')
    env = dict(gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),cuda=torch.version.cuda,
               threads=torch.get_num_threads(),pot=ot.__version__)
    require(env==dict(gpu='NVIDIA GeForce RTX 5060 Ti',torch='2.9.1+cu128',cuda='12.8',threads=1,
                      pot='0.9.7.post1'), 'Step 16 environment mismatch')
    paths = [ROOT/'matrix.py',ROOT/'run17.py',*sorted((ROOT/'runtime').rglob('*.py'))]
    files = {p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest() for p in paths}
    return data, dict(audit=audit,files=files,env=env,python=platform.python_version(),
                      numpy=np.__version__,scipy=scipy.__version__)


def inputs(clients, scenario):
    data={}
    for after, offsets in [(False,scenario.initial_offsets),(True,scenario.post_shift_offsets)]:
        data[after]={i:(c.arrays('train',offsets[i]),c.arrays('test',offsets[i]),
                       offsets[i],after and i in scenario.shifted_subjects) for i,c in clients.items()}
    gradual=_gradual_results(data[False],data[True],scenario.shifted_subjects)
    return {'static':data, 'abrupt':data, 'gradual':gradual}


def one(key, clients, rates, scenario, data, receipt, folder):
    name,seed,method=JOBS[key]
    torch.manual_seed(seed)
    initial=HARCNN()
    server=server_for(method,initial,rates)
    args=argparse.Namespace(method='clusflot' if method in CORE else method.lower(),seed=seed,
        scenario={'abrupt':'drift'}.get(name,name),drift_after=20,rounds=40,optimizer='adam',
        batch_size=64,local_epochs=3,lr=.002,device='cuda',sar_lambda=1.,mscfl_pre_epochs=1)
    config=dict(**vars(args), arm=method, protocol_seed=42, initial_model_sha256=_model_digest(initial),
        **{k:receipt['audit'][k] for k in ('archive_sha256','pool_sha256','manifest_sha256')},
        **receipt['env'], pruning_rates=rates, initial_label_offsets=scenario.initial_offsets,
        post_shift_label_offsets=scenario.post_shift_offsets,shifted_subjects=sorted(scenario.shifted_subjects),
        warmup='R1 fixed prefix', alpha=.5 if method in CORE or method=='SubFLOT' else None,
        effective_sar_lambda=1. if method in CORE or method=='SubFLOT' else 0.)
    if method in CORE:
        config.update(direction=server.origin,alignment=server.map_kind,reset_alpha=.9,window=5,
                      kappa=2.,cache_period=5,direction_layers=['features.0','features.3','classifier'])
    if method=='MSCFL':
        config.update(first_mask_hc_round=2,hamming_threshold=1.1)
    if name=='gradual':
        config.update(gradual_schedule={k:v/5 for k,v in GRADUAL_LEVELS.items()})
    folder.mkdir(parents=True,exist_ok=False)
    (folder/'config.json').write_bytes(encode(config))
    real_solver=ot.emd
    count=0
    def counted(*a,**kw):
        nonlocal count
        count+=1
        return real_solver(*a,**kw)
    ot.emd=counted
    try:
        with (folder/'rounds.csv').open('w',newline='',encoding='utf8') as f, (folder/'clients.jsonl').open('wb') as log:
            for t in range(1,41):
                # In R1, MSCFL uses the same CE prefix trainer as the two slicing baselines.
                protocol=args
                if t==1 and method=='MSCFL':
                    protocol=argparse.Namespace(**{**vars(args),'method':'heterofl'})
                start=count
                row,people=_round(server,clients,scenario,t,protocol,data[name])
                require(count-start==row['emd_solves'], 'solver count')
                if t==1:
                    writer=csv.DictWriter(f,fieldnames=list(row))
                    writer.writeheader()
                    if method in CORE:
                        for i,state in server.clients.items():
                            people[i]['r1_upload_sha256']=_model_digest(state.proxy)
                writer.writerow(row)
                log.write((json.dumps(dict(round=t,clients=people),allow_nan=False)+'\n').encode())
                if t%10==0 or t==1:
                    f.flush()
                    log.flush()
                    print('RUN',key,t,round(row['macro_accuracy'],6),count,flush=True)
    finally:
        ot.emd=real_solver
    # Replay the R1 dispatch on an independent fresh server outside the timed interval.
    check=server_for(method,initial,rates)
    digests={}
    for i,rho in rates.items():
        a=_model_digest(check.dispatch(1,i).model)
        b=_model_digest(prefix_packet(initial,rho,1.).model)
        require(a==b,'not a prefix')
        digests[i]=a
    (folder/'summary.json').write_bytes(encode(dict(last_round=row,rounds_completed=40,
        total_emd_solves=count, checked_prefix_digests=digests)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'results')
    parser.add_argument('--only',nargs='+',choices=NEW)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic=True
    clients,meta=receipt(args.archive)
    print('AUDIT OK',SHA,meta['env'],flush=True)
    rates,scenario=_assign_clients(list(clients),42)
    data=inputs(clients,scenario)
    dest=args.output
    dest.mkdir(exist_ok=True,parents=True)
    proof=dest/'step17_worker.json'
    if proof.exists():
        require(proof.read_bytes()==encode(meta),'worker changed')
    else:
        proof.write_bytes(encode(meta))
    for key in args.only or NEW:
        finished=dest/key
        if not (finished/'summary.json').exists():
            tmp=dest/(key+'.partial-'+str(time.time_ns()))
            one(key,clients,rates,scenario,data,meta,tmp)
            tmp.rename(finished)
        bundle=dest/(key+'.zip')
        if not bundle.exists():
            temp=bundle.with_suffix('.tmp')
            with ZipFile(temp,'w',ZIP_DEFLATED,compresslevel=6) as z:
                for p in sorted(finished.iterdir()):
                    z.write(p,key+'/'+p.name)
                z.write(proof,proof.name)
            temp.rename(bundle)
        print('DONE',key,sha256(bundle.read_bytes()).hexdigest(),flush=True)
    print('FINISHED',flush=True)


if __name__=='__main__':
    main()
