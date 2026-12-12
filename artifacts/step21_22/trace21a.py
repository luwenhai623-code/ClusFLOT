"""Controlled prefix experiment. No model selection. Only the channel-index getter is forced."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,csv,contextlib,hashlib,json,itertools
from common21 import *
from clusflot.core.ot_align import PlanCache
from statistics import mean
def flat(model):
    return torch.cat([x.detach().cpu().contiguous().view(-1) for x in model.state_dict().values()])
def hashed(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()
def experiment(mode,arm,series,path,initial_sha):
    clients,rates,domain,data,lock=series
    torch.manual_seed(42)
    initial=CIFAR10CNN(groupnorm=True)
    check(hb._model_digest(initial)==initial_sha,'initial')
    server,_=hb._server('clusflot',initial,rates,clusflot_alpha=.7,clusflot_embedding_c=True,
                         clusflot_active_conv1_direction=True,clusflot_cluster_mean_direction=True)
    server.prefix_alignment=arm=='native'
    opts=argparse.Namespace(seed=42,scenario='feature-drift',drift_after=20,method='clusflot',device='cuda',
                             vision_fast_path=True,optimizer='sgd',lr=.01,local_epochs=3,batch_size=128,sar_lambda=.01)
    snap={k:{} for k in ['aggregate','download','first_gradient','upload','arithmetic_control']}
    orig_selected=PlanCache.selected
    if arm!='native':
        PlanCache.selected=property(lambda cache:tuple(torch.arange(p.shape[1]) for p in cache.plans))
    step=torch.optim.SGD.step
    def capture(opt,*a,**kw):
        if person not in snap['first_gradient']:
            snap['first_gradient'][person]=torch.cat([p.grad.detach().cpu().contiguous().view(-1)
                           for g in opt.param_groups for p in g['params']])
        return step(opt,*a,**kw)
    try:
        with (path/(mode+'-'+arm+'.jsonl')).open('wb') as log:
            for t in range(1,7):
                packs,ups,people={},{},{}
                for person in clients:
                    pack=server.dispatch(t,person)
                    packs[person]=pack
                    if t==2:
                        snap['download'][person]=flat(pack.model)
                        state=server.clients[person]
                        snap['arithmetic_control'][person]=flat(prefix.project(server.models[state.cluster],state.proxy,state.cache,
                                                             downlink=True,alpha=pack.alpha))
                        torch.optim.SGD.step=capture
                    try:
                        up,row=hb._one_client(pack,*data[False][person][:2],t,person,opts)
                    finally:torch.optim.SGD.step=step
                    if t==2:snap['upload'][person]=flat(up.model)
                    ups[person]=up
                    people[person]=dict(pre=row['pre'],post=row['post'],training=row['training'],rho=rates[person])
                feedback=server.finish_round(t,packs,ups)
                for i,s in server.clients.items():
                    check(all(torch.equal(x,torch.arange(len(x))) for x in s.cache.selected),'nonprefix')
                    people[i].update(cluster=s.cluster,triggered=feedback['clients'][i]['triggered'])
                if t==1:snap['aggregate']={k:flat(m) for k,m in server.models.items()}
                if t==2:snap['tests']=people
                row=dict(mode=mode,arm=arm,round=t,clients=people,emd=feedback['emd_solves'],
                         pre=mean(p['pre']['accuracy'] for p in people.values()),
                         post=mean(p['post']['accuracy'] for p in people.values()))
                log.write((json.dumps(row,allow_nan=False)+'\n').encode())
                print('TRACE',mode,arm,t,row['post'],flush=True)
    finally:PlanCache.selected=orig_selected
    return snap

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cifar',required=True,type=Path)
    args=parser.parse_args()
    machine=env()
    series=cifar(args.cifar,0)
    folder=ROOT/'results'/'trace'
    folder.mkdir(parents=True)
    info={'env':machine,'lock':series[-1],'source':{f:digest(ROOT/f) for f in ['trace21a.py','common21.py']},
         'workspace':os.environ['CUBLAS_WORKSPACE_CONFIG'],'modes':{}}
    orig=torch.autocast
    orig_cudnn=torch.backends.cudnn.allow_tf32
    orig_tf32=torch.backends.cuda.matmul.allow_tf32
    rows=[]; differences=[]; hashes={}
    for mode in ['fp32','default']:
        fp=mode=='fp32'
        torch.use_deterministic_algorithms(fp)
        torch.backends.cuda.matmul.allow_tf32=False if fp else orig_tf32
        torch.backends.cudnn.allow_tf32=False if fp else orig_cudnn
        torch.autocast=(lambda *a,**k:contextlib.nullcontext()) if fp else orig
        info['modes'][mode]=dict(deterministic=torch.are_deterministic_algorithms_enabled(),amp=not fp,
              cudnn_tf32=torch.backends.cudnn.allow_tf32,matmul_tf32=torch.backends.cuda.matmul.allow_tf32)
        snaps={}
        for arm in ['native','forced','repeat']:
            snaps[arm]=experiment(mode,arm,series,folder,series[-1]['initial_model_sha256'])
        hashes[mode]={}
        for arm,s in snaps.items():
            hashes[mode][arm]={name:{str(i):hashed(x) for i,x in data.items()} for name,data in s.items() if name!='tests'}
        for a,b in itertools.combinations(snaps,2):
            left,right=snaps[a],snaps[b]
            for point in ['aggregate','download','first_gradient','upload','arithmetic_control']:
                for i,tensor in left[point].items():
                    other=right[point][i]
                    rows.append(dict(mode=mode,left=a,right=b,point=point,idx=i,left_sha=hashed(tensor),right_sha=hashed(other),
                        max_abs=float((tensor-other).abs().max()),changed=int((tensor!=other).sum())))
            flags={}
            for side in ['pre','post']:
                for col in ['correct','loss']:
                    diffs=[abs(left['tests'][i][side][col]-right['tests'][i][side][col]) for i in series[0]]
                    flags[side+'_'+col+'_different']=sum(v!=0 for v in diffs)
                    flags[side+'_'+col+'_max']=max(diffs)
            differences.append(dict(mode=mode,left=a,right=b,**flags))
        del snaps
    for fname,records in [('numeric.csv',rows),('correctness.csv',differences)]:
        with (folder/fname).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]))
            w.writeheader();w.writerows(records)
    (folder/'sha256.json').write_bytes(enc(hashes))
    (folder/'config.json').write_bytes(enc(info))
    package(folder)
if __name__=='__main__':main()
