"""Prespecified supplemental diagnostics, excluded from all selection."""
from worker21 import *
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cifar',type=Path,required=True)
    p.add_argument('--har',type=Path,required=True)
    args=p.parse_args()
    print('SUPPLEMENT',env(),flush=True)
    batch=har_data.load(args.har,0,validation=True)
    for m in CORE[:2]:
        for v in ('val01','val100'):
            var='sgd'+v[3:]
            key=f'har-r0-{m}-{var}'
            if done(key):continue
            srv,opts,cfg=instance('har',0,m,v,GRID[v],batch)
            cfg.update(variant=var,optimizer='sgd',momentum=.9,weight_decay=.0005,
                runner_sha256=digest(ROOT/'extra21.py'),matched_validation=v,
                excluded_from_selection=True)
            opts.optimizer='sgd'
            rows,logs=[],[]
            advance(srv,opts,cfg,batch,1,40,rows,logs)
            save(key,cfg,rows,logs)
    # Same nine people as the frozen rep0. Only the time of the permanent change varies.
    key='cifar-r0-clusflot-two'
    if not done(key):
        batch=cifar(args.cifar,0)
        srv,opts,cfg=instance('cifar',0,'clusflot','two',.01,batch)
        clients,rates,domain,full,lock=batch
        order=np.random.default_rng(np.random.SeedSequence([0x535447,42])).permutation(sorted(domain.shifted_subjects)).tolist()
        first,second=order[:4],order[4:]
        mid={False:full[False],True:{i:full[i in first][i] for i in clients}}
        cfg.update(drift_after=15,shifts={16:first,26:second},runner_sha256=digest(ROOT/'extra21.py'))
        opts.drift_after=15
        rows,logs=[],[]
        advance(srv,opts,cfg,(clients,rates,domain,mid,lock),1,25,rows,logs)
        advance(srv,opts,cfg,batch,26,40,rows,logs)
        save(key,cfg,rows,logs)
    print('FINISHED supplement')
if __name__=='__main__':main()
