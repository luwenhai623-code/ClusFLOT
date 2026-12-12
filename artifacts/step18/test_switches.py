"""Training-free routing unit test. Deliberately force a flag and candidate win."""
from dataclasses import replace
from run18 import HARCNN, CIFAR10CNN, AblationServer, policy, torch
from clusflot.core.server import Upload


def cycle(s,t):
    sent={i:s.dispatch(t,i) for i in s.clients}
    return s.finish_round(t,sent,{i:Upload(x.model,4) for i,x in sent.items()})


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    for d in ('har','cifar'):
        for arm in ('full','constant','none','mig','reset','no-sar','dense'):
            ref=HARCNN() if d=='har' else CIFAR10CNN(groupnorm=True)
            p=policy(d,arm)
            s=AblationServer(ref,{1:.75,2:.5,3:.25},{1:0,2:1,3:2},p)
            cycle(s,1)
            s.clients[1]=replace(s.clients[1],costs=(0.,)*5)
            s.affinity=lambda align,anchor,reference,origin: float(reference is s.models[1])
            r=cycle(s,2)['clients'][1]
            assert r['triggered'] and r['migrated']==p['migration']
            assert r['proxy_reset_queued']==p['reset']
            nxt=s.dispatch(3,1)
            assert nxt.alpha==(.9 if p['reset'] else p['alpha'])
            assert nxt.migration_age==(0 if p['gated'] else 3)
            assert not s.clients[1].costs
            assert not cycle(s,3)['clients'][1]['eligible']
    print('PASS: 14 routing and cooldown checks, no training or benchmark measurements.')


if __name__=='__main__':main()
