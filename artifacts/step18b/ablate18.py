"""Step 18. Detector age, proxy resets, routing and SAR are independent switches."""
from copy import deepcopy
from statistics import mean,pstdev
import numpy as np
import torch
from step16_server import MatchedServer
from clusflot.core.server import ClientState, Dispatch, Upload, _equal_cluster_mean, _sparse_aggregate, _weighted_aggregate
from clusflot.core.ot_align import _project_model
from clusflot.models.prunable_models import build_submodel
import prefix


class AblationServer(MatchedServer):
    def __init__(self,initial,rates,labels,policy):
        base={'dense':'ClusFLOT-DenseOT-ClusterMean','injective':'ClusFLOT-Unified',
              'prefix':'Clustered-Prefix'}[policy['mapping']]
        super().__init__(initial,rates,base)
        self.policy=policy
        self.alpha=policy['alpha']
        self.frozen={int(i):k for i,k in labels.items()}
        if self.frozen.keys()!=self.clients.keys() or set(self.frozen.values())!={0,1,2}:
            raise ValueError('R1 partition')

    @staticmethod
    def age(t,state):
        # reset_round in the historical ClientState denotes the post-alarm clock.
        return 3 if state.reset_round is None else t-state.reset_round

    @torch.no_grad()
    def dispatch(self,t,i):
        if t!=self.completed_round+1:raise ValueError('round order')
        state=self.clients[i]
        model=self.models[state.cluster]
        rho=self.pruning_rates[i]
        age=self.age(t,state)
        alpha=.9 if self.policy['reset'] and age==0 else self.alpha
        trainer_age=age if self.policy['gated'] else 3
        if t==1:
            local=build_submodel(model,rho,channel_indices=prefix.indices(model,rho))
            return Dispatch(local,0,rho,alpha,trainer_age,deepcopy(local))
        project=prefix.project if self.fixed else _project_model
        local=project(model,state.proxy,state.cache,downlink=True,alpha=alpha,hard_downlink=self.sparse)
        return Dispatch(local,state.cluster,rho,alpha,trainer_age)

    @torch.no_grad()
    def finish_round(self,t,dispatches,uploads):
        if t!=self.completed_round+1 or not (uploads.keys()==dispatches.keys()==self.clients.keys()):
            raise ValueError('incomplete round')
        warm=t==1
        scheduled=(t-1)%self.cache_period==0
        origin=self._clustering_reference if warm else _equal_cluster_mean(self.models)
        fresh,states,records={},{},{}
        groups={k:[] for k in range(3)}
        caches={k:[] for k in groups}

        def solve(i,k):
            if (i,k) not in fresh:
                fresh[i,k]=self.align(uploads[i].model,self.models[k])
            return fresh[i,k]

        for i,state in self.clients.items():
            src=state.cluster
            packet,upload=dispatches[i],uploads[i]
            anchor=packet.warmup_anchor if warm else packet.model
            current=solve(i,src) if warm else self.align(upload.model,self.models[src],state.cache)
            cosine=self.affinity(current,anchor,self.models[src],origin)
            score=.5*(current[2]+1.-cosine)
            threshold=None
            if len(state.costs)==self.window:
                if self._vision:
                    mu,sigma=float(np.mean(state.costs)),float(np.std(state.costs))
                else:
                    mu,sigma=mean(state.costs),pstdev(state.costs)
                threshold=mu+self.kappa*max(sigma,.08*mu,1e-6)
            age=self.age(t,state)
            eligible=threshold is not None and age>=3
            flag=eligible and score>threshold
            dst=self.frozen[i] if warm else src
            choices={}
            if flag and self.policy['migration']:
                for k in (src,*(k for k in self.models if k!=src)):
                    choices[k]=self.affinity(solve(i,k),anchor,self.models[k],origin)
                dst=max(choices,key=choices.get)
            # Always refresh the active alignment on alarm. Skip unused candidates
            # when changing clusters is disabled. No reset of alpha is implied.
            final=solve(i,dst) if not warm and not self.fixed and (scheduled or flag) else current
            groups[dst].append(upload if self.sparse else Upload(final[0],upload.samples))
            caches[dst].append(final[1])
            history=() if flag else (*state.costs,score)[-self.window:]
            states[i]=ClientState(dst,upload.model,final[1],history,t+1 if flag else state.reset_round)
            records[i]=dict(source_cluster=src,cluster=dst,triggered=flag,eligible=eligible,
                            migrated=not warm and src!=dst,dispatch_alpha=packet.alpha,
                            migration_age=age,trainer_age=packet.migration_age,
                            proxy_reset_queued=flag and self.policy['reset'],
                            transport_cost=current[2],direction_cosine=cosine,cost=score,
                            threshold=threshold,candidate_similarities=choices)
        models={}
        for k,members in groups.items():
            reference=self.models[0 if warm else k]
            models[k]=(_sparse_aggregate(reference,members,caches[k]) if self.sparse
                       else _weighted_aggregate(reference,members))
        self.models,self.clients,self.completed_round=models,states,t
        count=sum(len(cache.plans) for _,cache,_ in fresh.values())
        return dict(emd_solves=count,clients=records,cluster_sizes={k:len(v) for k,v in groups.items()},
                    strategy='scheduled' if scheduled else 'alarm_refresh' if count else 'cache_only')
