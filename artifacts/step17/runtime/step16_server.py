"""Matched HAR routing conditions. Reuse the frozen OT, embedding and aggregation kernels."""
from copy import deepcopy
from statistics import mean, pstdev
import torch
from clusflot.core.server import (
    ClusFLOTServer, ClientState, Dispatch, Upload, _aligned_update, _common_prefix_parts,
    _cosine_clusters, _equal_cluster_mean, _layer_cosine, _warmup_embedding_panel,
    _weighted_aggregate, _sparse_aggregate,
)
from clusflot.core.ot_align import ot_align_upload, _project_model, _projected_uplink_delta
from clusflot.models.prunable_models import build_submodel
import prefix

ARMS = {
    'ClusFLOT-Unified': ('injective', 'cluster_mean'),
    'ClusFLOT-DenseOT-ClusterMean': ('dense', 'cluster_mean'),
    'ClusFLOT-Legacy': ('dense', 'initial'),
    'Clustered-Prefix': ('prefix', 'cluster_mean'),
}


def common_partition(dispatches, uploads, rates, reference):
    # Freeze the representation BEFORE model-specific aggregation. The R1 head
    # coordinates are known from the common prefix. No OT solver is needed.
    first = min(u.model.features[0].out_channels for u in uploads.values())
    last = min(u.model.classifier.in_features for u in uploads.values())
    parts = []
    for i in rates:
        anchor = dispatches[i].warmup_anchor
        local = uploads[i].model
        conv, _ = _common_prefix_parts(local, anchor, first, last)
        weight = torch.zeros_like(reference.classifier.weight)
        weight[:, :local.classifier.in_features] = local.classifier.weight - anchor.classifier.weight
        bias = local.classifier.bias - anchor.classifier.bias
        parts.append((conv, torch.cat((weight.flatten(), bias))))
    vectors, stats = _warmup_embedding_panel(parts, list(rates.values()))
    labels = _cosine_clusters(vectors['C'], 3, ward=True)
    return dict(zip(rates,labels,strict=True)), dict(zip(rates,stats,strict=True))


class MatchedServer(ClusFLOTServer):
    def __init__(self, initial, rates, arm):
        super().__init__(initial,rates,clusters=3,cache_period=5,window=5,kappa=2.,alpha=.5)
        self.map_kind, self.origin = ARMS[arm]
        self.sparse = self.map_kind != 'dense'
        self.fixed = self.map_kind == 'prefix'

    @torch.no_grad()
    def dispatch(self, round_id, client_id):
        if round_id != self.completed_round+1:
            raise ValueError("Invalid dispatch round")
        state = self.clients[client_id]
        reference = self.models[state.cluster]
        rho = self.pruning_rates[client_id]
        age = 3 if state.reset_round is None else round_id-state.reset_round
        alpha = .9 if age==0 else self.alpha
        if round_id==1:
            model = build_submodel(reference,rho,channel_indices=prefix.indices(reference,rho))
            return Dispatch(model,0,rho,alpha,age,deepcopy(model))
        if self.fixed:
            model = prefix.project(reference,state.proxy,state.cache,downlink=True,alpha=alpha)
        else:
            model = _project_model(reference,state.proxy,state.cache,downlink=True,
                                   alpha=alpha,hard_downlink=self.sparse)
        return Dispatch(model,state.cluster,rho,alpha,age)

    def align(self, local, reference, cache=None):
        if self.fixed:
            return prefix.align(local,reference,cache)
        return ot_align_upload(local,reference,cache,sparse=self.sparse)

    def affinity(self, alignment, anchor, reference, origin):
        aligned,cache,_ = alignment
        selected = cache.selected if self.sparse else None
        indices = self._direction_indices
        direction = _aligned_update(reference,origin,layer_indices=indices,selected=selected)
        if self.fixed:
            delta = _aligned_update(aligned,prefix.project(reference,anchor,cache,downlink=False,alpha=1.),
                                    layer_indices=indices,selected=selected)
        elif self.sparse:
            delta = _projected_uplink_delta(aligned,anchor,cache,sparse=True,
                                            layer_indices=indices,compact=True)
        else:
            projected = _project_model(reference,anchor,cache,downlink=False,alpha=1.)
            delta = _aligned_update(aligned,projected,layer_indices=indices)
        return _layer_cosine(delta,direction)

    @torch.no_grad()
    def finish_round(self, round_id, dispatches, uploads):
        if round_id != self.completed_round+1 or not (uploads.keys()==dispatches.keys()==self.clients.keys()):
            raise ValueError("Incomplete/out-of-order round")
        warm = round_id==1
        scheduled = (round_id-1)%self.cache_period==0
        origin = (_equal_cluster_mean(self.models) if self.origin=='cluster_mean' and not warm
                  else self._clustering_reference)
        if warm:
            labels,statistics = common_partition(dispatches,uploads,self.pruning_rates,self.models[0])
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
            alignment=(solve(i,src) if warm else self.align(upload.model,self.models[src],state.cache))
            cosine=self.affinity(alignment,anchor,self.models[src],origin)
            cost=.5*(alignment[2]+1.-cosine)
            threshold=None
            if len(state.costs)==self.window:
                mu=mean(state.costs)
                threshold=mu+self.kappa*max(pstdev(state.costs),.08*mu,1e-6)
            eligible=threshold is not None and packet.migration_age>=3
            alarm=eligible and cost>threshold
            dst=labels[i] if warm else src
            choices={}
            if alarm:
                for k in (src,*(k for k in self.models if k!=src)):
                    choices[k]=self.affinity(solve(i,k),anchor,self.models[k],origin)
                dst=max(choices,key=choices.get)
            if not warm and not self.fixed and (scheduled or alarm):
                final=solve(i,dst)
            else:
                final=alignment
            groups[dst].append(upload if self.sparse else Upload(final[0],upload.samples))
            caches[dst].append(final[1])
            hist=() if alarm else (*state.costs,cost)[-self.window:]
            states[i]=ClientState(dst,upload.model,final[1],hist,round_id+1 if alarm else state.reset_round)
            rec=records[i]=dict(source_cluster=src,cluster=dst,triggered=alarm,eligible=eligible,
                                migrated=not warm and src!=dst,dispatch_alpha=packet.alpha,
                                migration_age=packet.migration_age,transport_cost=alignment[2],
                                direction_cosine=cosine,cost=cost,threshold=threshold,candidate_similarities=choices)
            if warm:
                rec['embedding_sha256']=statistics[i]['input_sha256']
        models={}
        for k,members in groups.items():
            reference=self.models[0 if warm else k]
            models[k]=(_sparse_aggregate(reference,members,caches[k]) if self.sparse
                       else _weighted_aggregate(reference,members))
        self.models,self.clients,self.completed_round=models,states,round_id
        count=sum(len(cache.plans) for _,cache,_ in fresh.values())
        return dict(emd_solves=count,clients=records,cluster_sizes={k:len(v) for k,v in groups.items()},
                    strategy='fixed_prefix' if self.fixed else 'scheduled' if scheduled else
                    'alarm_refresh' if count else 'cache_only')
