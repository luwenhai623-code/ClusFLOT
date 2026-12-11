"""Clustered federated rounds with server-side structural model dispatch."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite

import numpy as np
import torch
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform
from torch import nn
from torch.nn.functional import cosine_similarity, normalize

from clusflot.core.ot_align import PlanCache, _project_model, _projected_uplink_delta, ot_align_upload
from clusflot.models.prunable_models import build_submodel, local_batchnorm_layers, shared_model_state


@dataclass(frozen=True)
class Dispatch:
    model: nn.Module
    cluster: int
    rho: float
    alpha: float
    migration_age: int
    warmup_anchor: nn.Module | None = None


@dataclass(frozen=True)
class Upload:
    model: nn.Module
    samples: int


@dataclass(frozen=True)
class ClientState:
    cluster: int = 0
    proxy: nn.Module | None = None
    cache: PlanCache | None = None
    costs: tuple[float, ...] = ()
    reset_round: int | None = None


def _cosine_clusters(vectors: list[torch.Tensor], count: int, *, ward: bool = False) -> list[int]:
    if count == 1:
        return [0] * len(vectors)
    features = torch.stack(vectors).detach().numpy().astype(np.float64)
    if ward:
        tree = linkage(features, method="ward")
    else:
        lengths = np.linalg.norm(features, axis=1, keepdims=True)
        directions = features / np.maximum(lengths, 1e-12)
        similarity = directions @ directions.T
        distance = np.clip(1.0 - (similarity + similarity.T) / 2.0, 0.0, 2.0)
        np.fill_diagonal(distance, 0.0)
        tree = linkage(squareform(distance), method="average")
    return cut_tree(tree, n_clusters=count).ravel().tolist()


def _aligned_update(aligned: nn.Module, anchor: nn.Module) -> tuple[torch.Tensor, ...]:
    layers = [name for name, layer in aligned.named_modules()
              if isinstance(layer, (nn.Conv1d, nn.Conv2d, nn.Linear))]
    current, initial = aligned.state_dict(), anchor.state_dict()
    return tuple(torch.cat([(current[key] - initial[key]).flatten()
                            for key in (f"{name}.weight", f"{name}.bias") if key in current])
                 for name in layers[-2:])


def _layer_cosine(update: tuple[torch.Tensor, ...], direction: tuple[torch.Tensor, ...]) -> float:
    scores = [cosine_similarity(delta, reference, dim=0, eps=1e-12)
              for delta, reference in zip(update, direction, strict=True)]
    return float(torch.stack(scores).mean().clamp(-1, 1))


def _weighted_aggregate(reference: nn.Module, members: list[Upload]) -> nn.Module:
    model = deepcopy(reference)
    if not members:
        return model
    total = sum(update.samples for update in members)
    states = [(shared_model_state(update.model), update.samples / total) for update in members]
    result = shared_model_state(model)
    for name, value in result.items():
        if value.is_floating_point():
            value.zero_()
            for state, fraction in states:
                value.add_(state[name], alpha=fraction)
    return model


def _layer_norms(aligned: nn.Module, reference: nn.Module) -> dict[str, dict[str, float | list[int]]]:
    expected = shared_model_state(reference)
    result = {}
    for name, parameter in shared_model_state(aligned).items():
        if not name.endswith(".weight"):
            continue
        baseline = expected[name].detach()
        if parameter.shape != baseline.shape:
            raise ValueError(f"Aligned shape mismatch for {name}")
        a = torch.linalg.vector_norm(parameter.detach()).item()
        b = torch.linalg.vector_norm(baseline).item()
        if not isfinite(a) or not isfinite(b):
            raise ValueError(f"Non-finite alignment norm for {name}")
        result[name] = {"shape": list(baseline.shape), "aligned_norm": a,
                        "reference_norm": b, "ratio": a / max(b, 1e-12)}
    return result


class ClusFLOTServer:
    """Hold full cluster models, client proxies, and reusable OT couplings on CPU."""

    def __init__(self, reference: nn.Module, pruning_rates: dict[int, float], *,
                 clusters: int = 3, cache_period: int = 5, window: int = 5,
                 kappa: float = 2.0) -> None:
        if not 1 <= clusters <= len(pruning_rates) or cache_period < 1 or window < 2:
            raise ValueError("Invalid cluster, cache period, or monitoring window configuration")
        self._clustering_reference = deepcopy(reference).cpu()
        self.models = {0: deepcopy(self._clustering_reference)}
        self.pruning_rates = dict(sorted(pruning_rates.items()))
        self.clients = {client_id: ClientState() for client_id in self.pruning_rates}
        self.cluster_count = clusters
        self.cache_period = cache_period
        self.window = window
        self.kappa = kappa
        self.completed_round = 0
        self._vision_routing = bool(local_batchnorm_layers(reference))
        self._vision_transport = any(isinstance(layer, nn.Conv2d) for layer in reference.modules())

    def _anchor_delta(self, aligned: nn.Module, download: nn.Module,
                      reference: nn.Module, cache: PlanCache) -> tuple[torch.Tensor, ...]:
        if self._vision_transport:
            return _projected_uplink_delta(aligned, download, cache)
        anchor = _project_model(reference, download, cache, downlink=False, alpha=1.0)
        return _aligned_update(aligned, anchor)

    @torch.no_grad()
    def dispatch(self, round_id: int, client_id: int) -> Dispatch:
        if round_id != self.completed_round + 1:
            raise ValueError("The server can only dispatch the next round")
        state = self.clients[client_id]
        reference = self.models[state.cluster]
        rho = self.pruning_rates[client_id]
        age = 3 if state.reset_round is None else round_id - state.reset_round
        alpha = 0.9 if age == 0 else 0.5
        if state.proxy is None:
            model = build_submodel(reference, rho)
            return Dispatch(model, state.cluster, rho, alpha, age, deepcopy(model))
        if state.cache is None:
            raise RuntimeError("A trained client proxy requires a transport cache")
        model = _project_model(reference, state.proxy, state.cache, downlink=True, alpha=alpha,
                               hard_downlink=self._vision_routing)
        return Dispatch(model, state.cluster, rho, alpha, age)

    @torch.no_grad()
    def finish_round(self, round_id: int, dispatches: dict[int, Dispatch],
                     uploads: dict[int, Upload]) -> dict:
        if round_id != self.completed_round + 1:
            raise ValueError("Round is out of order")
        if uploads.keys() != self.clients.keys() or dispatches.keys() != self.clients.keys():
            raise ValueError("This full-participation protocol requires an upload from each client")
        if any(upload.samples < 1 for upload in uploads.values()):
            raise ValueError("Every upload must contain at least one training example")

        warmup = round_id == 1
        scheduled = (round_id - 1) % self.cache_period == 0
        records = {}
        source_alignments = {}
        fresh_alignments = {}
        destinations = {client_id: state.cluster for client_id, state in self.clients.items()}
        directions = {label: _aligned_update(model, self._clustering_reference)
                      for label, model in self.models.items()}
        warmup_embeddings = []

        def fresh_alignment(client_id: int, cluster: int):
            key = (client_id, cluster)
            if key not in fresh_alignments:
                fresh_alignments[key] = ot_align_upload(uploads[client_id].model, self.models[cluster])
            return fresh_alignments[key]

        for client_id, state in self.clients.items():
            upload = uploads[client_id]
            reference = self.models[state.cluster]
            source = (fresh_alignment(client_id, state.cluster) if state.cache is None
                      else ot_align_upload(upload.model, reference, state.cache))
            source_alignments[client_id] = source
            aligned, cache, transport_cost = source
            dispatch = dispatches[client_id]
            download = dispatch.warmup_anchor if warmup else dispatch.model
            if download is None:
                raise ValueError("Warm-up aggregation requires the initial dispatched anchors")
            delta = self._anchor_delta(aligned, download, reference, cache)
            if warmup:
                layers = tuple(normalize(layer, dim=0) for layer in delta) if self._vision_routing else delta
                warmup_embeddings.append(torch.cat(layers))

            source_affinity = _layer_cosine(delta, directions[state.cluster])
            score = 0.5 * (transport_cost + 1.0 - source_affinity)
            threshold = None
            if len(state.costs) == self.window:
                mean = float(np.mean(state.costs))
                noise = max(float(np.std(state.costs)), 0.08 * mean, 1e-6)
                threshold = mean + self.kappa * noise
            triggered = dispatch.migration_age >= 3 and threshold is not None and score > threshold
            candidates = {}
            if triggered:
                # Put the source first so an affinity tie keeps the current assignment.
                labels = (state.cluster, *(label for label in directions if label != state.cluster))
                for label in labels:
                    aligned_k, cache_k, _ = fresh_alignment(client_id, label)
                    delta_k = self._anchor_delta(aligned_k, download, self.models[label], cache_k)
                    candidates[label] = _layer_cosine(delta_k, directions[label])
                destinations[client_id] = max(candidates, key=candidates.__getitem__)

            record = records[client_id] = {
                "source_cluster": state.cluster, "rho": dispatch.rho,
                "dispatch_alpha": dispatch.alpha, "migration_age": dispatch.migration_age,
                "cost": score, "threshold": threshold, "triggered": triggered,
                "transport_cost": transport_cost, "direction_cosine": source_affinity,
                "candidate_similarities": candidates,
            }
            if warmup:
                record["norm_check"] = _layer_norms(aligned, reference)

        if warmup:
            labels = _cosine_clusters(warmup_embeddings, self.cluster_count, ward=self._vision_routing)
            destinations.update(zip(self.clients, labels, strict=True))

        states = {}
        groups = {label: [] for label in range(self.cluster_count)}
        for client_id, state in self.clients.items():
            record = records[client_id]
            destination = destinations[client_id]
            moved = not warmup and destination != state.cluster
            reset = record["triggered"] or moved
            if not warmup and (scheduled or reset):
                aligned, cache, _ = fresh_alignment(client_id, destination)
            else:
                aligned, cache, _ = source_alignments[client_id]

            upload = uploads[client_id]
            groups[destination].append(Upload(aligned, upload.samples))
            # Collect the new epoch only after the reset. This upload was scored in the old regime.
            history = () if reset else (*state.costs, record["cost"])[-self.window:]
            states[client_id] = ClientState(
                destination, upload.model, cache, history, round_id + 1 if reset else state.reset_round
            )
            record.update(cluster=destination, migrated=moved,
                          migration_reason="directional_drift" if moved else None)

        models = {
            label: _weighted_aggregate(self.models[0] if warmup else self.models[label], members)
            for label, members in groups.items()
        }
        self.models = models
        self.clients = states
        self.completed_round = round_id
        solves = sum(len(cache.plans) for _, cache, _ in fresh_alignments.values())
        strategy = "drift_refresh" if solves else "cache_only"
        if scheduled:
            strategy = "full_refresh"
        return {
            "emd_solves": solves,
            "strategy": strategy,
            "reclustered": False,
            "cluster_sizes": {label: len(group) for label, group in groups.items()},
            "clients": records,
        }
