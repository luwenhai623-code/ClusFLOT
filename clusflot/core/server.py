"""Clustered federated rounds with server-side structural model dispatch."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite

import numpy as np
import torch
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
from torch import nn

from clusflot.core.ot_align import PlanCache, ot_align_upload, ot_prune_dispatch
from clusflot.models.prunable_models import build_submodel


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


def _cosine_clusters(vectors: list[torch.Tensor], count: int) -> list[int]:
    if count == 1:
        return [0] * len(vectors)
    features = torch.stack(vectors).detach().numpy().astype(np.float64)
    lengths = np.linalg.norm(features, axis=1, keepdims=True)
    directions = features / np.maximum(lengths, 1e-12)
    similarity = directions @ directions.T
    distance = np.clip(1.0 - (similarity + similarity.T) / 2.0, 0.0, 2.0)
    np.fill_diagonal(distance, 0.0)
    tree = linkage(squareform(distance), method="average")
    return cut_tree(tree, n_clusters=count).ravel().tolist()


def _match_cluster_labels(previous: list[int], labels: list[int], count: int) -> list[int]:
    overlap = np.zeros((count, count), dtype=np.int64)
    np.add.at(overlap, (previous, labels), 1)
    old_ids, new_ids = linear_sum_assignment(overlap, maximize=True)
    by_new_id = dict(zip(new_ids.tolist(), old_ids.tolist(), strict=True))
    return [by_new_id[label] for label in labels]


def _aligned_update(aligned: nn.Module, anchor: nn.Module) -> torch.Tensor:
    layers = [name for name, layer in aligned.named_modules()
              if isinstance(layer, (nn.Conv1d, nn.Conv2d, nn.Linear))]
    current, initial = aligned.state_dict(), anchor.state_dict()
    parts = []
    for name in layers[-2:]:
        for parameter in ("weight", "bias"):
            key = f"{name}.{parameter}"
            if key in current:
                parts.append((current[key] - initial[key]).flatten())
    return torch.cat(parts)


def _weighted_aggregate(reference: nn.Module, members: list[Upload]) -> nn.Module:
    model = deepcopy(reference)
    if not members:
        return model
    total = sum(update.samples for update in members)
    states = [(update.model.state_dict(), update.samples / total) for update in members]
    result = model.state_dict()
    for name, value in result.items():
        if value.is_floating_point():
            value.zero_()
            for state, fraction in states:
                value.add_(state[name], alpha=fraction)
    model.load_state_dict(result)
    return model


def _layer_norms(aligned: nn.Module, reference: nn.Module) -> dict[str, dict[str, float | list[int]]]:
    expected = dict(reference.named_parameters())
    result = {}
    for name, parameter in aligned.named_parameters():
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
        model, _, _ = ot_prune_dispatch(reference, state.proxy, rho, state.cache, alpha)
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

        def fresh_alignment(client_id: int, cluster: int | None):
            key = (client_id, cluster)
            if key not in fresh_alignments:
                reference = self._clustering_reference if cluster is None else self.models[cluster]
                fresh_alignments[key] = ot_align_upload(uploads[client_id].model, reference)
            return fresh_alignments[key]

        for client_id, state in self.clients.items():
            upload = uploads[client_id]
            reference = self.models[state.cluster]
            source = (fresh_alignment(client_id, state.cluster) if state.cache is None
                      else ot_align_upload(upload.model, reference, state.cache))
            source_alignments[client_id] = source
            score = source[2]
            threshold = None
            if len(state.costs) == self.window:
                mean = float(np.mean(state.costs))
                noise = max(float(np.std(state.costs)), 0.08 * mean, 1e-6)
                threshold = mean + self.kappa * noise
            dispatch = dispatches[client_id]
            triggered = dispatch.migration_age >= 3 and threshold is not None and score > threshold
            records[client_id] = {
                "source_cluster": state.cluster, "rho": dispatch.rho,
                "dispatch_alpha": dispatch.alpha, "migration_age": dispatch.migration_age,
                "cost": score, "threshold": threshold, "triggered": triggered,
                "candidate_costs": {},
            }

        flagged = [client_id for client_id, record in records.items() if record["triggered"]]
        reclustered = len(flagged) >= 2
        destinations = {client_id: state.cluster for client_id, state in self.clients.items()}
        if warmup or reclustered:
            embeddings = []
            for client_id in self.clients:
                dispatch = dispatches[client_id]
                if warmup:
                    if dispatch.warmup_anchor is None:
                        raise ValueError("Warm-up aggregation requires the initial dispatched anchors")
                    anchor = dispatch.warmup_anchor
                    reference = self.models[0]
                    aligned, cache, _ = source_alignments[client_id]
                    records[client_id]["norm_check"] = _layer_norms(aligned, reference)
                    initial, _, _ = ot_align_upload(anchor, reference, cache)
                else:
                    aligned, _, _ = fresh_alignment(client_id, None)
                    initial = self._clustering_reference
                embeddings.append(_aligned_update(aligned, initial))
            labels = _cosine_clusters(embeddings, self.cluster_count)
            if reclustered:
                prior_labels = [state.cluster for state in self.clients.values()]
                labels = _match_cluster_labels(prior_labels, labels, self.cluster_count)
            destinations.update(zip(self.clients, labels, strict=True))
        elif flagged:
            client_id = flagged[0]
            source_cluster = self.clients[client_id].cluster
            candidates = (source_cluster, *(label for label in self.models if label != source_cluster))
            costs = {label: fresh_alignment(client_id, label)[2] for label in candidates}
            records[client_id]["candidate_costs"] = costs
            destinations[client_id] = min(costs, key=costs.__getitem__)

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
            record.update(cluster=destination, migrated=moved, migration_reason=None)
            if moved:
                record["migration_reason"] = "global_recluster" if reclustered else "single_drift"

        models = {
            label: _weighted_aggregate(self.models[0] if warmup else self.models[label], members)
            for label, members in groups.items()
        }
        self.models = models
        self.clients = states
        self.completed_round = round_id
        solves = sum(len(cache.plans) for _, cache, _ in fresh_alignments.values())
        strategy = "drift_refresh" if solves else "cache_only"
        if scheduled and not reclustered:
            strategy = "full_refresh"
        return {
            "emd_solves": solves,
            "strategy": strategy,
            "reclustered": reclustered,
            "cluster_sizes": {label: len(group) for label, group in groups.items()},
            "clients": records,
        }
