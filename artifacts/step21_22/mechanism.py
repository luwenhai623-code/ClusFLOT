"""Auditable Step 21/22 interventions using the frozen Step 19 kernels.

No dataset object, domain ID or shift label is passed to this server. The first
participant cohort defines three Ward clusters. Later arrivals use that cohort's
frozen centers and a prefix update on the mean of the current cluster models.
"""
from copy import deepcopy
from statistics import mean, pstdev
from math import isfinite

import numpy as np
import torch
from torch.nn.functional import normalize

from clusflot.core import prefix
from clusflot.core.ot_align import _project_model, _projected_uplink_delta, ot_align_upload
from clusflot.core.server import (
    ClientState, ClusFLOTServer, Dispatch, _aligned_update, _common_prefix_parts,
    _cosine_clusters, _direction_diagnostic, _equal_cluster_mean, _layer_cosine,
    _layer_norms, _sparse_aggregate, _warmup_embedding_panel,
)
from clusflot.models.prunable_models import build_submodel, retained_channel_widths


def _score(kind, residual, cosine):
    if kind == 'composite':
        # Keep the order of operations in the frozen classifier.
        return .5 * (residual + 1. - cosine)
    if kind == 'direction':
        return 1. - cosine
    if kind == 'residual':
        return residual
    raise ValueError('Unsupported detector score')


def _choose(rule, source, similarities, residuals):
    # Insertion order puts the current cluster first on a tie.
    if rule == 'stay':
        return source
    if rule == 'direction':
        return max(similarities, key=similarities.__getitem__)
    if rule == 'min':
        return min(residuals, key=residuals.__getitem__)
    raise ValueError('Unsupported routing rule')


class Mechanism(ClusFLOTServer):
    """The clock controls refresh and SAR age. Proxy resets are delivery events."""

    def __init__(self, initial, rates, method, *, rule='direction', score='composite',
                 center=True, kappa=2., partial=False, clock='participation'):
        if method not in ('clusflot', 'prefix', 'hybrid'):
            raise ValueError('Unknown mapping')
        if rule not in ('direction', 'min', 'stay') or score not in ('composite', 'direction', 'residual'):
            raise ValueError('Invalid mechanism')
        if clock not in ('participation', 'round') or not isfinite(kappa) or kappa < 0:
            raise ValueError('Invalid clock or threshold')
        super().__init__(initial, rates, kappa=kappa)
        self.method, self.rule, self.score = method, rule, score
        self.center, self.partial, self.clock = center, partial, clock
        self.alpha = .7 if self._vision else .5
        self.prefix_alignment = method == 'prefix'
        self.participation = dict.fromkeys(self.clients, 0)
        self._pending = set()
        # Use only the public width budgets. This still fits a later first
        # arrival when the narrowest tier was absent from the R1 sample.
        widths = retained_channel_widths(initial, max(self.pruning_rates.values()))
        self._first_width, self._last_width = widths[0], widths[-1]

    def _uses_ot(self, i):
        return self.method == 'clusflot' or (self.method == 'hybrid' and self.pruning_rates[i] == .75)

    def _tick(self, t, i):
        return self.participation[i] + 1 if self.clock == 'participation' else t

    @torch.no_grad()
    def dispatch(self, round_id, client_id):
        if round_id != self.completed_round + 1:
            raise ValueError('Invalid dispatch round')
        state = self.clients[client_id]
        rho = self.pruning_rates[client_id]
        age = 3 if state.reset_round is None else self._tick(round_id, client_id) - state.reset_round
        alpha = .9 if client_id in self._pending else self.alpha
        if state.proxy is None:
            ref = self.models[0] if round_id == 1 else _equal_cluster_mean(self.models)
            local = build_submodel(ref, rho, channel_indices=prefix.indices(ref, rho))
            return Dispatch(local, 0 if round_id == 1 else -1, rho, alpha, age, deepcopy(local))
        if state.cache is None:
            raise ValueError('Missing client cache')
        project = _project_model if self._uses_ot(client_id) else prefix.project
        local = project(self.models[state.cluster], state.proxy, state.cache,
                        downlink=True, alpha=alpha, hard_downlink=True)
        return Dispatch(local, state.cluster, rho, alpha, age)

    def _parts(self, model, anchor, alignment=None):
        conv, _ = _common_prefix_parts(model, anchor, self._first_width, self._last_width)
        if self._vision and alignment is not None:
            # Step 19: full-shaped classifier updates on matched coordinates.
            head = _projected_uplink_delta(alignment[0], anchor, alignment[1], sparse=True)[-1]
        else:
            # Step 16 HAR and delayed first contacts: the actual download
            # coordinates are known without any model-matching operation.
            head = torch.zeros_like(self._clustering_reference.classifier.weight)
            head[:, :model.classifier.in_features] = model.classifier.weight - anchor.classifier.weight
            head = torch.cat((head.flatten(), model.classifier.bias - anchor.classifier.bias))
        return conv, head

    def _partition(self, parts):
        ids = list(parts)
        rhos = [self.pruning_rates[i] for i in ids]
        panel, info = _warmup_embedding_panel(list(parts.values()), rhos if self.center else [0.] * len(ids))
        vectors = torch.stack(panel['C'])
        labels = _cosine_clusters(panel['C'], self.cluster_count, ward=True)
        conv, head = [torch.stack(x).double() for x in zip(*parts.values(), strict=True)]
        self._head_mean = head.mean(0)
        self._conv_mean = conv.mean(0)
        self._width_means = {
            rho: conv[[j for j, r in enumerate(rhos) if r == rho]].mean(0)
            for rho in sorted(set(rhos))
        }
        self._centroids = {
            k: vectors[[j for j, label in enumerate(labels) if label == k]].mean(0)
            for k in range(self.cluster_count)
        }
        diagnostics = {}
        for i, label, stats in zip(ids, labels, info, strict=True):
            diagnostics[i] = dict(
                stats, cluster=label, applied=True, embedding='C',
                conv_prefix_width=self._first_width,
                head_reference_width=self._clustering_reference.classifier.in_features,
                conv_center='width' if self.center else 'global',
                width_group_size=rhos.count(self.pruning_rates[i]),
            )
        return dict(zip(ids, labels, strict=True)), diagnostics

    def _assign_late(self, i, model, anchor):
        conv, head = self._parts(model, anchor)
        rho = self.pruning_rates[i]
        by_width = self.center and rho in self._width_means
        origin = self._width_means[rho] if by_width else self._conv_mean
        vector = torch.cat((normalize(conv.double() - origin, dim=0),
                            normalize(head.double() - self._head_mean, dim=0)))
        distances = {k: float((vector - v).square().sum()) for k, v in self._centroids.items()}
        return min(distances, key=distances.__getitem__), distances, by_width

    def _affinity(self, alignment, anchor, reference, origin):
        aligned, cache, _ = alignment
        update = _projected_uplink_delta(aligned, anchor, cache, sparse=True,
                                         layer_indices=self._direction_indices, compact=True)
        direction = _aligned_update(reference, origin, layer_indices=self._direction_indices,
                                    selected=cache.selected)
        return (_layer_cosine(update, direction),
                _direction_diagnostic(update, direction, reference, cache, self._direction_indices))

    def _threshold(self, costs):
        if len(costs) < self.window:
            return None
        if self._vision:
            mu, sigma = float(np.mean(costs)), float(np.std(costs))
        else:
            mu, sigma = mean(costs), pstdev(costs)
        return mu + self.kappa * max(sigma, .08 * mu, 1.e-6)

    @torch.no_grad()
    def finish_round(self, round_id, dispatches, uploads):
        if round_id != self.completed_round + 1:
            raise ValueError('Invalid receive round')
        active = sorted(uploads)
        warm = round_id == 1
        if (not active or uploads.keys() != dispatches.keys() or
                not uploads.keys() <= self.clients.keys() or
                (not self.partial and uploads.keys() != self.clients.keys()) or
                (warm and len(active) < self.cluster_count) or
                any(u.samples < 1 for u in uploads.values())):
            raise ValueError('Invalid participation or upload')
        origin = self._clustering_reference if warm else _equal_cluster_mean(self.models)
        records, parts, destinations, final = {}, {}, {}, {}
        fresh = {}

        def solve(i, k):
            if (i, k) not in fresh:
                align = ot_align_upload if self._uses_ot(i) else prefix.align
                fresh[i, k] = align(uploads[i].model, self.models[k], sparse=True)
            return fresh[i, k]

        for i in active:
            packet, upload, state = dispatches[i], uploads[i], self.clients[i]
            count, tick = self.participation[i] + 1, self._tick(round_id, i)
            first = count == 1
            late = first and not warm
            scheduled = (tick - 1) % self.cache_period == 0
            anchor = packet.warmup_anchor if first else packet.model
            src = -1 if late else state.cluster
            if anchor is None or packet.cluster != src or packet.rho != self.pruning_rates[i]:
                raise ValueError('Dispatch mismatch')
            source = src
            late_distances, late_width_centering = {}, None
            if late:
                source, late_distances, late_width_centering = self._assign_late(i, upload.model, anchor)
            align = ot_align_upload if self._uses_ot(i) else prefix.align
            current = (solve(i, source) if first else
                       align(upload.model, self.models[source], state.cache, sparse=True))
            if warm:
                parts[i] = self._parts(upload.model, anchor, current)
            cosine, diag = self._affinity(current, anchor, self.models[source], origin)
            cost = _score(self.score, current[2], cosine)
            threshold = self._threshold(state.costs)
            eligible = threshold is not None and packet.migration_age >= 3
            alarm = eligible and cost > threshold
            sims, residuals, candidate_diag = {}, {}, {}
            dst = source
            if alarm:
                # Always measure every fresh candidate, including the source.
                # The monitored residual on its cached plan remains distinct.
                for k in (source, *(k for k in self.models if k != source)):
                    candidate = solve(i, k)
                    residuals[k] = candidate[2]
                    sims[k], candidate_diag[k] = self._affinity(candidate, anchor, self.models[k], origin)
                dst = _choose(self.rule, source, sims, residuals)
            destinations[i] = dst
            final[i] = (solve(i, dst) if scheduled or alarm else current)[1]
            record = records[i] = dict(
                source_cluster=src, score_cluster=source, rho=packet.rho, participation=count,
                first_seen=first, late_join=late, late_distances=late_distances,
                late_width_centering=late_width_centering, clock=self.clock, clock_value=tick,
                scheduled=scheduled, eligible=eligible, triggered=alarm, cost=cost,
                threshold=threshold, transport_cost=current[2], direction_cosine=cosine,
                candidate_similarities=sims, candidate_residuals=residuals,
                migration_age=packet.migration_age, dispatch_alpha=packet.alpha,
                reset_applied=i in self._pending, proxy_reset_queued=alarm,
                ot_active=self._uses_ot(i), score_kind=self.score, rule=self.rule,
                direction_diagnostic=diag, candidate_direction_diagnostics=candidate_diag,
                direction_reference_diagnostic=dict(
                    type='initial_model_fallback' if warm else 'cluster_mean',
                    cluster_count=len(self.models), frozen_before_aggregation=True),
            )
            if warm:
                record['norm_check'] = _layer_norms(current[0], self.models[0])

        if warm:
            destinations, diagnostics = self._partition(parts)
            for i in active:
                records[i]['embedding_diagnostic'] = diagnostics[i]

        groups = {k: [] for k in range(self.cluster_count)}
        caches = {k: [] for k in groups}
        solves = dict.fromkeys(active, 0)
        for (i, _), (_, cache, _) in fresh.items():
            solves[i] += len(cache.plans)
        states, pending = self.clients.copy(), self._pending.difference(active)
        for i in active:
            k, rec, state = destinations[i], records[i], self.clients[i]
            moved = not rec['first_seen'] and k != state.cluster
            rec.update(cluster=k, migrated=moved, emd_solves=solves[i],
                       migration_reason=('directional_drift' if self.rule == 'direction'
                                         else 'minimum_residual') if moved else None)
            history = () if rec['triggered'] else (*state.costs, rec['cost'])[-self.window:]
            reset_at = state.reset_round
            if rec['triggered']:
                pending.add(i)
                reset_at = rec['clock_value'] + 1
            states[i] = ClientState(k, uploads[i].model, final[i], history, reset_at)
            groups[k].append(uploads[i])
            caches[k].append(final[i])

        models = {}
        for k, members in groups.items():
            reference = self.models[0 if warm else k]
            models[k] = _sparse_aggregate(reference, members, caches[k]) if members else reference
        self.models, self.clients, self._pending = models, states, pending
        self.completed_round = round_id
        for i in active:
            self.participation[i] += 1
        strategy = 'drift_refresh' if sum(solves.values()) else 'cache_only'
        if all(rec['scheduled'] for rec in records.values()):
            strategy = 'full_refresh'
        elif any(rec['scheduled'] or rec['first_seen'] for rec in records.values()):
            strategy = 'partial_refresh'
        return dict(emd_solves=sum(solves.values()), strategy=strategy, reclustered=False,
                    cluster_sizes={k: len(v) for k, v in groups.items()}, clients=records)
