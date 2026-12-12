"""Partial participation for the locked Step 19 HeteroFL and MSCFL baselines.

The caller selects the active set. Only that set dispatches, trains or contributes
weights. A previously unseen MSCFL participant receives the current full model
of cluster 0 (the common model in R1). Its first mask enters HC but cannot
trigger an alarm or count as a move. Distances use successive observations of
that client, including across absences. A first sighting after R1 and/or any
alarm schedules one HC pass over the latest masks of all seen clients. Persistent
cluster IDs maximize overlap among previously assigned clients only. Inactive
reassignments affect the next dispatch and have their own event log.

Only active client records are returned to the benchmark. The additional
'partial' feedback is also available as server.last_events after _round().
"""
from copy import copy, deepcopy

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from clusflot.baselines.mscfl import MSCFLServer, _channel_mask, _cluster_masks, _masked_average
from clusflot.baselines.slicing import SlicingServer
from clusflot.models.prunable_models import local_batchnorm_layers


def _active(server, t, dispatches, uploads):
    if t != server.completed_round + 1:
        raise ValueError("Round is out of order")
    if not uploads or dispatches.keys() != uploads.keys() or not uploads.keys() <= server.pruning_rates.keys():
        raise ValueError("Require one dispatch and upload per selected client")
    ids = sorted(uploads)
    for i in ids:
        if uploads[i].samples < 1 or dispatches[i].rho != server.pruning_rates[i]:
            raise ValueError(f"Invalid upload size or pruning rate for client {i}")
    return ids


class PartialHeteroFL(SlicingServer):
    def __init__(self, initial, rates):
        super().__init__(initial, rates, rolling=False)
        self._seen = set()
        self.last_events = {}

    @torch.no_grad()
    def finish_round(self, round_id, dispatches, uploads):
        ids = _active(self, round_id, dispatches, uploads)
        # A shallow copy shares the model. The original averaging code updates
        # observed coordinates in place and leaves uncovered positions intact.
        view = copy(self)
        view.pruning_rates = {i: self.pruning_rates[i] for i in ids}
        feedback = SlicingServer.finish_round(view, round_id, dispatches, uploads)
        self._client_norms.update(view._client_norms)
        self.completed_round = view.completed_round
        first = [i for i in ids if i not in self._seen]
        for i in ids:
            feedback["clients"][i].update(first_seen=i not in self._seen, eligible=False)
        self._seen.update(ids)
        self.last_events = dict(first_seen=first, inactive_moves=0, inactive_changes=[],
                                cold_recluster=False, alarm_recluster=False,
                                seen_assignments=dict.fromkeys(sorted(self._seen), 0))
        feedback["partial"] = self.last_events
        return feedback


def _partition(masks, old, k):
    """Apply the original mask HC and align IDs on old clients only."""
    if len(masks) < k:
        raise ValueError("First round must have at least as many participants as clusters")
    ids = sorted(masks)
    labels = _cluster_masks([masks[i] for i in ids], k, None)
    if old:
        overlap = np.zeros((k, k), dtype=np.int64)
        for i, raw in zip(ids, labels, strict=True):
            if i in old:
                overlap[old[i], raw] += 1
        prior, raw = linear_sum_assignment(overlap, maximize=True)
        remap = dict(zip(raw.tolist(), prior.tolist(), strict=True))
        labels = [remap[label] for label in labels]
    return dict(zip(ids, labels, strict=True))


class PartialMSCFL(MSCFLServer):
    def __init__(self, initial, rates):
        super().__init__(initial, rates, clusters=3, hamming_threshold=1.1)
        # The inherited dispatch reads cluster 0 for unseen clients. Only
        # clients with masks have a persistent assignment.
        self._last_round = {}
        self.last_events = {}

    @torch.no_grad()
    def finish_round(self, round_id, dispatches, uploads):
        ids = _active(self, round_id, dispatches, uploads)
        first = [i for i in ids if i not in self._masks]
        old = {i: self._assignments[i] for i in self._masks}
        masks, hamming, norms = dict(self._masks), dict(self._hamming), dict(self._client_norms)
        has_bn = bool(local_batchnorm_layers(self.models[0]))
        records = {}
        for i in ids:
            packet, update = dispatches[i], uploads[i]
            if packet.cluster != self._assignments[i]:
                raise ValueError("Stale dispatch")
            if has_bn:
                if update.full_local_norms is None:
                    raise ValueError("Missing private normalization state")
                norms[i] = deepcopy(update.full_local_norms)
            mask = _channel_mask(update.channel_indices, self._channel_widths)
            masks[i] = mask
            distance = int((mask != self._masks[i]).sum()) if i in old else None
            previous = self._hamming.get(i)
            threshold = None if previous is None else self.hamming_threshold * previous
            eligible = distance is not None and threshold is not None
            if distance is not None:
                hamming[i] = distance
            records[i] = dict(
                source_cluster=packet.cluster, rho=packet.rho, dispatch_alpha=packet.alpha,
                migration_age=packet.migration_age, first_seen=i not in old,
                previous_active_round=self._last_round.get(i), eligible=eligible,
                cost=0 if distance is None else distance, hamming_distance=distance,
                threshold=threshold, triggered=eligible and distance > threshold,
                mask_bits=mask.numel(), upload_mask_bytes=(mask.numel() + 7) // 8,
            )
        initial = round_id == 1
        cold = not initial and bool(first)
        alarm = any(r["triggered"] for r in records.values())
        reclustered = cold or alarm
        assignments = _partition(masks, old, self.cluster_count) if initial or reclustered else old
        inactive = [dict(client=i, source_cluster=old[i], cluster=assignments[i])
                    for i in sorted(old.keys() - uploads.keys()) if assignments[i] != old[i]]
        groups = {k: [] for k in range(self.cluster_count)}
        for i in ids:
            k = assignments[i]
            groups[k].append(uploads[i])
            moved = i in old and k != old[i]
            reason = "hamming_recluster" if alarm else "cold_recluster"
            records[i].update(cluster=k, migrated=moved, migration_reason=reason if moved else None)
        # Never aggregate cached uploads. An empty active group keeps its model.
        self.models = {k: _masked_average(self.models[0 if initial else k], group)
                       for k, group in groups.items()}
        self._assignments.update(assignments)
        self._masks, self._hamming, self._client_norms = masks, hamming, norms
        self._last_round.update(dict.fromkeys(ids, round_id))
        self.completed_round = round_id
        self.last_events = dict(first_seen=first, inactive_moves=len(inactive), inactive_changes=inactive,
                                cold_recluster=cold, alarm_recluster=alarm, seen_assignments=assignments)
        return dict(emd_solves=0, strategy="mask_hc" if initial or reclustered else "mask_reuse",
                    reclustered=reclustered, cluster_sizes={k: len(g) for k, g in groups.items()},
                    clients=records, partial=self.last_events)


def build(method, initial, rates):
    """Use the caller's complete, frozen client-to-width assignment."""
    if method == "mscfl":
        return PartialMSCFL(initial, rates)
    if method == "heterofl":
        return PartialHeteroFL(initial, rates)
    raise ValueError(f"Unknown partial baseline {method}")
