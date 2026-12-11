"""MSCFL adapted to the common CNN architecture and per-client width budgets.

The control loop follows MSCFL Algorithms 1–2. The released CNN code uses
L1 filter pruning, complete-linkage HC, and coordinate-wise Sub-FedAvg.
The common CNN uses structured channel masks for both clustering and drift detection
in place of the separate channel and unstructured FC masks in the release.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
import torch

from clusflot.core.client import train_client
from clusflot.core.server import Dispatch, Upload
from clusflot.har_split import Arrays
from clusflot.models.prunable_models import (
    ChannelIndices, PrunableCNN, build_submodel, channel_widths, convolution_layers,
    copy_local_batchnorm, local_batchnorm_layers, parameter_slices, retained_channel_widths,
    shared_model_state,
)


def _top_l1_filters(weight: torch.Tensor, count: int) -> torch.Tensor:
    # Sort the selected indices into source order for positional aggregation.
    scores = weight.detach().cpu().abs().flatten(1).sum(1)
    return scores.argsort(descending=True, stable=True)[:count].sort().values


def _prune_trained_model(model: PrunableCNN, rho: float) -> tuple[PrunableCNN, ChannelIndices]:
    indices = tuple(
        _top_l1_filters(layer.weight, count)
        for (_, layer), count in zip(convolution_layers(model), retained_channel_widths(model, rho), strict=True)
    )
    return build_submodel(model, rho, channel_indices=indices), indices


def _channel_mask(indices: ChannelIndices, widths: tuple[int, ...]) -> torch.Tensor:
    masks = []
    for selected, width in zip(indices, widths, strict=True):
        mask = torch.zeros(width, dtype=torch.bool)
        mask[selected.cpu()] = True
        masks.append(mask)
    return torch.cat(masks)


def _count_target_similarity(first: torch.Tensor, second: torch.Tensor) -> float:
    first_retained, second_retained = int(first.sum()), int(second.sum())
    retained_count = min(first_retained, second_retained)
    pruned_count = first.numel() - max(first_retained, second_retained)
    # MSCFL chooses the smaller tail. The unpruned budget needs the nonempty tail.
    if 0 < pruned_count <= retained_count:
        return float((~first & ~second).sum()) / pruned_count
    return float((first & second).sum()) / retained_count


def _cluster_masks(
    masks: list[torch.Tensor], cluster_count: int, previous: list[int] | None
) -> list[int]:
    if cluster_count == 1:
        return [0] * len(masks)
    distances = np.zeros((len(masks), len(masks)), dtype=np.float64)
    for i, first in enumerate(masks):
        for j in range(i):
            distances[i, j] = distances[j, i] = 1.0 - _count_target_similarity(first, masks[j])
    tree = linkage(squareform(distances), method="complete")
    labels = cut_tree(tree, n_clusters=cluster_count).ravel().tolist()
    if previous is None:
        return labels

    # Keep persistent IDs under a raw HC label permutation.
    overlap = np.zeros((cluster_count, cluster_count), dtype=np.int64)
    np.add.at(overlap, (previous, labels), 1)
    old, new = linear_sum_assignment(overlap, maximize=True)
    old_by_new = dict(zip(new.tolist(), old.tolist(), strict=True))
    return [old_by_new[label] for label in labels]


@dataclass(frozen=True)
class MSCFLUpload(Upload):
    """Compact update, retained channel indices, and simulator-only private BN state."""

    model: PrunableCNN
    channel_indices: ChannelIndices
    full_local_norms: torch.nn.ModuleList | None = None


def _masked_average(reference: PrunableCNN, uploads: list[MSCFLUpload]) -> PrunableCNN:
    new_model = deepcopy(reference)
    if not uploads:
        return new_model

    output = shared_model_state(new_model)
    sums = {name: torch.zeros_like(value, dtype=torch.float64) for name, value in output.items()}
    counts = {name: torch.zeros_like(value, dtype=torch.int64) for name, value in output.items()}
    for upload in uploads:
        selections = parameter_slices(reference, upload.channel_indices)
        for name, value in shared_model_state(upload.model).items():
            selection = selections[name]
            value = value.to(sums[name])
            finite = torch.isfinite(value)
            sums[name][selection] += torch.where(finite, value, 0.0)
            counts[name][selection] += finite

    for name, old in output.items():
        average = (sums[name] / counts[name].clamp_min(1)).to(old)
        available = (counts[name] > 0) & torch.isfinite(average)
        old.copy_(torch.where(available, average, old))
    return new_model


def train_mscfl_client(
    model: PrunableCNN,
    train_arrays: Arrays,
    device: str | torch.device,
    rho: float,
    *,
    pre_epochs: int,
    local_epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    optimizer: str = "adam",
    vision_fast_path: bool = False,
) -> tuple[MSCFLUpload, dict]:
    """Pretrain the downloaded full model, prune it locally, then train the submodel.

    The shared optimizer configuration and dataset passes match the other baselines.
    Restart the optimizer on the physically narrower parameters after pruning.
    """
    if not 1 <= pre_epochs < local_epochs:
        raise ValueError("MSCFL needs at least one full-model and one pruned-model epoch")
    generator = torch.Generator().manual_seed(seed)
    full_model, full_training = train_client(
        model, train_arrays, device, rho, migration_age=3, local_epochs=pre_epochs,
        batch_size=batch_size, lr=lr, seed=seed, sar_lambda=0.0, optimizer=optimizer,
        shuffle_generator=generator, vision_fast_path=vision_fast_path,
    )
    pruned_model, channel_indices = _prune_trained_model(full_model, rho)
    trained, pruned_training = train_client(
        pruned_model, train_arrays, device, rho, migration_age=3,
        local_epochs=local_epochs - pre_epochs, batch_size=batch_size, lr=lr,
        seed=seed, sar_lambda=0.0, optimizer=optimizer, shuffle_generator=generator,
        vision_fast_path=vision_fast_path,
    )
    full_norms = local_batchnorm_layers(full_model)
    if full_norms:
        # Carry compact training into the private bank while keeping the full pretrain state
        # for the channels absent from the compact model.
        copy_local_batchnorm(
            local_batchnorm_layers(trained), full_norms, channel_indices, scatter=True
        )
    full_examples = full_training["examples_seen"]
    pruned_examples = pruned_training["examples_seen"]
    examples = full_examples + pruned_examples
    ce = (full_examples * full_training["ce_loss"] + pruned_examples * pruned_training["ce_loss"]) / examples
    metrics = {
        **pruned_training, "loss": ce, "ce_loss": ce,
        "examples_seen": examples, "steps": full_training["steps"] + pruned_training["steps"],
        "phase_examples": {"full": full_examples, "pruned": pruned_examples},
        "full_pretrain_epochs": pre_epochs, "pruned_train_epochs": local_epochs - pre_epochs,
    }
    return MSCFLUpload(trained, len(train_arrays[1]), channel_indices, full_norms or None), metrics


class MSCFLServer:
    """Dispatch full cluster models and aggregate positionally masked uploads."""

    def __init__(
        self,
        reference: PrunableCNN,
        pruning_rates: dict[int, float],
        *,
        clusters: int = 3,
        hamming_threshold: float = 1.1,
    ) -> None:
        if not 1 <= clusters <= len(pruning_rates):
            raise ValueError("Invalid MSCFL cluster count")
        if not isfinite(hamming_threshold) or hamming_threshold <= 0.0:
            raise ValueError("Expected a finite positive MSCFL Hamming threshold multiplier")
        self.pruning_rates = dict(sorted(pruning_rates.items()))
        self.cluster_count = clusters
        self.hamming_threshold = hamming_threshold
        self.models = {0: deepcopy(reference).cpu()}
        self._channel_widths = channel_widths(reference)
        self._assignments = dict.fromkeys(self.pruning_rates, 0)
        self._masks: dict[int, torch.Tensor] = {}
        self._hamming: dict[int, int] = {}
        self._client_norms: dict[int, torch.nn.ModuleList] = {}
        self.completed_round = 0

    @torch.no_grad()
    def dispatch(self, round_id: int, client_id: int) -> Dispatch:
        if round_id != self.completed_round + 1:
            raise ValueError("The MSCFL server can only dispatch the next round")
        cluster = self._assignments[client_id]
        model = deepcopy(self.models[cluster])
        if client_id in self._client_norms:
            copy_local_batchnorm(self._client_norms[client_id], local_batchnorm_layers(model))
        return Dispatch(model, cluster, self.pruning_rates[client_id], 1.0, 3)

    @torch.no_grad()
    def finish_round(
        self,
        round_id: int,
        dispatches: dict[int, Dispatch],
        uploads: dict[int, MSCFLUpload],
    ) -> dict:
        if round_id != self.completed_round + 1:
            raise ValueError("MSCFL round is out of order")
        if uploads.keys() != self.pruning_rates.keys() or dispatches.keys() != self.pruning_rates.keys():
            raise ValueError("MSCFL requires one upload and dispatch per client")
        if any(upload.samples < 1 for upload in uploads.values()):
            raise ValueError("Every MSCFL upload must contain at least one training example")

        initial = round_id == 1
        masks = {}
        hamming = {}
        client_norms = {}
        use_local_norms = bool(local_batchnorm_layers(self.models[0]))
        records = {}
        for client, rho in self.pruning_rates.items():
            upload = uploads[client]
            if use_local_norms:
                if upload.full_local_norms is None:
                    raise ValueError("Expected MSCFL's full per-client normalization state")
                client_norms[client] = deepcopy(upload.full_local_norms)
            mask = _channel_mask(upload.channel_indices, self._channel_widths)
            masks[client] = mask
            previous = self._masks.get(client)
            previous_distance = self._hamming.get(client)
            distance = None if previous is None else int((mask != previous).sum())
            threshold = None if previous_distance is None else self.hamming_threshold * previous_distance
            triggered = distance is not None and threshold is not None and distance > threshold
            if distance is not None:
                hamming[client] = distance
            records[client] = {
                "source_cluster": self._assignments[client], "rho": rho,
                "dispatch_alpha": dispatches[client].alpha,
                "migration_age": dispatches[client].migration_age,
                "cost": 0 if distance is None else distance,
                "hamming_distance": distance, "threshold": threshold, "triggered": triggered,
                "mask_bits": mask.numel(), "upload_mask_bytes": (mask.numel() + 7) // 8,
            }

        reclustered = not initial and any(record["triggered"] for record in records.values())
        assignments = self._assignments
        if initial or reclustered:
            previous_labels = list(self._assignments.values()) if reclustered else None
            labels = _cluster_masks(list(masks.values()), self.cluster_count, previous_labels)
            assignments = dict(zip(self.pruning_rates, labels, strict=True))

        groups = {label: [] for label in range(self.cluster_count)}
        for client, label in assignments.items():
            moved = not initial and label != self._assignments[client]
            groups[label].append(uploads[client])
            records[client].update(cluster=label, migrated=moved,
                                   migration_reason="hamming_recluster" if moved else None)
        self.models = {
            label: _masked_average(self.models[0 if initial else label], members)
            for label, members in groups.items()
        }
        self._assignments = assignments
        self._masks = masks
        self._hamming = hamming
        self._client_norms = client_norms
        self.completed_round = round_id
        return {
            "emd_solves": 0,
            "strategy": "mask_hc" if initial or reclustered else "mask_reuse",
            "reclustered": reclustered,
            "cluster_sizes": {label: len(group) for label, group in groups.items()},
            "clients": records,
        }
