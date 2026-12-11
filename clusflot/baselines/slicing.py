"""HeteroFL and FedRolex channel slicing under the common CNN protocol.

Both adaptations use the common model and the runner's shared cross-entropy and
optimizer. Optional local normalization is kept per client. The aggregation is
sample-weighted, including for FedRolex, whose main protocol weights clients
equally.
"""

from __future__ import annotations

from copy import deepcopy

import torch

from clusflot.core.server import Dispatch, Upload
from clusflot.models.prunable_models import (
    ChannelIndices, PrunableCNN, build_submodel, channel_widths, copy_local_batchnorm,
    local_batchnorm_layers, parameter_slices, retained_channel_widths, shared_model_state,
)


class SlicingServer:
    """Dispatch a fixed prefix (HeteroFL) or rolling window (FedRolex)."""

    def __init__(self, reference: PrunableCNN, pruning_rates: dict[int, float], *, rolling: bool) -> None:
        if not pruning_rates:
            raise ValueError("At least one client is required")
        self.model = deepcopy(reference).cpu()
        self.pruning_rates = dict(sorted(pruning_rates.items()))
        self.rolling = rolling
        self._client_norms: dict[int, torch.nn.ModuleList] = {}
        self.completed_round = 0

    def _channel_indices(self, round_id: int, rho: float) -> ChannelIndices:
        offset = round_id - 1 if self.rolling else 0
        kept, full = retained_channel_widths(self.model, rho), channel_widths(self.model)
        return tuple(
            (torch.arange(count, dtype=torch.long) + offset).remainder(capacity)
            for count, capacity in zip(kept, full, strict=True)
        )

    @torch.no_grad()
    def dispatch(self, round_id: int, client_id: int) -> Dispatch:
        if round_id != self.completed_round + 1:
            raise ValueError("The server can only dispatch the next round")
        rho = self.pruning_rates[client_id]
        indices = self._channel_indices(round_id, rho)
        model = build_submodel(self.model, rho, channel_indices=indices)
        if client_id in self._client_norms:
            copy_local_batchnorm(self._client_norms[client_id], local_batchnorm_layers(model), indices)
        return Dispatch(model=model, cluster=0, rho=rho, alpha=1.0, migration_age=3)

    @torch.no_grad()
    def finish_round(
        self, round_id: int, dispatches: dict[int, Dispatch], uploads: dict[int, Upload],
    ) -> dict:
        if round_id != self.completed_round + 1:
            raise ValueError("Round is out of order")
        if uploads.keys() != self.pruning_rates.keys() or dispatches.keys() != self.pruning_rates.keys():
            raise ValueError("This full-participation protocol requires an upload from each client")
        if any(upload.samples < 1 for upload in uploads.values()):
            raise ValueError("Every upload must contain at least one training example")

        state = shared_model_state(self.model)
        sums = {name: torch.zeros_like(value, dtype=torch.float64) for name, value in state.items()}
        samples = {name: torch.zeros_like(value, dtype=torch.long) for name, value in state.items()}
        default_norms = local_batchnorm_layers(self.model)
        client_norms = {}
        records = {}
        for client_id, rho in self.pruning_rates.items():
            channel_indices = self._channel_indices(round_id, rho)
            positions = parameter_slices(self.model, channel_indices)
            upload = uploads[client_id]
            local = shared_model_state(upload.model)
            for name in state:
                indices = positions[name]
                target = sums[name][indices]
                if local[name].shape != target.shape:
                    raise ValueError(f"Upload from client {client_id} has the wrong shape for {name}")
                sums[name][indices] = target.add_(local[name].to(target), alpha=upload.samples)
                samples[name][indices] += upload.samples
            if default_norms:
                # Compact rolling positions can represent different canonical channels next round.
                bank = deepcopy(self._client_norms.get(client_id, default_norms))
                copy_local_batchnorm(
                    local_batchnorm_layers(upload.model), bank, channel_indices, scatter=True
                )
                client_norms[client_id] = bank

            packet = dispatches[client_id]
            records[client_id] = {
                "source_cluster": 0, "cluster": 0, "rho": rho, "triggered": False, "migrated": False,
                "dispatch_alpha": packet.alpha, "migration_age": packet.migration_age,
            }

        for name, value in state.items():
            present = samples[name] > 0
            value[present] = (sums[name][present] / samples[name][present]).to(value.dtype)
        self._client_norms = client_norms
        self.completed_round = round_id
        return {
            "emd_solves": 0, "strategy": "position_average", "reclustered": False,
            "cluster_sizes": {0: len(records)}, "clients": records,
        }
