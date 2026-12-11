"""HeteroFL and FedRolex channel slicing under the shared HARCNN protocol.

Both adaptations use HARCNN without activation scaling or static batch
normalization and use the runner's shared cross-entropy and optimizer. The
aggregation is sample-weighted, including for FedRolex, whose main protocol
weights clients equally.
"""

from __future__ import annotations

from copy import deepcopy

import torch

from clusflot.core.server import Dispatch, Upload
from clusflot.models.prunable_models import ChannelIndices, HARCNN, _submodel_width, build_submodel


class SlicingServer:
    """Dispatch a fixed prefix (HeteroFL) or rolling window (FedRolex)."""

    def __init__(self, reference: HARCNN, pruning_rates: dict[int, float], *, rolling: bool) -> None:
        if not pruning_rates:
            raise ValueError("At least one client is required")
        self.model = deepcopy(reference).cpu()
        self.pruning_rates = dict(sorted(pruning_rates.items()))
        self.rolling = rolling
        self.completed_round = 0

    def _channel_indices(self, round_id: int, rho: float) -> ChannelIndices:
        width = _submodel_width(self.model, rho)
        full_width = self.model.features[0].out_channels
        offset = round_id - 1 if self.rolling else 0
        first = (torch.arange(width, dtype=torch.long) + offset).remainder(full_width)
        second = (torch.arange(2 * width, dtype=torch.long) + offset).remainder(2 * full_width)
        return first, second

    @torch.no_grad()
    def dispatch(self, round_id: int, client_id: int) -> Dispatch:
        if round_id != self.completed_round + 1:
            raise ValueError("The server can only dispatch the next round")
        rho = self.pruning_rates[client_id]
        indices = self._channel_indices(round_id, rho)
        model = build_submodel(self.model, rho, channel_indices=indices)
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

        state = self.model.state_dict()
        sums = {name: torch.zeros_like(value, dtype=torch.float64) for name, value in state.items()}
        samples = {name: torch.zeros_like(value, dtype=torch.long) for name, value in state.items()}
        records = {}
        for client_id, rho in self.pruning_rates.items():
            first, second = self._channel_indices(round_id, rho)
            positions = {
                "features.0.weight": first,
                "features.0.bias": first,
                "features.3.weight": (second[:, None], first[None, :]),
                "features.3.bias": second,
                "classifier.weight": (slice(None), second),
                "classifier.bias": slice(None),
            }
            upload = uploads[client_id]
            local = upload.model.state_dict()
            for name, indices in positions.items():
                target = sums[name][indices]
                if local[name].shape != target.shape:
                    raise ValueError(f"Upload from client {client_id} has the wrong shape for {name}")
                sums[name][indices] = target.add_(local[name].to(target), alpha=upload.samples)
                samples[name][indices] += upload.samples

            packet = dispatches[client_id]
            records[client_id] = {
                "source_cluster": 0, "cluster": 0, "rho": rho, "triggered": False, "migrated": False,
                "dispatch_alpha": packet.alpha, "migration_age": packet.migration_age,
            }

        for name, value in state.items():
            present = samples[name] > 0
            value[present] = (sums[name][present] / samples[name][present]).to(value.dtype)
        self.completed_round = round_id
        return {
            "emd_solves": 0, "strategy": "position_average", "reclustered": False,
            "cluster_sizes": {0: len(records)}, "clients": records,
        }
