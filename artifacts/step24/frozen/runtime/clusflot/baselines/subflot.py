"""Single-global-model SubFLOT with independent OTP and OTA solves each round."""

from __future__ import annotations

from copy import deepcopy

import torch

from clusflot.core.ot_align import (
    PlanCache, _arithmetic_dtype, _cpu_weight, _paired_layers, _pairwise_cost, _project_inputs, _project_model,
    _solve,
    ot_prune_dispatch,
)
from clusflot.core.server import Dispatch, Upload, _weighted_aggregate
from clusflot.har import HARCNN


def _align_to_global(local: HARCNN, reference: HARCNN) -> tuple[HARCNN, int]:
    """Solve each hidden coupling after mapping client inputs into global coordinates."""
    plans = []
    input_map = None
    layers = _paired_layers(reference, local)
    dtype = _arithmetic_dtype(layers)
    for _, global_layer, client_layer in layers[:-1]:
        source = _project_inputs(_cpu_weight(client_layer.weight, dtype), input_map)
        target = _cpu_weight(global_layer.weight, dtype).flatten(1)
        cost = _pairwise_cost(source, target, wide=isinstance(global_layer, torch.nn.Conv2d))
        plan = _solve(cost)
        input_map = plan.to(dtype) * len(target)
        # The common projector stores plans with global rows and client columns.
        plans.append(plan.T.contiguous())
    aligned = _project_model(reference, local, PlanCache(tuple(plans)), downlink=False,
                             alpha=1.0, layers=layers)
    return aligned, len(plans)


class SubFLOTServer:
    def __init__(self, reference: HARCNN, pruning_rates: dict[int, float]) -> None:
        self.model = deepcopy(reference).cpu()
        self.pruning_rates = dict(pruning_rates)
        self.proxies: dict[int, HARCNN] = {}
        self._dispatch_solves: dict[int, int] = {}
        self.completed_round = 0

    @torch.no_grad()
    def dispatch(self, round_id: int, client_id: int) -> Dispatch:
        if round_id != self.completed_round + 1:
            raise ValueError("The server can only dispatch the next round")
        rho = self.pruning_rates[client_id]
        model, cache, _ = ot_prune_dispatch(self.model, self.proxies.get(client_id), rho, alpha=0.5)
        self._dispatch_solves[client_id] = len(cache.plans)
        return Dispatch(model, 0, rho, 0.5, 3)

    @torch.no_grad()
    def finish_round(
        self, round_id: int, dispatches: dict[int, Dispatch], uploads: dict[int, Upload],
    ) -> dict:
        if round_id != self.completed_round + 1:
            raise ValueError("Round is out of order")
        clients = self.pruning_rates.keys()
        if uploads.keys() != clients or dispatches.keys() != clients or self._dispatch_solves.keys() != clients:
            raise ValueError("Expected a dispatch and upload for every client")
        if any(upload.samples < 1 for upload in uploads.values()):
            raise ValueError("Every upload must contain at least one training example")

        members = []
        records = {}
        solves = sum(self._dispatch_solves.values())
        for client_id in self.pruning_rates:
            upload = uploads[client_id]
            aligned, count = _align_to_global(upload.model, self.model)
            solves += count
            members.append(Upload(aligned, upload.samples))
            records[client_id] = {
                "source_cluster": 0, "cluster": 0, "triggered": False, "migrated": False,
            }
        self.model = _weighted_aggregate(self.model, members)
        self.proxies = {client_id: upload.model for client_id, upload in uploads.items()}
        self._dispatch_solves.clear()
        self.completed_round = round_id
        return {"emd_solves": solves, "strategy": "full_otp_and_ota", "cluster_sizes": {0: len(clients)},
                "reclustered": False, "clients": records}
