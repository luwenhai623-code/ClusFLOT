"""Clustered federated rounds with server-side structural model dispatch."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite

import numpy as np
import torch
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform
from torch import nn
from torch.nn.functional import cosine_similarity, normalize

from clusflot.core import prefix
from clusflot.core.ot_align import PlanCache, _project_model, _projected_uplink_delta, ot_align_upload
from clusflot.models.prunable_models import (
    build_submodel, convolution_layers, copy_local_batchnorm, local_batchnorm_layers,
    parameter_slices, retained_channel_widths, shared_model_state,
)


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


def _aligned_update(aligned: nn.Module, anchor: nn.Module, *,
                    layer_indices: tuple[int, ...] | None = None,
                    selected: tuple[torch.Tensor, ...] | None = None) -> tuple[torch.Tensor, ...]:
    layers = [name for name, layer in aligned.named_modules()
              if isinstance(layer, (nn.Conv1d, nn.Conv2d, nn.Linear))]
    current, initial = aligned.state_dict(), anchor.state_dict()
    names = layers[-2:] if layer_indices is None else [layers[i] for i in layer_indices]
    positions = parameter_slices(aligned, selected) if selected is not None else {}
    return tuple(torch.cat([(current[key][positions.get(key, ())] - initial[key][positions.get(key, ())]).flatten()
                            for key in (f"{name}.weight", f"{name}.bias") if key in current])
                 for name in names)


def _common_prefix_parts(upload: nn.Module, anchor: nn.Module,
                         first_width: int, last_width: int) -> tuple[torch.Tensor, ...]:
    """Raw updates on shared initial conv/head coordinates, before normalization.

    This requires prefix-sliced initialization, before any OT channel remapping.
    Common coordinates remove padding/selection artifacts; gradients can still
    depend on model width through the intervening layers.
    """
    first_name, first = convolution_layers(upload)[0]
    head_name, head = [(name, layer) for name, layer in upload.named_modules()
                       if isinstance(layer, nn.Linear)][-1]
    if not 1 <= first_width <= first.out_channels or not 1 <= last_width <= head.in_features:
        raise ValueError("Common-prefix dimensions must fit every client")
    current, initial = upload.state_dict(), anchor.state_dict()
    parts = []
    for name, indices in ((first_name, (slice(0, first_width),)),
                          (head_name, (slice(None), slice(0, last_width)))):
        key = f"{name}.weight"
        values = [(current[key][indices] - initial[key][indices]).flatten()]
        key = f"{name}.bias"
        if key in current:
            bias_indices = slice(0, first_width) if name == first_name else slice(None)
            values.append((current[key][bias_indices] - initial[key][bias_indices]).flatten())
        parts.append(torch.cat(values))
    return tuple(parts)


def _common_prefix_update(upload: nn.Module, anchor: nn.Module,
                          first_width: int, last_width: int) -> torch.Tensor:
    return torch.cat([normalize(part, dim=0) for part in
                      _common_prefix_parts(upload, anchor, first_width, last_width)])


def _width_centered_embeddings(parts: list[tuple[torch.Tensor, ...]], rhos: list[float],
                               *, center: bool = True) -> tuple[list[torch.Tensor], list[dict]]:
    """Center each raw layer within a width group, then normalize each client.

    Singletons retain their raw vector. Unit normalization can reintroduce a
    nonzero group mean; neither operation guarantees independence from width.
    """
    if not parts or len(parts) != len(rhos) or len({len(row) for row in parts}) != 1:
        raise ValueError("Expected matching nonempty client updates and pruning rates")
    raw = [torch.stack(layer) for layer in zip(*parts, strict=True)]
    centered = [layer.clone() for layer in raw]
    groups = {rho: [i for i, value in enumerate(rhos) if value == rho] for rho in sorted(set(rhos))}
    for indices in groups.values():
        if center and len(indices) >= 2:
            for layer in centered:
                layer[indices] -= layer[indices].mean(dim=0)
    normalized = [normalize(layer, dim=1) for layer in centered]
    vectors = list(torch.cat(normalized, dim=1).unbind(0))
    diagnostics = []
    for i, rho in enumerate(rhos):
        indices = groups[rho]
        diagnostics.append({
            "rho_group_size": len(indices), "centering_applied": center and len(indices) >= 2,
            "raw_l2": [float(layer[i].norm()) for layer in raw],
            "centered_l2": [float(layer[i].norm()) for layer in centered],
            "normalized_l2": [float(layer[i].norm()) for layer in normalized],
            "group_centered_mean_l2": [float(layer[indices].mean(dim=0).norm()) for layer in centered],
            "group_normalized_mean_l2": [float(layer[indices].mean(dim=0).norm()) for layer in normalized],
        })
    return vectors, diagnostics


def _layerwise_centered_embeddings(parts: list[tuple[torch.Tensor, ...]], rhos: list[float]
                                   ) -> tuple[list[torch.Tensor], list[dict]]:
    """Unit directions, then width-centered conv and globally centered OT head.

    Residuals are concatenated without further normalization. Directional
    dispersion determines branch energy, but dispersion is not a noise filter.
    """
    if not parts or len(parts) != len(rhos) or any(len(row) != 2 for row in parts):
        raise ValueError("Expected one conv/head pair and pruning rate per client")
    raw = [torch.stack(layer) for layer in zip(*parts, strict=True)]
    unit = [normalize(layer, dim=1) for layer in raw]
    residual = [layer.clone() for layer in unit]
    groups = {rho: [i for i, value in enumerate(rhos) if value == rho] for rho in sorted(set(rhos))}
    for indices in groups.values():
        if len(indices) >= 2:
            residual[0][indices] -= unit[0][indices].mean(dim=0)
    residual[1] -= unit[1].mean(dim=0)
    energies = torch.stack([layer.square().sum() for layer in residual])
    fractions = (energies / energies.sum().clamp_min(1e-12)).tolist()
    vectors = list(torch.cat(residual, dim=1).unbind(0))
    diagnostics = []
    for i, rho in enumerate(rhos):
        indices = groups[rho]
        diagnostics.append({
            "rho_group_size": len(indices), "conv_group_centering_applied": len(indices) >= 2,
            "raw_l2": [float(layer[i].norm()) for layer in raw],
            "unit_l2": [float(layer[i].norm()) for layer in unit],
            "residual_l2": [float(layer[i].norm()) for layer in residual],
            "conv_group_residual_mean_l2": float(residual[0][indices].mean(dim=0).norm()),
            "head_global_residual_mean_l2": float(residual[1].mean(dim=0).norm()),
            "layer_energy_fraction": fractions,
            "vector_dimensions": [layer.shape[1] for layer in raw],
        })
    return vectors, diagnostics


def _bias_rms_embeddings(parts: list[tuple[torch.Tensor, ...]], rhos: list[float]
                         ) -> tuple[list[torch.Tensor], list[dict]]:
    """Raw bias and width-centered conv residuals with a common group RMS.

    No client is unit-normalized. A zero-radius group remains zero; it cannot
    acquire the positive target radius without inventing an update direction.
    """
    if not parts or len(parts) != len(rhos) or any(len(row) != 2 for row in parts):
        raise ValueError("Expected one conv/bias pair and pruning rate per client")
    raw = [torch.stack(layer).to(torch.float64) for layer in zip(*parts, strict=True)]
    centered = [layer.clone() for layer in raw]
    groups = {rho: [i for i, value in enumerate(rhos) if value == rho] for rho in sorted(set(rhos))}
    for indices in groups.values():
        centered[0][indices] -= raw[0][indices].mean(dim=0)
    centered[1] -= raw[1].mean(dim=0)
    rms_all = centered[0].square().sum(dim=1).mean().sqrt()
    residual = [layer.clone() for layer in centered]
    group_rms, scales = {}, {}
    for rho, indices in groups.items():
        rms = centered[0][indices].square().sum(dim=1).mean().sqrt()
        scale = rms_all / rms if rms > 0 else rms.new_zeros(())
        residual[0][indices] *= scale
        group_rms[rho], scales[rho] = rms, scale
    energies = torch.stack([layer.square().sum() for layer in residual])
    total = energies.sum()
    fractions = (energies / total).tolist() if total > 0 else [0.0, 0.0]
    conv_before = float(centered[0].square().sum())
    vectors = list(torch.cat(residual, dim=1).unbind(0))
    diagnostics = []
    for i, rho in enumerate(rhos):
        indices = groups[rho]
        diagnostics.append({
            "rho_group_size": len(indices), "conv_group_centering_applied": True,
            "raw_l2": [float(layer[i].norm()) for layer in raw],
            "centered_l2": [float(layer[i].norm()) for layer in centered],
            "residual_l2": [float(layer[i].norm()) for layer in residual],
            "conv_rms_before": float(group_rms[rho]),
            "conv_rms_after": float(residual[0][indices].square().sum(dim=1).mean().sqrt()),
            "conv_rms_all": float(rms_all), "conv_rms_scale": float(scales[rho]),
            "conv_zero_rms": bool(group_rms[rho] == 0),
            "conv_group_residual_mean_l2": float(residual[0][indices].mean(dim=0).norm()),
            "bias_global_residual_mean_l2": float(residual[1].mean(dim=0).norm()),
            "conv_energy_before": conv_before, "conv_energy_after": float(energies[0]),
            "layer_energy_fraction": fractions,
            "vector_dimensions": [layer.shape[1] for layer in raw],
        })
    return vectors, diagnostics


def _warmup_embedding_panel(parts: list[tuple[torch.Tensor, ...]], rhos: list[float]
                            ) -> tuple[dict[str, list[torch.Tensor]], list[dict]]:
    """Compare three predeclared representations from identical raw updates."""
    if not parts or len(parts) != len(rhos) or any(len(row) != 2 for row in parts):
        raise ValueError("Expected conv/head updates and pruning rates")
    conv, head = [torch.stack(layer).to(torch.float64) for layer in zip(*parts, strict=True)]
    centered_conv = conv.clone()
    groups = {rho: [i for i, r in enumerate(rhos) if r == rho] for rho in sorted(set(rhos))}
    for indices in groups.values():
        centered_conv[indices] -= conv[indices].mean(dim=0)
    centered_head = head - head.mean(dim=0)
    unit_conv, unit_head = normalize(centered_conv, dim=1), normalize(centered_head, dim=1)
    vectors = {"A": list(head.unbind(0)), "B": list(centered_conv.unbind(0)),
               "C": list(torch.cat((unit_conv, unit_head), dim=1).unbind(0))}
    diagnostics = []
    for i, rho in enumerate(rhos):
        digest = sha256()
        for part in (conv[i], head[i]):
            digest.update(part.numel().to_bytes(8, "little"))
            digest.update(part.detach().contiguous().cpu().numpy().tobytes())
        diagnostics.append({
            "raw_l2": [float(conv[i].norm()), float(head[i].norm())],
            "centered_l2": [float(centered_conv[i].norm()), float(centered_head[i].norm())],
            "c_unit_l2": [float(unit_conv[i].norm()), float(unit_head[i].norm())],
            "rho_group_size": len(groups[rho]),
            "conv_group_centered_mean_l2": float(centered_conv[groups[rho]].mean(dim=0).norm()),
            "head_global_centered_mean_l2": float(centered_head.mean(dim=0).norm()),
            "input_sha256": digest.hexdigest(),
            "vector_dimensions": {name: values[i].numel() for name, values in vectors.items()},
        })
    return vectors, diagnostics


def _layer_cosine(update: tuple[torch.Tensor, ...], direction: tuple[torch.Tensor, ...]) -> float:
    scores = [cosine_similarity(delta, reference, dim=0, eps=1e-12)
              for delta, reference in zip(update, direction, strict=True)]
    return float(torch.stack(scores).mean().clamp(-1, 1))


def _direction_diagnostic(update: tuple[torch.Tensor, ...], direction: tuple[torch.Tensor, ...],
                          reference: nn.Module, cache: PlanCache,
                          indices: tuple[int, ...]) -> dict:
    layers = [(name, layer) for name, layer in reference.named_modules()
              if isinstance(layer, (nn.Conv1d, nn.Conv2d, nn.Linear))]
    return {
        "layers": [layers[i][0] for i in indices],
        "active_dimensions": [value.numel() for value in update],
        "full_dimensions": [sum(p.numel() for p in layers[i][1].parameters()) for i in indices],
        "layer_cosines": [float(cosine_similarity(a, b, dim=0, eps=1e-12))
                          for a, b in zip(update, direction, strict=True)],
        "update_norms": [float(value.norm()) for value in update],
        "direction_norms": [float(value.norm()) for value in direction],
        "selected_channels": [value.tolist() for value in cache.selected],
        "coordinate_rule": "cache_selected_output_input_kernel_and_bias",
    }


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


@torch.no_grad()
def _equal_cluster_mean(models: dict[int, nn.Module]) -> nn.Module:
    """Freeze an equal-cluster parameter mean in the existing server coordinates."""
    if not models:
        raise ValueError("A cluster mean requires at least one model")
    model = deepcopy(models[min(models)])
    states = [shared_model_state(models[label]) for label in sorted(models)]
    for name, value in shared_model_state(model).items():
        value.copy_(torch.stack([state[name] for state in states]).mean(dim=0))
    return model


def _sparse_aggregate(
    reference: nn.Module, members: list[Upload], caches: list[PlanCache],
) -> nn.Module:
    """Average each matched coordinate over clients that actually supply it."""
    return _coordinate_aggregate(reference, members, [cache.selected for cache in caches])


def _coordinate_aggregate(reference: nn.Module, members: list[Upload],
                          selections: list[tuple[torch.Tensor, ...]]) -> nn.Module:
    """Sample-weighted averaging only where each compact upload supplies a coordinate."""
    model = deepcopy(reference)
    result = shared_model_state(model)
    sums = {name: torch.zeros_like(value) for name, value in result.items()}
    samples = {name: torch.zeros_like(value, dtype=torch.long) for name, value in result.items()}
    for upload, selected in zip(members, selections, strict=True):
        positions = parameter_slices(model, selected)
        local = shared_model_state(upload.model)
        for name in result:
            indices = positions[name]
            target = sums[name][indices]
            if local[name].shape != target.shape:
                raise ValueError(f"Upload has the wrong shape for {name}")
            sums[name][indices] = target.add_(local[name].to(target), alpha=upload.samples)
            samples[name][indices] += upload.samples
    for name, value in result.items():
        present = samples[name] > 0
        value[present] = (sums[name][present] / samples[name][present]).to(value.dtype)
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
                 kappa: float = 2.0, alpha: float = 0.5,
                 warmup_rounds: int = 1, width_centering: bool = False,
                 layerwise_centering: bool = False, bias_rms_embedding: bool = False,
                 embedding_panel: bool = False, embedding_c: bool = False,
                 embedding_classifier_only: bool = False,
                 active_conv1_direction: bool = False,
                 cluster_mean_direction: bool = False) -> None:
        if not 1 <= clusters <= len(pruning_rates) or cache_period < 1 or window < 2:
            raise ValueError("Invalid cluster, cache period, or monitoring window configuration")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("Alpha must be between zero and one")
        self._clustering_reference = deepcopy(reference).cpu()
        self.models = {0: deepcopy(self._clustering_reference)}
        self.pruning_rates = dict(sorted(pruning_rates.items()))
        self.clients = {client_id: ClientState() for client_id in self.pruning_rates}
        self.cluster_count = clusters
        self.cache_period = cache_period
        self.window = window
        self.kappa = kappa
        self.alpha = alpha
        self.prefix_alignment = False
        self.detect_drift = True
        self.completed_round = 0
        self._vision = any(isinstance(layer, nn.Conv2d) for layer in reference.modules())
        if not isinstance(warmup_rounds, int) or warmup_rounds < 1:
            raise ValueError("Warm-up rounds must be a positive integer")
        if embedding_c and (not self._vision or not getattr(reference, "group_norms", ())
                            or warmup_rounds != 1 or width_centering or layerwise_centering
                            or bias_rms_embedding or embedding_panel or embedding_classifier_only):
            raise ValueError("Round-one Embedding C requires a GroupNorm vision model without other warm-up modes")
        self.embedding_c = embedding_c
        if embedding_classifier_only and (not self._vision or not getattr(reference, "group_norms", ())
                                          or warmup_rounds != 1 or width_centering or layerwise_centering
                                          or bias_rms_embedding or embedding_panel or embedding_c):
            raise ValueError("Round-one classifier-only embedding requires a GroupNorm vision model without other warm-up modes")
        self.embedding_classifier_only = embedding_classifier_only
        if active_conv1_direction and (not self._vision or not embedding_c):
            raise ValueError("Active conv1 direction requires a GroupNorm vision model with round-one Embedding C")
        self.active_conv1_direction = active_conv1_direction
        if cluster_mean_direction and not active_conv1_direction:
            raise ValueError("Cluster-mean direction requires active conv1 direction")
        self.cluster_mean_direction = cluster_mean_direction
        layer_count = sum(isinstance(layer, (nn.Conv1d, nn.Conv2d, nn.Linear)) for layer in reference.modules())
        if active_conv1_direction and layer_count < 3:
            raise ValueError("Active conv1 direction requires distinct first, final hidden, and classifier layers")
        self._direction_indices = (0, layer_count - 2, layer_count - 1)
        self._shared_warmup = warmup_rounds > 1 or width_centering
        if self._shared_warmup and not self._vision:
            raise ValueError("Shared prefix warm-up is supported only for vision models")
        self.warmup_rounds = warmup_rounds
        self.width_centering = width_centering
        if layerwise_centering and not width_centering:
            raise ValueError("Layerwise centering requires width centering")
        if bias_rms_embedding and (not width_centering or layerwise_centering):
            raise ValueError("Bias/RMS embedding requires width centering without layerwise centering")
        self.layerwise_centering = layerwise_centering
        self.bias_rms_embedding = bias_rms_embedding
        if embedding_panel and (warmup_rounds < 2 or not width_centering or layerwise_centering
                                or bias_rms_embedding or not getattr(reference, "group_norms", ())):
            raise ValueError("Embedding panel requires GroupNorm shared warm-up without other embedding variants")
        self.embedding_panel = embedding_panel

    def _anchor_delta(self, aligned: nn.Module, download: nn.Module,
                      reference: nn.Module, cache: PlanCache) -> tuple[torch.Tensor, ...]:
        if self._vision:
            return _projected_uplink_delta(
                aligned, download, cache, sparse=True,
                layer_indices=self._direction_indices if self.active_conv1_direction else None,
                compact=self.active_conv1_direction,
            )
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
        alpha = 0.9 if age == 0 else self.alpha
        if self._shared_warmup and round_id <= self.warmup_rounds:
            indices = tuple(torch.arange(width) for width in retained_channel_widths(reference, rho))
            model = build_submodel(reference, rho, channel_indices=indices)
            if state.proxy is not None:
                previous = shared_model_state(state.proxy)
                for name, value in shared_model_state(model).items():
                    value.mul_(alpha).add_(previous[name], alpha=1.0 - alpha)
                if local_batchnorm_layers(model):
                    copy_local_batchnorm(local_batchnorm_layers(state.proxy), local_batchnorm_layers(model))
            return Dispatch(model, 0, rho, alpha, age, deepcopy(model))
        if state.proxy is None:
            # Shared warm-up coordinates are required by the visual embedding.
            indices = (tuple(torch.arange(width) for width in retained_channel_widths(reference, rho))
                       if self._vision else None)
            model = build_submodel(reference, rho, channel_indices=indices)
            return Dispatch(model, state.cluster, rho, alpha, age, deepcopy(model))
        if state.cache is None:
            raise RuntimeError("A trained client proxy requires a transport cache")
        project = prefix.project if self.prefix_alignment else _project_model
        model = project(reference, state.proxy, state.cache, downlink=True, alpha=alpha,
                               hard_downlink=self._vision)
        return Dispatch(model, state.cluster, rho, alpha, age)

    def _finish_visual_warmup(self, round_id: int, dispatches: dict[int, Dispatch],
                              uploads: dict[int, Upload]) -> dict:
        """Train one shared model for every warm-up round; split only at its end."""
        reference = self.models[0]
        client_ids = list(self.clients)
        applied = round_id == self.warmup_rounds
        diagnose = round_id in (1, self.warmup_rounds)
        diagnostic = {}
        diagnostic_solves = {}
        if diagnose:
            first_width = min(convolution_layers(upload.model)[0][1].out_channels
                              for upload in uploads.values())
            last_width = min(upload.model.classifier.in_features for upload in uploads.values())
            parts = []
            for client_id in client_ids:
                anchor = dispatches[client_id].warmup_anchor
                if anchor is None:
                    raise ValueError("Shared warm-up requires the actual dispatched anchor")
                local = uploads[client_id].model
                prefix_parts = _common_prefix_parts(local, anchor, first_width, last_width)
                if self.bias_rms_embedding:
                    bias = local.classifier.bias.detach() - anchor.classifier.bias.detach()
                    parts.append((prefix_parts[0], bias))
                elif self.layerwise_centering or self.embedding_panel:
                    aligned, cache, _ = ot_align_upload(local, reference, sparse=True)
                    # Upload and actual dispatch anchor use the same fresh map.
                    head = _projected_uplink_delta(aligned, anchor, cache, sparse=True)[-1]
                    parts.append((prefix_parts[0], head))
                    diagnostic_solves[client_id] = len(cache.plans)
                else:
                    parts.append(prefix_parts)
            rates = [self.pruning_rates[i] for i in client_ids]
            if self.embedding_panel:
                panel, statistics = _warmup_embedding_panel(parts, rates)
                panel_labels = {name: _cosine_clusters(vectors, self.cluster_count, ward=True)
                                for name, vectors in panel.items()}
                labels = panel_labels["C"]
                for i, stats in enumerate(statistics):
                    stats.update(panel_clusters={name: values[i] for name, values in panel_labels.items()},
                                 applied_panel="C" if applied else None)
            elif self.bias_rms_embedding:
                vectors, statistics = _bias_rms_embeddings(parts, rates)
            elif self.layerwise_centering:
                vectors, statistics = _layerwise_centered_embeddings(parts, rates)
            else:
                vectors, statistics = _width_centered_embeddings(parts, rates, center=self.width_centering)
            if not self.embedding_panel:
                labels = _cosine_clusters(vectors, self.cluster_count, ward=True)
            if self.bias_rms_embedding:
                dimensions = {"conv_prefix_width": first_width, "bias_dimensions": reference.classifier.out_features}
            elif self.layerwise_centering or self.embedding_panel:
                dimensions = {"conv_prefix_width": first_width, "head_reference_width": reference.classifier.in_features}
            else:
                dimensions = {"prefix_widths": [first_width, last_width]}
            diagnostic = {client_id: dict(stats, cluster=label, applied=applied, **dimensions)
                          for client_id, label, stats in zip(client_ids, labels, statistics, strict=True)}

        # Every warm-up round aggregates all clients in the unchanged canonical basis.
        selections = [tuple(torch.arange(width) for width in retained_channel_widths(reference, self.pruning_rates[i]))
                      for i in client_ids]
        shared = _coordinate_aggregate(reference, [uploads[i] for i in client_ids], selections)
        models = ({label: deepcopy(shared) for label in range(self.cluster_count)} if applied else {0: shared})
        states, records = {}, {}
        solves = sum(diagnostic_solves.values())
        sizes = dict.fromkeys(models, 0)
        for client_id in client_ids:
            upload, packet = uploads[client_id], dispatches[client_id]
            destination = diagnostic[client_id]["cluster"] if applied else 0
            cache, cache_cost = None, None
            if applied:
                _, cache, cache_cost = ot_align_upload(upload.model, models[destination], sparse=True)
                solves += len(cache.plans)
            states[client_id] = ClientState(destination, upload.model, cache, (), None)
            sizes[destination] += 1
            records[client_id] = {
                "source_cluster": 0, "cluster": destination, "rho": packet.rho,
                "dispatch_alpha": packet.alpha, "migration_age": packet.migration_age,
                "triggered": False, "migrated": False, "migration_reason": None,
                "cost": None, "threshold": None, "transport_cost": None, "direction_cosine": None,
                "candidate_similarities": {}, "warmup_phase": True,
                "warmup_diagnostic": diagnostic.get(client_id), "warmup_cache_transport_cost": cache_cost,
            }
            if self.layerwise_centering or self.bias_rms_embedding or self.embedding_panel:
                records[client_id].update(warmup_diagnostic_emd_solves=diagnostic_solves.get(client_id, 0),
                                          warmup_transition_emd_solves=len(cache.plans) if cache else 0)
        self.models, self.clients, self.completed_round = models, states, round_id
        return {"emd_solves": solves, "strategy": "warmup_split" if applied else "shared_prefix_warmup",
                "reclustered": False, "cluster_sizes": sizes, "clients": records}

    @torch.no_grad()
    def finish_round(self, round_id: int, dispatches: dict[int, Dispatch],
                     uploads: dict[int, Upload]) -> dict:
        if round_id != self.completed_round + 1:
            raise ValueError("Round is out of order")
        if uploads.keys() != self.clients.keys() or dispatches.keys() != self.clients.keys():
            raise ValueError("This full-participation protocol requires an upload from each client")
        if any(upload.samples < 1 for upload in uploads.values()):
            raise ValueError("Every upload must contain at least one training example")
        if self._shared_warmup and round_id <= self.warmup_rounds:
            return self._finish_visual_warmup(round_id, dispatches, uploads)

        warmup = round_id == 1
        scheduled = (round_id - 1) % self.cache_period == 0
        records = {}
        source_alignments = {}
        fresh_alignments = {}
        destinations = {client_id: state.cluster for client_id, state in self.clients.items()}
        use_cluster_mean = self.cluster_mean_direction and len(self.models) > 1
        direction_reference = (_equal_cluster_mean(self.models) if use_cluster_mean
                               else self._clustering_reference)
        directions = {label: (None if self.active_conv1_direction else _aligned_update(model, direction_reference))
                      for label, model in self.models.items()}
        warmup_embeddings = []
        embedding_c_parts = []
        alignment_options = {"sparse": True} if self._vision else {}
        if warmup and self._vision:
            first_width = min(convolution_layers(upload.model)[0][1].out_channels
                              for upload in uploads.values())
            last_width = min(upload.model.classifier.in_features for upload in uploads.values())

        align = prefix.align if self.prefix_alignment else ot_align_upload

        def fresh_alignment(client_id: int, cluster: int):
            key = (client_id, cluster)
            if key not in fresh_alignments:
                fresh_alignments[key] = align(
                    uploads[client_id].model, self.models[cluster], **alignment_options,
                )
            return fresh_alignments[key]

        for client_id, state in self.clients.items():
            upload = uploads[client_id]
            reference = self.models[state.cluster]
            source = (fresh_alignment(client_id, state.cluster) if state.cache is None
                      else align(upload.model, reference, state.cache, **alignment_options))
            source_alignments[client_id] = source
            aligned, cache, transport_cost = source
            dispatch = dispatches[client_id]
            download = dispatch.warmup_anchor if warmup else dispatch.model
            if download is None:
                raise ValueError("Warm-up aggregation requires the initial dispatched anchors")
            delta = self._anchor_delta(aligned, download, reference, cache)
            if warmup:
                if self.embedding_c or self.embedding_classifier_only:
                    conv, _ = _common_prefix_parts(upload.model, download, first_width, last_width)
                    # R1 clustering keeps the original full, zero-padded C head.
                    head = (_projected_uplink_delta(aligned, download, cache, sparse=True)[-1]
                            if self.active_conv1_direction else delta[-1])
                    embedding_c_parts.append((conv, head))
                else:
                    warmup_embeddings.append(
                        _common_prefix_update(upload.model, download, first_width, last_width)
                        if self._vision else torch.cat(delta)
                    )

            direction = (_aligned_update(reference, direction_reference,
                                         layer_indices=self._direction_indices, selected=cache.selected)
                         if self.active_conv1_direction else directions[state.cluster])
            source_affinity = _layer_cosine(delta, direction)
            score = 0.5 * (transport_cost + 1.0 - source_affinity)
            threshold = None
            if self.detect_drift and len(state.costs) == self.window:
                mean = float(np.mean(state.costs))
                noise = max(float(np.std(state.costs)), 0.08 * mean, 1e-6)
                threshold = mean + self.kappa * noise
            triggered = dispatch.migration_age >= 3 and threshold is not None and score > threshold
            candidates = {}
            candidate_diagnostics = {}
            if triggered:
                # Put the source first so an affinity tie keeps the current assignment.
                labels = (state.cluster, *(label for label in directions if label != state.cluster))
                for label in labels:
                    aligned_k, cache_k, _ = fresh_alignment(client_id, label)
                    delta_k = self._anchor_delta(aligned_k, download, self.models[label], cache_k)
                    direction_k = (_aligned_update(self.models[label], direction_reference,
                                                   layer_indices=self._direction_indices, selected=cache_k.selected)
                                   if self.active_conv1_direction else directions[label])
                    candidates[label] = _layer_cosine(delta_k, direction_k)
                    if self.active_conv1_direction:
                        candidate_diagnostics[label] = _direction_diagnostic(
                            delta_k, direction_k, self.models[label], cache_k, self._direction_indices)
                destinations[client_id] = max(candidates, key=candidates.__getitem__)

            record = records[client_id] = {
                "source_cluster": state.cluster, "rho": dispatch.rho,
                "dispatch_alpha": dispatch.alpha, "migration_age": dispatch.migration_age,
                "cost": score, "threshold": threshold, "triggered": triggered,
                "transport_cost": transport_cost, "direction_cosine": source_affinity,
                "candidate_similarities": candidates,
            }
            if self.active_conv1_direction:
                record["direction_diagnostic"] = _direction_diagnostic(
                    delta, direction, reference, cache, self._direction_indices)
                record["candidate_direction_diagnostics"] = candidate_diagnostics
            if self.cluster_mean_direction:
                record["direction_reference_diagnostic"] = {
                    "type": "cluster_mean" if use_cluster_mean else "initial_model_fallback",
                    "cluster_count": len(self.models), "frozen_before_aggregation": True,
                }
            if warmup:
                record["norm_check"] = _layer_norms(aligned, reference)

        if warmup:
            if self.embedding_c or self.embedding_classifier_only:
                panel, statistics = _warmup_embedding_panel(embedding_c_parts, list(self.pruning_rates.values()))
                warmup_embeddings = panel["C"]
                if self.embedding_classifier_only:
                    # Remove only C's conv branch; preserve its exact centered,
                    # unit-normalized full sparse-OT head and shared input audit.
                    head_dimensions = embedding_c_parts[0][1].numel()
                    warmup_embeddings = [vector[-head_dimensions:] for vector in warmup_embeddings]
            labels = _cosine_clusters(warmup_embeddings, self.cluster_count, ward=self._vision)
            destinations.update(zip(self.clients, labels, strict=True))
            if self.embedding_c or self.embedding_classifier_only:
                head_width = self.models[0].classifier.in_features
                for client_id, label, stats in zip(self.clients, labels, statistics, strict=True):
                    records[client_id]["embedding_diagnostic"] = {
                        **stats, "cluster": label, "applied": True, "embedding": "C",
                        "conv_prefix_width": first_width, "head_reference_width": head_width,
                    }
                    if self.embedding_classifier_only:
                        records[client_id]["embedding_diagnostic"].update(
                            embedding="classifier_only",
                            embedding_definition="unit_global_centered_full_ot_classifier",
                            selected_dimensions=head_dimensions,
                        )

        states = {}
        groups = {label: [] for label in range(self.cluster_count)}
        group_caches = {label: [] for label in range(self.cluster_count)}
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
            groups[destination].append(upload if self._vision else Upload(aligned, upload.samples))
            group_caches[destination].append(cache)
            # Collect the new epoch only after the reset. This upload was scored in the old regime.
            history = () if reset else (*state.costs, record["cost"])[-self.window:]
            states[client_id] = ClientState(
                destination, upload.model, cache, history, round_id + 1 if reset else state.reset_round
            )
            record.update(cluster=destination, migrated=moved,
                          migration_reason="directional_drift" if moved else None)

        models = {}
        for label, members in groups.items():
            reference = self.models[0] if warmup else self.models[label]
            models[label] = (_sparse_aggregate(reference, members, group_caches[label])
                             if self._vision else _weighted_aggregate(reference, members))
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
