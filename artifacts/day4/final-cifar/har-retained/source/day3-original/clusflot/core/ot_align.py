"""Progressive channel transport for sequential, width-pruned CNNs."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import ot
import torch
from torch import nn


_LAYER_TYPES = (nn.Conv1d, nn.Conv2d, nn.Linear)
_NORM_EPSILON = 1e-12
_MARGINAL_TOLERANCE = 1e-8


@dataclass(frozen=True)
class PlanCache:
    """Raw probability couplings, with cluster rows and client columns.

    Keeping the raw couplings preserves their probability marginals. Each
    direction normalizes its target marginal only when projecting weights.
    """

    plans: tuple[torch.Tensor, ...]


def _paired_layers(cluster: nn.Module, client: nn.Module):
    cluster_layers = {
        name: layer for name, layer in cluster.named_modules()
        if isinstance(layer, _LAYER_TYPES)
    }
    client_layers = {
        name: layer for name, layer in client.named_modules()
        if isinstance(layer, _LAYER_TYPES)
    }
    if list(cluster_layers) != list(client_layers) or len(cluster_layers) < 2:
        raise ValueError("Expected matching layers with at least one hidden layer and a classifier")

    pairs = []
    for name, cluster_layer in cluster_layers.items():
        client_layer = client_layers[name]
        if type(cluster_layer) is not type(client_layer):
            raise ValueError(f"Incompatible layer types at {name!r}")
        if any(getattr(layer, "groups", 1) != 1 for layer in (cluster_layer, client_layer)):
            raise ValueError(f"Grouped convolution is unsupported at {name!r}")
        if (cluster_layer.bias is None) != (client_layer.bias is None):
            raise ValueError(f"Inconsistent bias at {name!r}")
        if cluster_layer.weight.shape[2:] != client_layer.weight.shape[2:]:
            raise ValueError(f"Inconsistent convolution kernel dimensions at {name!r}")
        pairs.append((name, cluster_layer, client_layer))

    classifier = pairs[-1]
    if not isinstance(classifier[1], nn.Linear) or classifier[1].out_features != classifier[2].out_features:
        raise ValueError("Expected a linear classifier with the same class count in both models")
    for model, layers in ((cluster, cluster_layers), (client, client_layers)):
        layer_parameter_ids = {
            id(parameter)
            for layer in layers.values()
            for parameter in layer.parameters(recurse=False)
        }
        if any(id(parameter) not in layer_parameter_ids for parameter in model.parameters()):
            raise ValueError("All model parameters must belong to the supported linear or convolutional layers")
    return pairs


def _cpu_weight(weight: torch.Tensor) -> torch.Tensor:
    return weight.detach().to(device="cpu", dtype=torch.float64)


def _project_inputs(weight: torch.Tensor, input_map: torch.Tensor | None) -> torch.Tensor:
    """Move input channel coordinates, preserving each channel's spatial values."""
    if input_map is None:
        return weight.flatten(1)
    if weight.shape[1] % input_map.shape[0] != 0:
        raise ValueError("Transport plan does not match the layer's input channel dimensions")
    channel_weights = weight.reshape(weight.shape[0], input_map.shape[0], -1)
    return torch.einsum("ois,ij->ojs", channel_weights, input_map).flatten(1)


def _solve(cost: torch.Tensor) -> torch.Tensor:
    rows, cols = cost.shape
    source_mass = torch.full((rows,), 1.0 / rows, dtype=torch.float64)
    target_mass = torch.full((cols,), 1.0 / cols, dtype=torch.float64)
    return torch.from_numpy(ot.emd(source_mass.numpy(), target_mass.numpy(), cost.numpy()))


def _validate_plan(plan: torch.Tensor, shape: tuple[int, int]) -> None:
    if not isinstance(plan, torch.Tensor) or plan.shape != shape:
        raise ValueError(f"Expected a transport coupling of shape {shape}")
    if plan.device.type != "cpu" or not plan.is_floating_point():
        raise ValueError("Transport couplings must be floating point CPU tensors")
    if not torch.isfinite(plan).all() or (plan < 0).any():
        raise ValueError("Transport couplings must have finite nonnegative entries")
    rows, cols = shape
    for marginal, expected in ((plan.sum(1), 1.0 / rows), (plan.sum(0), 1.0 / cols)):
        if not torch.allclose(
            marginal,
            torch.full_like(marginal, expected),
            rtol=0.0,
            atol=_MARGINAL_TOLERANCE,
        ):
            raise ValueError("Transport coupling does not have uniform probability marginals")


def _transport(cluster: nn.Module, client: nn.Module, cache: PlanCache | None) -> tuple[PlanCache, float]:
    *hidden_layers, (_, cluster_classifier, client_classifier) = _paired_layers(cluster, client)
    if cache is not None and len(cache.plans) != len(hidden_layers):
        raise ValueError("Cached transport plan count does not match the number of hidden layers")

    plans = []
    distances = []
    input_map = None
    for index, (_, cluster_layer, client_layer) in enumerate(hidden_layers):
        cluster_weight = _cpu_weight(cluster_layer.weight)
        cluster_rows = _project_inputs(cluster_weight, input_map)
        client_rows = _cpu_weight(client_layer.weight).flatten(1)
        if cluster_rows.shape[1] != client_rows.shape[1]:
            raise ValueError("Aligned cluster filters and client filters have different dimensions")
        scale = torch.linalg.vector_norm(cluster_weight).clamp_min(_NORM_EPSILON)
        shape = (len(cluster_rows), len(client_rows))
        if cache is None:
            costs = torch.cdist(cluster_rows, client_rows, compute_mode="donot_use_mm_for_euclid_dist")
            plan = _solve(costs)
            _validate_plan(plan, shape)
            distance = (plan * costs).sum()
        else:
            plan = cache.plans[index]
            _validate_plan(plan, shape)
            row_indices, col_indices = torch.nonzero(plan, as_tuple=True)
            paired_rows = cluster_rows[row_indices] - client_rows[col_indices]
            distance = (plan[row_indices, col_indices] * torch.linalg.vector_norm(paired_rows, dim=1)).sum()
        plans.append(plan)
        distances.append(float(distance / scale))
        input_map = plan.to(torch.float64) * shape[1]

    cluster_head = _cpu_weight(cluster_classifier.weight)
    projected_head = _project_inputs(cluster_head, input_map)
    client_head = _cpu_weight(client_classifier.weight)
    if projected_head.shape != client_head.shape:
        raise ValueError("Aligned cluster classifier and client classifier have different dimensions")
    # Rows already identify the same classes. Only hidden input channels need alignment.
    head_scale = torch.linalg.vector_norm(cluster_head).clamp_min(_NORM_EPSILON)
    head_residual = float(torch.linalg.vector_norm(projected_head - client_head) / head_scale)
    hidden_cost = sum(distances) / len(distances)
    return (PlanCache(tuple(plans)) if cache is None else cache), (hidden_cost + head_residual) / 2


def _project_model(
    cluster: nn.Module,
    client: nn.Module,
    cache: PlanCache,
    *,
    downlink: bool,
    alpha: float,
) -> nn.Module:
    result = deepcopy(client if downlink else cluster)
    layers = _paired_layers(cluster, client)
    input_map = None
    for index, (name, cluster_layer, client_layer) in enumerate(layers):
        source = cluster_layer if downlink else client_layer
        target = result.get_submodule(name)
        weight = _project_inputs(_cpu_weight(source.weight), input_map)
        bias = _cpu_weight(source.bias) if source.bias is not None else None
        if index < len(cache.plans):
            coupling = cache.plans[index].to(torch.float64)
            output_map = coupling if downlink else coupling.T
            output_map = output_map * output_map.shape[1]
            weight = output_map.T @ weight
            if bias is not None:
                bias = output_map.T @ bias
            input_map = output_map
        if weight.shape != (target.weight.shape[0], target.weight[0].numel()):
            raise ValueError(f"Projected weight dimensions do not match layer {name!r}")
        target.weight.lerp_(weight.reshape(target.weight.shape).to(target.weight), alpha)
        if bias is not None:
            target.bias.lerp_(bias.to(target.bias), alpha)
    return result


@torch.no_grad()
def ot_prune_dispatch(
    W_cluster: nn.Module,
    W_hist: nn.Module | None,
    rho: float,
    T_cached: PlanCache | None = None,
    alpha: float = 0.5,
) -> tuple[nn.Module, PlanCache, float]:
    """Project cluster weights into the client's shape and blend with its history.

    A cold client uses a server-built model at pruning rate rho as its initial
    shape. A continuing client's history determines its current channel counts.
    """
    if not 0.0 <= rho < 1.0:
        raise ValueError("rho must be in [0, 1)")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if W_hist is None:
        from clusflot.models.prunable_models import build_submodel

        W_hist = build_submodel(W_cluster, rho)
    cache, distance = _transport(W_cluster, W_hist, T_cached)
    aligned = _project_model(W_cluster, W_hist, cache, downlink=True, alpha=alpha)
    return aligned, cache, distance


@torch.no_grad()
def ot_align_upload(
    W_local: nn.Module, W_cluster: nn.Module, T_cached: PlanCache | None = None
) -> tuple[nn.Module, PlanCache, float]:
    """Lift a client upload and score its hidden OT costs and classifier residual equally."""
    cache, distance = _transport(W_cluster, W_local, T_cached)
    aligned = _project_model(W_cluster, W_local, cache, downlink=False, alpha=1.0)
    return aligned, cache, distance
