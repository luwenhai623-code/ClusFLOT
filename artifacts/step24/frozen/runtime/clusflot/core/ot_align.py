"""Progressive channel transport for sequential, width-pruned CNNs."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from functools import cached_property

import ot
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn

from clusflot.models.prunable_models import local_batchnorm_layers, parameter_slices


_LAYER_TYPES = (nn.Conv1d, nn.Conv2d, nn.Linear)
_NORM_EPSILON = 1e-12
_MARGINAL_TOLERANCE = 1e-8


@dataclass(frozen=True)
class PlanCache:
    """Raw probability couplings, with cluster rows and client columns.

    The cache owns read-only snapshots of the raw plans, normalized maps,
    and sparse supports. Probability marginals are checked at construction.
    """

    plans: tuple[torch.Tensor, ...]
    down_maps: tuple[torch.Tensor, ...] = field(init=False, repr=False, compare=False)
    up_maps: tuple[torch.Tensor, ...] = field(init=False, repr=False, compare=False)
    supports: tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...] = field(
        init=False, repr=False, compare=False,
    )

    def __post_init__(self) -> None:
        plans, down, up, supports = [], [], [], []
        for plan in self.plans:
            if not isinstance(plan, torch.Tensor) or plan.ndim != 2 or not plan.numel():
                raise ValueError("Expected a nonempty matrix for each transport coupling")
            _validate_plan(plan, tuple(plan.shape))
            plan = plan.detach().to(torch.float64, copy=True)
            rows, columns = torch.nonzero(plan, as_tuple=True)
            plans.append(plan)
            down.append(plan * plan.shape[1])
            up.append(plan.T * plan.shape[0])
            supports.append((rows, columns, plan[rows, columns]))
        object.__setattr__(self, "plans", tuple(plans))
        object.__setattr__(self, "down_maps", tuple(down))
        object.__setattr__(self, "up_maps", tuple(up))
        object.__setattr__(self, "supports", tuple(supports))

    @cached_property
    def _fp32_geometry(self):
        return (
            tuple(matrix.float() for matrix in self.down_maps),
            tuple(matrix.float() for matrix in self.up_maps),
            tuple((rows, columns, masses.float()) for rows, columns, masses in self.supports),
        )

    def geometry(self, dtype: torch.dtype):
        if dtype is torch.float32:
            return self._fp32_geometry
        return self.down_maps, self.up_maps, self.supports

    @cached_property
    def selected(self) -> tuple[torch.Tensor, ...]:
        """Select distinct cluster channels maximizing transport mass, in client order."""
        layers = []
        for plan in self.plans:
            if plan.shape[0] < plan.shape[1]:
                raise ValueError("Injective projection requires at least as many cluster channels as client channels")
            rows, columns = linear_sum_assignment(-plan.numpy())
            selection = torch.empty(plan.shape[1], dtype=torch.long)
            selection[torch.from_numpy(columns)] = torch.from_numpy(rows)
            layers.append(selection)
        return tuple(layers)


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
        layer_parameter_ids.update(
            id(parameter) for layer in local_batchnorm_layers(model) for parameter in layer.parameters()
        )
        if any(id(parameter) not in layer_parameter_ids for parameter in model.parameters()):
            raise ValueError("Expected only Conv/Linear and registered local BatchNorm parameters")
    return pairs


def _arithmetic_dtype(layers: list) -> torch.dtype:
    return torch.float32 if any(isinstance(cluster, nn.Conv2d) for _, cluster, _ in layers) else torch.float64


def _cpu_weight(weight: torch.Tensor, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    return weight.detach().to(device="cpu", dtype=dtype)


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
    solver_cost = cost.to(dtype=torch.float64).contiguous()
    return torch.from_numpy(ot.emd(source_mass.numpy(), target_mass.numpy(), solver_cost.numpy()))


def _pairwise_cost(source: torch.Tensor, target: torch.Tensor, *, wide: bool) -> torch.Tensor:
    mode = "use_mm_for_euclid_dist_if_necessary" if wide else "donot_use_mm_for_euclid_dist"
    return torch.cdist(source, target, compute_mode=mode)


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


def _check_cache_layers(layers: list, cache: PlanCache) -> None:
    if len(cache.plans) != len(layers) - 1:
        raise ValueError("Cached transport plan count does not match the number of hidden layers")
    for (_, cluster, client), plan in zip(layers[:-1], cache.plans, strict=True):
        shape = (cluster.weight.shape[0], client.weight.shape[0])
        if plan.shape != shape:
            raise ValueError(f"Expected a transport coupling of shape {shape}")


def _transport(layers: list, cache: PlanCache | None) -> tuple[PlanCache, float]:
    *hidden_layers, (_, cluster_classifier, client_classifier) = layers
    dtype = _arithmetic_dtype(layers)
    if cache is not None:
        _check_cache_layers(layers, cache)
        down_maps, _, supports = cache.geometry(dtype)

    plans = []
    distances = []
    input_map = None
    for index, (_, cluster_layer, client_layer) in enumerate(hidden_layers):
        cluster_weight = _cpu_weight(cluster_layer.weight, dtype)
        cluster_rows = _project_inputs(cluster_weight, input_map)
        client_rows = _cpu_weight(client_layer.weight, dtype).flatten(1)
        if cluster_rows.shape[1] != client_rows.shape[1]:
            raise ValueError("Aligned cluster filters and client filters have different dimensions")
        scale = torch.linalg.vector_norm(cluster_weight).clamp_min(_NORM_EPSILON)
        shape = (len(cluster_rows), len(client_rows))
        if cache is None:
            costs = _pairwise_cost(cluster_rows, client_rows, wide=isinstance(cluster_layer, nn.Conv2d))
            plan = _solve(costs)
            work_plan = plan.to(dtype)
            distance = (work_plan * costs).sum()
            plans.append(plan)
            input_map = work_plan * shape[1]
        else:
            row_indices, col_indices, masses = supports[index]
            paired_rows = cluster_rows[row_indices] - client_rows[col_indices]
            distance = (masses * torch.linalg.vector_norm(paired_rows, dim=1)).sum()
            input_map = down_maps[index]
        distances.append(float(distance / scale))

    cluster_head = _cpu_weight(cluster_classifier.weight, dtype)
    projected_head = _project_inputs(cluster_head, input_map)
    client_head = _cpu_weight(client_classifier.weight, dtype)
    if projected_head.shape != client_head.shape:
        raise ValueError("Aligned cluster classifier and client classifier have different dimensions")
    # Rows already identify the same classes. Only hidden input channels need alignment.
    head_scale = torch.linalg.vector_norm(cluster_head).clamp_min(_NORM_EPSILON)
    head_residual = float(torch.linalg.vector_norm(projected_head - client_head) / head_scale)
    hidden_cost = sum(distances) / len(distances)
    return (PlanCache(tuple(plans)) if cache is None else cache), (hidden_cost + head_residual) / 2


def _project_layer(source, maps, index: int, dtype: torch.dtype):
    input_map = maps[index - 1] if index else None
    weight = _project_inputs(_cpu_weight(source.weight, dtype), input_map)
    bias = _cpu_weight(source.bias, dtype) if source.bias is not None else None
    if index < len(maps):
        output_map = maps[index].T
        weight = output_map @ weight
        if bias is not None:
            bias = output_map @ bias
    return weight, bias


def _projected_uplink_delta(
    aligned_upload: nn.Module, client_anchor: nn.Module, cache: PlanCache,
    *, sparse: bool = False, layer_indices: tuple[int, ...] | None = None,
    compact: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Subtract the lifted anchor, optionally returning only supplied coordinates.

    Compact sparse vectors follow the cache's client channel order. Zero-valued
    supplied parameters remain included; coverage never depends on value.
    """
    layers = _paired_layers(aligned_upload, client_anchor)
    if not sparse or cache.plans:
        _check_cache_layers(layers, cache)
    indices = tuple(range(len(layers) - 2, len(layers))) if layer_indices is None else layer_indices
    if not indices or len(set(indices)) != len(indices) or any(i < 0 or i >= len(layers) for i in indices):
        raise ValueError("Expected distinct valid projection layer indices")
    if compact and not sparse:
        raise ValueError("Compact projection requires sparse coordinates")
    if sparse:
        positions = parameter_slices(aligned_upload, cache.selected)
        result = []
        for index in indices:
            name, upload, anchor = layers[index]
            parts = []
            for parameter in ("weight", "bias"):
                current = getattr(upload, parameter)
                if current is None:
                    continue
                current = current.detach()
                anchor_value = getattr(anchor, parameter).detach().to(current)
                selection = positions[f"{name}.{parameter}"]
                observed = current[selection] - anchor_value
                if compact:
                    delta = observed
                else:
                    delta = torch.zeros_like(current)
                    delta[selection] = observed
                parts.append(delta.flatten())
            result.append(torch.cat(parts))
        return tuple(result)

    dtype = _arithmetic_dtype(layers)
    _, maps, _ = cache.geometry(dtype)
    result = []
    for index in indices:
        _, upload, anchor = layers[index]
        weight, bias = _project_layer(anchor, maps, index, dtype)
        target_weight = upload.weight.detach().flatten(1)
        if target_weight.shape != weight.shape:
            raise ValueError("Projected anchor weight dimensions do not match the aligned upload")
        parts = [(target_weight - weight.to(target_weight)).flatten()]
        if bias is not None:
            target_bias = upload.bias.detach()
            parts.append(target_bias - bias.to(target_bias))
        result.append(torch.cat(parts))
    return tuple(result)


def _project_model(
    cluster: nn.Module,
    client: nn.Module,
    cache: PlanCache,
    *,
    downlink: bool,
    alpha: float,
    layers: list | None = None,
    hard_downlink: bool = False,
) -> nn.Module:
    if layers is None:
        layers = _paired_layers(cluster, client)
        _check_cache_layers(layers, cache)
    result = deepcopy(client if downlink else cluster)
    selected = cache.selected if downlink and hard_downlink else None
    dtype = _arithmetic_dtype(layers)
    maps = None if selected is not None else cache.geometry(dtype)[0 if downlink else 1]
    for index, (name, cluster_layer, client_layer) in enumerate(layers):
        source = cluster_layer if downlink else client_layer
        target = result.get_submodule(name)
        if selected is not None:
            weight = source.weight.detach()
            bias = source.bias.detach() if source.bias is not None else None
            if index:
                in_channels = cache.plans[index - 1].shape[0]
                if weight.shape[1] % in_channels != 0:
                    raise ValueError("Transport plan does not match the layer's input channel dimensions")
                weight = weight.reshape(weight.shape[0], in_channels, -1)
                weight = weight.index_select(1, selected[index - 1].to(weight.device))
            if index < len(selected):
                channels = selected[index].to(weight.device)
                weight = weight.index_select(0, channels)
                if bias is not None:
                    bias = bias.index_select(0, channels)
            weight = weight.flatten(1)
        else:
            weight, bias = _project_layer(source, maps, index, dtype)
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
    layers = _paired_layers(W_cluster, W_hist)
    cache, distance = _transport(layers, T_cached)
    aligned = _project_model(W_cluster, W_hist, cache, downlink=True, alpha=alpha, layers=layers)
    return aligned, cache, distance


@torch.no_grad()
def ot_align_upload(
    W_local: nn.Module, W_cluster: nn.Module, T_cached: PlanCache | None = None,
    *, sparse: bool = False,
) -> tuple[nn.Module, PlanCache, float]:
    """Align an upload while preserving unobserved reference weights with sparse lifting."""
    layers = _paired_layers(W_cluster, W_local)
    cache, distance = _transport(layers, T_cached)
    if sparse:
        aligned = deepcopy(W_cluster)
        reference_state = aligned.state_dict()
        local_state = W_local.state_dict()
        for name, selection in parameter_slices(aligned, cache.selected).items():
            value = reference_state[name]
            value[selection] = local_state[name].to(value)
    else:
        aligned = _project_model(W_cluster, W_local, cache, downlink=False, alpha=1.0, layers=layers)
    return aligned, cache, distance
