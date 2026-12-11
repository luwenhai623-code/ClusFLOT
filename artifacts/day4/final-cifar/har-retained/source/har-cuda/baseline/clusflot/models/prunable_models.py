"""Construct physically narrower submodels from the server's HARCNN."""

from __future__ import annotations

import torch

from clusflot.har import HARCNN


ChannelIndices = tuple[torch.Tensor, torch.Tensor]
_RETAINED_QUARTERS = {0.0: 4, 0.25: 3, 0.5: 2, 0.75: 1}


def _submodel_width(cluster_model: HARCNN, rho: float) -> int:
    if not isinstance(cluster_model, HARCNN):
        raise TypeError("Expected a HARCNN cluster model")
    if rho not in _RETAINED_QUARTERS:
        raise ValueError(f"Unsupported pruning ratio {rho!r}. Use 0, 0.25, 0.5, or 0.75.")

    full_width = cluster_model.features[0].out_channels
    width, remainder = divmod(full_width * _RETAINED_QUARTERS[rho], 4)
    if remainder or width < 1:
        raise ValueError(f"Pruning ratio {rho} requires an integer hidden width from {full_width}")
    return width


def _largest_filters(weight: torch.Tensor, count: int) -> torch.Tensor:
    # Break equal-magnitude ties by the original channel index and preserve its order.
    if weight.shape[0] == count:
        return torch.arange(count, dtype=torch.long)
    scores = weight.detach().to(device="cpu", dtype=torch.float64).abs().flatten(1).sum(1)
    return scores.argsort(descending=True, stable=True)[:count].sort().values


def select_channels(cluster_model: HARCNN, rho: float) -> ChannelIndices:
    """Return the retained source indices for both convolutions as CPU long tensors.

    Filters are ranked by L1 weight magnitude. The second convolution scores
    only the input channels retained from the first convolution.
    """
    width = _submodel_width(cluster_model, rho)
    first = _largest_filters(cluster_model.features[0].weight, width)
    second_weight = cluster_model.features[3].weight.detach()
    surviving_inputs = second_weight.index_select(1, first.to(second_weight.device))
    second = _largest_filters(surviving_inputs, 2 * width)
    return first, second


def _validated_indices(indices: torch.Tensor, count: int, capacity: int) -> torch.Tensor:
    if indices.dtype != torch.long or indices.shape != (count,):
        raise ValueError(f"Expected a one-dimensional long tensor of {count} channel indices")
    indices = indices.cpu()
    if (indices < 0).any() or (indices >= capacity).any() or indices.unique().numel() != count:
        raise ValueError(f"Expected {count} distinct channel indices in [0, {capacity})")
    return indices


@torch.no_grad()
def build_submodel(
    cluster_model: HARCNN,
    rho: float,
    *,
    channel_indices: ChannelIndices | None = None,
) -> HARCNN:
    """Copy the chosen channels into an independent, narrower HARCNN.

    Explicit ``channel_indices`` reuse an earlier selection. The model keeps
    the server model's device, dtype, input dimension, and output class order.
    """
    width = _submodel_width(cluster_model, rho)
    first_conv, second_conv = cluster_model.features[0], cluster_model.features[3]
    if channel_indices is None:
        channel_indices = select_channels(cluster_model, rho)
    first = _validated_indices(channel_indices[0], width, first_conv.out_channels)
    second = _validated_indices(channel_indices[1], 2 * width, second_conv.out_channels)
    first, second = first.to(first_conv.weight.device), second.to(second_conv.weight.device)

    # Every parameter is copied below, so skip random initialization on a real device.
    with torch.device("meta"):
        submodel = HARCNN(width=width)
    submodel.to_empty(device=first_conv.weight.device)
    submodel.to(dtype=first_conv.weight.dtype)

    submodel.features[0].weight.copy_(first_conv.weight.index_select(0, first))
    submodel.features[0].bias.copy_(first_conv.bias.index_select(0, first))
    submodel.features[3].weight.copy_(
        second_conv.weight.index_select(0, second).index_select(1, first)
    )
    submodel.features[3].bias.copy_(second_conv.bias.index_select(0, second))
    submodel.classifier.weight.copy_(cluster_model.classifier.weight.index_select(1, second))
    submodel.classifier.bias.copy_(cluster_model.classifier.bias)
    return submodel.train(cluster_model.training)
