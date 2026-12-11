"""Width-scaled HAR and CIFAR-10 CNNs with position-preserving channel maps."""

from __future__ import annotations

from typing import TypeVar

import torch
from torch import nn

from clusflot.har import HARCNN


CIFAR10_IMAGE_SIZE = 32
ChannelIndices = tuple[torch.Tensor, ...]
_RETAINED_QUARTERS = {0.0: 4, 0.25: 3, 0.5: 2, 0.75: 1}


class CIFAR10CNN(nn.Module):
    """Classify CIFAR-10 images with four width-scaled convolutional blocks."""

    def __init__(self, width: int = 32) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, width, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(width, 2 * width, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(2 * width, 4 * width, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(4 * width, 8 * width, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(8 * width, 10)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images).flatten(1))


PrunableCNN = HARCNN | CIFAR10CNN
_Model = TypeVar("_Model", bound=PrunableCNN)


def convolution_layers(model: PrunableCNN) -> tuple[tuple[str, nn.Conv1d | nn.Conv2d], ...]:
    """Return hidden convolutions in order alongside their state-dictionary prefixes."""
    if not isinstance(model, (HARCNN, CIFAR10CNN)):
        raise TypeError("Expected a HARCNN or CIFAR10CNN model")
    return tuple(
        (f"features.{index}", layer)
        for index, layer in model.features.named_children()
        if isinstance(layer, (nn.Conv1d, nn.Conv2d))
    )


def channel_widths(model: PrunableCNN) -> tuple[int, ...]:
    return tuple(layer.out_channels for _, layer in convolution_layers(model))


def retained_channel_widths(model: PrunableCNN, rho: float) -> tuple[int, ...]:
    if rho not in _RETAINED_QUARTERS:
        raise ValueError(f"Unsupported pruning ratio {rho!r}. Use 0, 0.25, 0.5, or 0.75.")
    retained = []
    for full_width in channel_widths(model):
        width, remainder = divmod(full_width * _RETAINED_QUARTERS[rho], 4)
        if remainder or width < 1:
            raise ValueError(f"Pruning ratio {rho} requires an integer hidden width from {full_width}")
        retained.append(width)
    return tuple(retained)


def parameter_slices(
    model: PrunableCNN, channel_indices: ChannelIndices,
) -> dict[str, tuple[torch.Tensor | slice, ...]]:
    """Map each compact tensor to its original channels, including all class rows."""
    positions = {}
    previous = None
    for (name, layer), selected in zip(convolution_layers(model), channel_indices, strict=True):
        selected = selected.to(layer.weight.device)
        positions[f"{name}.weight"] = (
            (selected,) if previous is None else (selected[:, None], previous[None, :])
        )
        positions[f"{name}.bias"] = (selected,)
        previous = selected
    positions["classifier.weight"] = (slice(None), previous)
    positions["classifier.bias"] = (slice(None),)
    return positions


def _largest_filters(weight: torch.Tensor, count: int) -> torch.Tensor:
    # Break equal-magnitude ties by the original channel index and preserve its order.
    if weight.shape[0] == count:
        return torch.arange(count, dtype=torch.long)
    scores = weight.detach().to(device="cpu", dtype=torch.float64).abs().flatten(1).sum(1)
    return scores.argsort(descending=True, stable=True)[:count].sort().values


def select_channels(model: PrunableCNN, rho: float) -> ChannelIndices:
    """Select filters by L1 magnitude on the input channels retained so far."""
    indices = []
    for (_, layer), count in zip(convolution_layers(model), retained_channel_widths(model, rho), strict=True):
        weight = layer.weight.detach()
        if indices:
            weight = weight.index_select(1, indices[-1].to(weight.device))
        indices.append(_largest_filters(weight, count))
    return tuple(indices)


def _validated_indices(indices: torch.Tensor, count: int, capacity: int) -> torch.Tensor:
    if indices.dtype != torch.long or indices.shape != (count,):
        raise ValueError(f"Expected a one-dimensional long tensor of {count} channel indices")
    indices = indices.cpu()
    if (indices < 0).any() or (indices >= capacity).any() or indices.unique().numel() != count:
        raise ValueError(f"Expected {count} distinct channel indices in [0, {capacity})")
    return indices


@torch.no_grad()
def build_submodel(
    cluster_model: _Model,
    rho: float,
    *,
    channel_indices: ChannelIndices | None = None,
) -> _Model:
    """Copy the chosen channels into an independent model of the same architecture."""
    widths = retained_channel_widths(cluster_model, rho)
    if channel_indices is None:
        channel_indices = select_channels(cluster_model, rho)
    if len(channel_indices) != len(widths):
        raise ValueError(f"Expected indices for {len(widths)} hidden layers")
    indices = tuple(
        _validated_indices(selected, count, capacity)
        for selected, count, capacity in zip(channel_indices, widths, channel_widths(cluster_model), strict=True)
    )

    # Every parameter is copied below, so skip random initialization on a real device.
    first_parameter = next(cluster_model.parameters())
    with torch.device("meta"):
        submodel = type(cluster_model)(width=widths[0])
    submodel.to_empty(device=first_parameter.device)
    submodel.to(dtype=first_parameter.dtype)
    source = cluster_model.state_dict()
    positions = parameter_slices(cluster_model, indices)
    for name, target in submodel.state_dict().items():
        target.copy_(source[name][positions[name]])
    return submodel.train(cluster_model.training)
