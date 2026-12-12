"""Logical model payload and analytical Conv/Linear training work."""

from math import prod

from torch import nn

from clusflot.har import HARCNN, WINDOW_LENGTH
from clusflot.models.prunable_models import CIFAR10_IMAGE_SIZE, PrunableCNN, channel_widths, shared_model_state


def model_payload_bytes(model: nn.Module) -> int:
    """Count raw tensor payload, excluding transport and serialization overhead."""
    return sum(value.numel() * value.element_size() for value in shared_model_state(model).values())


def model_params(model: nn.Module) -> int:
    return sum(value.numel() for value in model.parameters())


def channel_mask_payload_bytes(model: PrunableCNN) -> int:
    """Count one byte-padded bitset for each convolution's retained channels."""
    return sum((width + 7) // 8 for width in channel_widths(model))


def _output_size(layer, spatial: tuple[int, ...]) -> tuple[int, ...]:
    def axes(value):
        return (value,) * len(spatial) if isinstance(value, int) else value

    return tuple(
        (size + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1
        for size, padding, dilation, kernel, stride in zip(
            spatial, axes(layer.padding), axes(layer.dilation), axes(layer.kernel_size),
            axes(layer.stride), strict=True,
        )
    )


def conv_linear_training_flops(model: PrunableCNN) -> int:
    """Count Conv/Linear multiply-add FLOPs per training example.

    Two FLOPs per multiply-add, with forward and weight-gradient work for all
    convolutional/linear layers and input-gradient work where the input
    requires gradients.
    Counts nominal padded convolution and excludes bias, pooling, activations,
    loss, SAR, optimizer, mask selection, and evaluation.
    """
    spatial = (WINDOW_LENGTH,) if isinstance(model, HARCNN) else (CIFAR10_IMAGE_SIZE,) * 2
    flops = 0
    for index, layer in enumerate(model.features):
        if isinstance(layer, (nn.Conv1d, nn.Conv2d)):
            spatial = _output_size(layer, spatial)
            flops += (4 if index == 0 else 6) * prod(spatial) * layer.weight.numel()
        elif isinstance(layer, (nn.MaxPool1d, nn.MaxPool2d)):
            spatial = _output_size(layer, spatial)
    return flops + 6 * model.classifier.weight.numel()
