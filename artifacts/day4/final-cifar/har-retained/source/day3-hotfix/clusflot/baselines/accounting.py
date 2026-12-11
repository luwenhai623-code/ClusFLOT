"""Logical model payload and analytical HARCNN training work."""

from torch import nn

from clusflot.har import HARCNN, WINDOW_LENGTH


def model_payload_bytes(model: nn.Module) -> int:
    """Count raw tensor payload, excluding transport and serialization overhead."""
    return sum(value.numel() * value.element_size() for value in model.state_dict().values())


def model_params(model: nn.Module) -> int:
    return sum(value.numel() for value in model.parameters())


def conv_linear_training_flops(model: HARCNN) -> int:
    """Count Conv/Linear multiply-add FLOPs per training example.

    Two FLOPs per multiply-add, with forward and weight-gradient work for all
    three layers and input-gradient work where the input requires gradients.
    Counts nominal padded convolution and excludes bias, pooling, activations,
    loss, SAR, optimizer, mask selection, and evaluation.
    """
    first, pool, second = model.features[0], model.features[2], model.features[3]

    def conv_output_length(layer: nn.Conv1d, size: int) -> int:
        field = (layer.kernel_size[0] - 1) * layer.dilation[0] + 1
        return (size + 2 * layer.padding[0] - field) // layer.stride[0] + 1

    first_length = conv_output_length(first, WINDOW_LENGTH)
    pooled_length = (first_length - pool.kernel_size) // pool.stride + 1
    second_length = conv_output_length(second, pooled_length)
    return (4 * first_length * first.weight.numel()
            + 6 * second_length * second.weight.numel()
            + 6 * model.classifier.weight.numel())
