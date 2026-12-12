"""Coordinate-matched ablation. All tensors use compact, fixed leading channels."""
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class PrefixCoordinates:
    selected: tuple
    plans: tuple = ()  # No EMD calls.


def convs(model):
    return [m for m in model.modules() if isinstance(m, (nn.Conv1d, nn.Conv2d))]


def indices(reference, rho):
    return tuple(torch.arange(int(m.out_channels * (1 - rho))) for m in convs(reference))


def leading(tensor):
    return tuple(slice(0, size) for size in tensor.shape)


def project(reference, local, cache, *, downlink, alpha, **kwargs):
    result = deepcopy(local if downlink else reference)
    for name, value in result.state_dict().items():
        compact = local.state_dict()[name]
        pos = leading(compact)
        if downlink:
            value.copy_(reference.state_dict()[name][pos]).mul_(alpha).add_(compact, alpha=1-alpha)
        else:
            value.zero_()
            value[pos].copy_(compact)
    return result


def align(local, reference, cache=None, **kwargs):
    cache = cache or PrefixCoordinates(tuple(torch.arange(m.out_channels) for m in convs(local)))
    aligned = project(reference, local, cache, downlink=False, alpha=1.)
    # Frozen detector's layer-normalized residual evaluated at fixed matches.
    values = []
    layers = [m for m in reference.modules() if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear))]
    small = [m for m in local.modules() if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear))]
    for i, (full, sub) in enumerate(zip(layers, small, strict=True)):
        difference = full.weight[leading(sub.weight)] - sub.weight
        residual = (difference.flatten(1).norm(dim=1).mean() if i < len(layers)-1 else difference.norm())
        values.append(float(residual / full.weight.norm().clamp_min(1e-12)))
    return aligned, cache, (sum(values[:-1]) / len(values[:-1]) + values[-1]) / 2


def aggregate(reference, uploads):
    result = deepcopy(reference)
    params = result.state_dict()
    sums = {k: torch.zeros_like(v) for k, v in params.items()}
    counts = {k: torch.zeros_like(v, dtype=torch.long) for k, v in params.items()}
    for upload in uploads:
        for name, value in upload.model.state_dict().items():
            pos = leading(value)
            sums[name][pos].add_(value, alpha=upload.samples)
            counts[name][pos] += upload.samples
    for name, value in params.items():
        seen = counts[name] > 0
        value[seen] = sums[name][seen] / counts[name][seen]
    return result
