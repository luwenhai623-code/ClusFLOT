"""Client-local optimization and evaluation for a downloaded submodel."""

from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
import math

import torch
from torch import nn
from torch.utils.data import DataLoader, RandomSampler, TensorDataset

from clusflot.har_split import Arrays
from clusflot.models.prunable_models import local_batchnorm_layers


SGD_MOMENTUM = 0.9
SGD_WEIGHT_DECAY = 5e-4


def _loader(
    arrays: Arrays, batch_size: int, seed: int | None = None,
    shuffle_generator: torch.Generator | None = None,
    *, tensor_device: torch.device | None = None,
) -> DataLoader | _TensorBatches:
    windows = torch.as_tensor(arrays[0], dtype=torch.float32, device=tensor_device)
    targets = torch.as_tensor(arrays[1], dtype=torch.long, device=tensor_device)
    if len(windows) == 0 or targets.shape != (len(windows),):
        raise ValueError("Expected nonempty client windows and one target per window")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    generator = shuffle_generator
    if generator is None and seed is not None:
        generator = torch.Generator().manual_seed(seed)
    if tensor_device is not None:
        return _TensorBatches(windows.contiguous(memory_format=torch.channels_last), targets,
                              batch_size, generator)
    return DataLoader(
        TensorDataset(windows, targets),
        batch_size=batch_size,
        shuffle=generator is not None,
        generator=generator,
    )


class _TensorBatches:
    """Index a client's GPU arrays once per epoch, with the DataLoader shuffle order."""

    def __init__(self, windows: torch.Tensor, targets: torch.Tensor, batch_size: int,
                 generator: torch.Generator | None) -> None:
        self.dataset = TensorDataset(windows, targets)
        self.batch_size = batch_size
        self.generator = generator

    def __len__(self) -> int:
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        windows, targets = self.dataset.tensors
        if self.generator is not None:
            # DataLoader draws one base seed before iterating its sampler.
            torch.empty((), dtype=torch.int64).random_(generator=self.generator)
            order = list(RandomSampler(self.dataset, generator=self.generator))
            indices = torch.tensor(order, dtype=torch.long, device=targets.device)
            windows = windows.index_select(0, indices).contiguous(memory_format=torch.channels_last)
            targets = targets.index_select(0, indices)
        for start in range(0, len(targets), self.batch_size):
            yield windows[start:start + self.batch_size], targets[start:start + self.batch_size]


def _vision_device(requested: bool, device: str | torch.device) -> torch.device | None:
    device = torch.device(device)
    return device if requested and device.type == "cuda" else None


def train_client(
    model: nn.Module,
    train_arrays: Arrays,
    device: str | torch.device,
    rho: float,
    migration_age: int,
    *,
    local_epochs: int = 1,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 0,
    sar_lambda: float = 1.0,
    optimizer: str = "adam",
    shuffle_generator: torch.Generator | None = None,
    vision_fast_path: bool = False,
    conv1_gradient_prefix: int | None = None,
) -> tuple[nn.Module, dict]:
    """Train a copy and return it on CPU, preserving the downloaded anchor model."""
    if not 0.0 <= rho <= 1.0:
        raise ValueError("rho must be in [0, 1]")
    if migration_age < 0:
        raise ValueError("migration_age must be nonnegative")
    if not math.isfinite(sar_lambda) or sar_lambda < 0.0:
        raise ValueError("sar_lambda must be finite and nonnegative")
    if local_epochs < 1 or not math.isfinite(lr) or lr <= 0.0:
        raise ValueError("local_epochs and lr must be positive")
    optimizer_types = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}
    if optimizer not in optimizer_types:
        raise ValueError(f"Unknown client optimizer {optimizer!r}")

    gamma_mig = min(1.0, migration_age / 3.0)
    sar_weight = sar_lambda * gamma_mig * rho
    tensor_device = _vision_device(vision_fast_path, device)
    batches = _loader(train_arrays, batch_size, seed, shuffle_generator, tensor_device=tensor_device)
    local_model = deepcopy(model).to(device).train()
    if tensor_device is not None:
        local_model.to(memory_format=torch.channels_last)
    monitored_conv = None
    if conv1_gradient_prefix is not None:
        monitored_conv = next(layer for layer in local_model.modules() if isinstance(layer, (nn.Conv1d, nn.Conv2d)))
        if not 1 <= conv1_gradient_prefix <= monitored_conv.out_channels:
            raise ValueError("Gradient prefix must fit the first convolution")
    gradient_totals = torch.zeros(3, dtype=torch.float64, device=device)
    gradient_steps = 0
    weights = tuple(parameter for parameter in local_model.parameters() if parameter.requires_grad)
    private_ids = {id(parameter) for layer in local_batchnorm_layers(local_model)
                   for parameter in layer.parameters()}
    regularized = tuple(parameter for parameter in weights if id(parameter) not in private_ids)
    anchors = tuple(parameter.detach().clone() for parameter in regularized) if sar_weight else ()
    if optimizer == "sgd":
        options = {"momentum": SGD_MOMENTUM, "weight_decay": SGD_WEIGHT_DECAY}
    else:
        options = {"fused": True} if tensor_device is not None else {}
    stepper = optimizer_types[optimizer](weights, lr=lr, **options)
    forward = torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False) if tensor_device else nullcontext()

    totals = torch.zeros(2, device=device)
    samples = len(batches.dataset)
    for _ in range(local_epochs):
        for windows, targets in batches:
            stepper.zero_grad(set_to_none=True)
            with forward:
                logits = local_model(windows.to(device))
                ce_loss = nn.functional.cross_entropy(logits, targets.to(device))
            sar_loss = ce_loss.new_zeros(())
            if anchors:
                squared_distance = sum(
                    (parameter - anchor).square().sum()
                    for parameter, anchor in zip(regularized, anchors, strict=True)
                )
                sar_loss = sar_weight * squared_distance
            (ce_loss + sar_loss).backward()
            if monitored_conv is not None:
                gradients = [monitored_conv.weight.grad[:conv1_gradient_prefix].flatten()]
                if monitored_conv.bias is not None:
                    gradients.append(monitored_conv.bias.grad[:conv1_gradient_prefix].flatten())
                grad_l2 = torch.linalg.vector_norm(torch.cat(gradients).to(torch.float64))
                if gradient_steps == 0:
                    gradient_totals[0].copy_(grad_l2)
                gradient_totals[1] += grad_l2
                gradient_totals[2] += grad_l2.square()
                gradient_steps += 1
            stepper.step()
            totals += torch.stack((ce_loss.detach(), sar_loss.detach())) * len(windows)

    examples_seen = samples * local_epochs
    ce_average, sar_average = (totals.cpu() / examples_seen).tolist()
    if not math.isfinite(ce_average + sar_average):
        raise RuntimeError("Client training produced a non-finite loss")
    local_model.zero_grad(set_to_none=True)
    metrics = {
        "loss": ce_average + sar_average,
        "ce_loss": ce_average,
        "sar_loss": sar_average,
        "sar_weight": sar_weight,
        "gamma_mig": gamma_mig,
        "rho": rho,
        "migration_age": migration_age,
        "samples": samples,
        "examples_seen": examples_seen,
        "steps": len(batches) * local_epochs,
    }
    if monitored_conv is not None:
        first, total_l2, total_squared = gradient_totals.cpu().tolist()
        elements = monitored_conv.weight[:conv1_gradient_prefix].numel()
        if monitored_conv.bias is not None:
            elements += conv1_gradient_prefix
        metrics["conv1_gradients"] = {
            "prefix_channels": conv1_gradient_prefix, "parameter_elements": elements,
            "first_step_l2": first, "mean_step_l2": total_l2 / gradient_steps,
            "rms_step_l2": math.sqrt(total_squared / gradient_steps), "steps": gradient_steps,
            "scope": "loss_gradient_before_optimizer_step", "first_step_ce_equivalent": True,
        }
    return local_model.cpu(), metrics


def evaluate_client(
    model: nn.Module,
    test_arrays: Arrays,
    device: str | torch.device,
    *,
    batch_size: int = 128,
    vision_fast_path: bool = False,
) -> dict[str, float | int]:
    """Evaluate a copy so the supplied model retains its device and training mode."""
    tensor_device = _vision_device(vision_fast_path, device)
    batches = _loader(test_arrays, batch_size, tensor_device=tensor_device)
    inference_model = deepcopy(model).to(device).eval()
    if tensor_device is not None:
        inference_model.to(memory_format=torch.channels_last)
    total_loss = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.long, device=device)
    forward = torch.autocast("cuda", dtype=torch.bfloat16) if tensor_device else nullcontext()
    with torch.inference_mode(), forward:
        for windows, targets in batches:
            targets = targets.to(device)
            logits = inference_model(windows.to(device))
            total_loss += nn.functional.cross_entropy(logits, targets, reduction="sum")
            correct += (logits.argmax(dim=1) == targets).sum()
    samples = len(batches.dataset)
    correct_count = int(correct.item())
    loss = total_loss.item() / samples
    if not math.isfinite(loss):
        raise RuntimeError("Client evaluation produced a non-finite loss")
    return {"accuracy": correct_count / samples, "correct": correct_count, "samples": samples, "loss": loss}
