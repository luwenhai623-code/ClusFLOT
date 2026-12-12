"""UCI HAR inertial windows and a compact 1-D CNN for the Day 1 smoke check."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


CHANNELS = (
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
)
WINDOW_LENGTH = 128
NUM_CLASSES = 6
RELEASE_NAME = "UCI HAR Dataset"


@contextmanager
def _open_release(path: Path):
    if path.is_dir():
        root = path if (path / "train").is_dir() else path / RELEASE_NAME
        yield lambda name: (root / name).open("rb")
        return

    with ZipFile(path) as archive:
        inner_zip = f"{RELEASE_NAME}.zip"
        if inner_zip in archive.namelist():
            with BytesIO(archive.read(inner_zip)) as buffer, ZipFile(buffer) as release:
                yield lambda name: release.open(f"{RELEASE_NAME}/{name}")
        else:
            yield lambda name: archive.open(f"{RELEASE_NAME}/{name}")


class UCIHARDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Load the nine preprocessed signals and retain participant IDs in release order."""

    def __init__(self, archive: str | Path, split: str) -> None:
        if split not in {"train", "test"}:
            raise ValueError(f"Expected split 'train' or 'test', got {split!r}")

        channels = []
        with _open_release(Path(archive)) as open_file:
            for channel in CHANNELS:
                name = f"{split}/Inertial Signals/{channel}_{split}.txt"
                with open_file(name) as stream:
                    channels.append(np.loadtxt(stream, dtype=np.float32, ndmin=2))
            with open_file(f"{split}/y_{split}.txt") as stream:
                labels = np.loadtxt(stream, dtype=np.int64, ndmin=1)
            with open_file(f"{split}/subject_{split}.txt") as stream:
                subjects = np.loadtxt(stream, dtype=np.int64, ndmin=1)

        expected_shape = (labels.size, WINDOW_LENGTH)
        if subjects.shape != labels.shape or any(c.shape != expected_shape for c in channels):
            raise ValueError(f"Inconsistent UCI HAR windows, labels, or subject IDs for {split}")
        if not ((1 <= labels) & (labels <= NUM_CLASSES)).all():
            raise ValueError(f"UCI HAR activity labels must be in 1–{NUM_CLASSES}")

        self.signals = torch.from_numpy(np.stack(channels, axis=1))
        self.targets = torch.from_numpy(labels - 1)
        self.subject_ids = torch.from_numpy(subjects)

    def __len__(self) -> int:
        return self.targets.numel()

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.signals[index], self.targets[index]


class HARCNN(nn.Module):
    """Classify six activities from a 9×128 inertial window."""

    def __init__(self, width: int = 32) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(len(CHANNELS), width, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(width, 2 * width, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(2 * width, NUM_CLASSES)

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(windows).flatten(1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/uci-har.zip"))
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()

    seed = 0
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA smoke check requested but torch.cuda.is_available() is false")
    device = torch.device(args.device)

    train = UCIHARDataset(args.archive, "train")
    test = UCIHARDataset(args.archive, "test")
    train_subjects = set(train.subject_ids.tolist())
    test_subjects = set(test.subject_ids.tolist())
    if (len(train), len(test)) != (7352, 2947):
        raise RuntimeError("Unexpected UCI HAR sample counts")
    if (len(train_subjects), len(test_subjects)) != (21, 9) or train_subjects & test_subjects:
        raise RuntimeError("Expected UCI HAR's official disjoint participant split")

    loader = DataLoader(
        train, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(seed)
    )
    windows, targets = next(iter(loader))
    model = HARCNN().to(device)
    logits = model(windows.to(device))
    loss = nn.functional.cross_entropy(logits, targets.to(device))
    loss.backward()

    expected_logits = (len(windows), NUM_CLASSES)
    if logits.shape != expected_logits or not torch.isfinite(logits).all():
        raise RuntimeError("Invalid HARCNN forward pass")
    if not torch.isfinite(loss):
        raise RuntimeError("HARCNN loss is not finite")
    gradients = [parameter.grad for parameter in model.parameters()]
    if any(gradient is None or not torch.isfinite(gradient).all() for gradient in gradients):
        raise RuntimeError("HARCNN backward pass produced missing or non-finite gradients")
    gradient_norm = torch.linalg.vector_norm(torch.cat([g.flatten() for g in gradients]))
    if not torch.isfinite(gradient_norm) or gradient_norm == 0:
        raise RuntimeError("Expected a finite, nonzero HARCNN gradient norm")

    archive_sha256 = None
    if args.archive.is_file():
        with args.archive.open("rb") as stream:
            archive_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {
        "archive": str(args.archive),
        "archive_sha256": archive_sha256,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else device.type,
        "torch_version": str(torch.__version__),
        "seed": seed,
        "channels": CHANNELS,
        "train_shape": tuple(train.signals.shape),
        "test_shape": tuple(test.signals.shape),
        "train_subjects": sorted(train_subjects),
        "test_subjects": sorted(test_subjects),
        "input_batch_shape": tuple(windows.shape),
        "logits_shape": tuple(logits.shape),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "loss": loss.item(),
        "gradient_l2": gradient_norm.item(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
