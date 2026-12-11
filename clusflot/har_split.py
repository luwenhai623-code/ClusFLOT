"""Participant-local 80/20 splits of all official UCI HAR windows.

This randomized split measures personalization for participating subjects.
Adjacent 50%-overlapping windows can cross the partition. Use a grouped or
gap-separated temporal split before treating this as an independent test.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import operator
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from clusflot.har import NUM_CLASSES, UCIHARDataset


PROTOCOL = "uci-har-participant-stratified-80-20-v1"
POOL_ORDER = "official train rows, then official test rows, both in release order"

Arrays = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class HARClientData:
    train: Arrays
    test: Arrays

    def arrays(self, split: str, label_offset: int = 0) -> Arrays:
        if split not in {"train", "test"}:
            raise ValueError(f"Expected split 'train' or 'test', got {split!r}")
        label_offset = operator.index(label_offset)
        if not 0 <= label_offset < NUM_CLASSES:
            raise ValueError(f"Expected label offset between 0 and {NUM_CLASSES - 1}")
        windows, labels = self.train if split == "train" else self.test
        if label_offset == 0:
            return windows, labels
        return windows, (labels + label_offset).remainder(NUM_CLASSES)


def _canonical_hash(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _pool_hash(windows: torch.Tensor, labels: torch.Tensor, subjects: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for tensor, dtype in ((windows, "<f4"), (labels, "<i8"), (subjects, "<i8")):
        array = np.ascontiguousarray(tensor.numpy(), dtype=dtype)
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _partition_subject(
    rows: np.ndarray, labels: np.ndarray, seed: int, subject_id: int
) -> dict[str, list[int]]:
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, subject_id])))
    grouped = [rows[labels[rows] == activity] for activity in range(NUM_CLASSES)]
    counts = np.array([len(group) for group in grouped])
    test_size = len(rows) - (4 * len(rows) // 5)
    quotas, remainders = np.divmod(counts * test_size, len(rows))
    unallocated = test_size - int(quotas.sum())
    priority = np.argsort(-remainders, kind="stable")
    quotas[priority[:unallocated]] += 1

    train_indices = []
    test_indices = []
    for group, quota in zip(grouped, quotas):
        group = rng.permutation(group)
        test_indices.extend(group[:quota].tolist())
        train_indices.extend(group[quota:].tolist())
    return {"train_indices": sorted(train_indices), "test_indices": sorted(test_indices)}


def _write_manifest(path: Path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", suffix=".tmp", dir=path.parent, encoding="utf-8", delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(manifest, stream, indent=2)
            stream.write("\n")
        # Publish only if no other process has already saved this split path.
        path.hardlink_to(temporary)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _validated_indices(
    manifest: dict, *, seed: int, pool_hash: str, subjects: np.ndarray
) -> dict[str, dict[str, list[int]]]:
    if (
        manifest.get("protocol") != PROTOCOL
        or manifest.get("seed") != seed
        or manifest.get("pool_sha256") != pool_hash
        or manifest.get("num_windows") != len(subjects)
    ):
        raise ValueError("Split manifest protocol, seed, or window pool does not match this run")
    partitions = manifest["clients"]
    subject_ids = [int(subject) for subject in np.unique(subjects)]
    if set(partitions) != {str(subject) for subject in subject_ids}:
        raise ValueError("Split manifest must contain each UCI HAR participant once")
    if _canonical_hash(partitions) != manifest["split_sha256"]:
        raise ValueError("Split manifest indices failed their SHA-256 check")

    for subject_id in subject_ids:
        participant = partitions[str(subject_id)]
        train = participant["train_indices"]
        test = participant["test_indices"]
        rows = np.flatnonzero(subjects == subject_id).tolist()
        if len(test) != len(rows) - 4 * len(rows) // 5 or sorted(train + test) != rows:
            raise ValueError(f"Invalid or overlapping indices for participant {subject_id}")
    return partitions


def load_har_clients(
    archive: str | Path, *, seed: int = 0, manifest_path: str | Path | None = None
) -> dict[int, HARClientData]:
    """Build one client per participant and save or reuse its exact split indices."""
    source = Path(archive)
    official_train = UCIHARDataset(source, "train")
    official_test = UCIHARDataset(source, "test")
    if (len(official_train), len(official_test)) != (7352, 2947):
        raise ValueError("Expected the complete UCI HAR release with its official row counts")
    windows = torch.cat((official_train.signals, official_test.signals))
    labels = torch.cat((official_train.targets, official_test.targets))
    subjects = torch.cat((official_train.subject_ids, official_test.subject_ids))
    rows_by_subject = subjects.numpy()
    labels_by_row = labels.numpy()
    subject_ids = np.unique(rows_by_subject).tolist()
    if subject_ids != list(range(1, 31)):
        raise ValueError("Expected the original 30 UCI HAR participants")

    def make_manifest() -> dict:
        partitions = {
            str(subject_id): _partition_subject(
                np.flatnonzero(rows_by_subject == subject_id), labels_by_row, seed, subject_id
            )
            for subject_id in subject_ids
        }
        archive_hash = None
        if source.is_file():
            with source.open("rb") as stream:
                archive_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        return {
            "protocol": PROTOCOL,
            "seed": seed,
            "pool_order": POOL_ORDER,
            "num_windows": len(windows),
            "archive_sha256": archive_hash,
            "pool_sha256": pool_hash,
            "split_sha256": _canonical_hash(partitions),
            "clients": partitions,
        }

    pool_hash = _pool_hash(windows, labels, subjects)
    if manifest_path is None:
        manifest = make_manifest()
    else:
        path = Path(manifest_path)
        if not path.exists():
            try:
                _write_manifest(path, make_manifest())
            except FileExistsError:
                pass
        with path.open(encoding="utf-8") as stream:
            manifest = json.load(stream)

    partitions = _validated_indices(
        manifest, seed=seed, pool_hash=pool_hash, subjects=rows_by_subject
    )
    clients = {}
    for subject_id in subject_ids:
        train = partitions[str(subject_id)]["train_indices"]
        test = partitions[str(subject_id)]["test_indices"]
        clients[subject_id] = HARClientData(
            train=(windows[train], labels[train]), test=(windows[test], labels[test])
        )
    return clients
