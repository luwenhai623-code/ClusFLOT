"""Verified CIFAR-10 data and deterministic 30-client experiment partitions."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import file_digest, md5, sha256
from math import isfinite
import operator
from pathlib import Path
import pickle
import tarfile

import numpy as np
from numpy._core.multiarray import _reconstruct


ARCHIVE_MD5 = "c58f30108f718f92721af3b95e74349a"
CLASS_COUNT = 10
CLIENT_IDS = tuple(range(1, 31))
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
_TRAIN_BATCHES = tuple(f"cifar-10-batches-py/data_batch_{i}" for i in range(1, 6))
_TEST_BATCH = "cifar-10-batches-py/test_batch"
_BATCH_SIZE = 10_000
_IMAGE_SHAPE = (3, 32, 32)
_PIXELS = 3 * 32 * 32

CIFARArrays = tuple[np.ndarray, np.ndarray]


class _CIFARUnpickler(pickle.Unpickler):
    """Allow only the NumPy constructors needed by the verified release."""

    def find_class(self, module: str, name: str):
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name == "_reconstruct":
            return _reconstruct
        if module == "numpy" and name == "ndarray":
            return np.ndarray
        if module == "numpy" and name == "dtype":
            return np.dtype
        raise pickle.UnpicklingError(f"Unexpected CIFAR-10 pickle global {module}.{name}")


def _read_archive(path: Path) -> dict[str, CIFARArrays]:
    with path.open("rb") as stream:
        checksum = file_digest(stream, lambda: md5(usedforsecurity=False)).hexdigest()
        if checksum != ARCHIVE_MD5:
            raise ValueError(f"CIFAR-10 archive MD5 mismatch: expected {ARCHIVE_MD5}, got {checksum}")
        stream.seek(0)

        arrays = {
            split: (np.empty((length, *_IMAGE_SHAPE), dtype=np.uint8), np.empty(length, dtype=np.int64))
            for split, length in (("train", 50_000), ("test", 10_000))
        }
        locations = {name: ("train", i * _BATCH_SIZE) for i, name in enumerate(_TRAIN_BATCHES)}
        locations[_TEST_BATCH] = ("test", 0)
        seen = set()
        # Stream the six expected members from the verified descriptor without extracting files.
        with tarfile.open(fileobj=stream, mode="r|gz") as release:
            for member in release:
                if member.name not in locations:
                    continue
                if member.name in seen or not member.isreg() or member.size > 35_000_000:
                    raise ValueError(f"Invalid CIFAR-10 member {member.name!r}")
                with release.extractfile(member) as batch_stream:
                    payload = _CIFARUnpickler(batch_stream, encoding="bytes").load()
                raw = payload[b"data"]
                labels = np.asarray(payload[b"labels"], dtype=np.int64)
                if (
                    not isinstance(raw, np.ndarray)
                    or raw.dtype != np.uint8
                    or raw.shape != (_BATCH_SIZE, _PIXELS)
                    or labels.shape != (_BATCH_SIZE,)
                    or np.any((labels < 0) | (labels >= CLASS_COUNT))
                ):
                    raise ValueError(f"Invalid CIFAR-10 images or labels in {member.name!r}")
                split, start = locations[member.name]
                end = start + _BATCH_SIZE
                arrays[split][0][start:end] = raw.reshape(-1, *_IMAGE_SHAPE)
                arrays[split][1][start:end] = labels
                seen.add(member.name)
        if seen != locations.keys():
            raise ValueError("CIFAR-10 archive is missing an official image batch")
        for split, (_, labels) in arrays.items():
            expected_count = len(labels) // CLASS_COUNT
            if not np.array_equal(np.bincount(labels, minlength=CLASS_COUNT), np.full(CLASS_COUNT, expected_count)):
                raise ValueError(f"Unexpected official CIFAR-10 class totals in {split}")
        return arrays


def _class_counts(
    labels: np.ndarray, class_probabilities: np.ndarray | None, client_ids=CLIENT_IDS
) -> tuple[np.ndarray, list[dict]]:
    client_count = len(client_ids)
    class_totals = np.bincount(labels, minlength=CLASS_COUNT)
    counts = np.zeros((CLASS_COUNT, client_count), dtype=np.int64)
    next_extra = 0
    for class_id, total in enumerate(class_totals):
        if class_probabilities is None:
            quotient, extra = divmod(int(total), client_count)
            counts[class_id] = quotient
            # Rotate the remainder across classes. Total split sizes then differ by at most one.
            counts[class_id, (next_extra + np.arange(extra)) % client_count] += 1
            next_extra = (next_extra + extra) % client_count
        else:
            quota = total * class_probabilities[class_id]
            counts[class_id] = np.floor(quota).astype(np.int64)
            remaining = int(total - counts[class_id].sum())
            priority = np.argsort(-(quota - counts[class_id]), kind="stable")
            counts[class_id, priority[:remaining]] += 1

    repairs = []
    client_totals = counts.sum(axis=0)
    for empty in np.flatnonzero(client_totals == 0):
        # Move one sample from a non-singleton donor, choosing the missing client's best-supported class.
        if class_probabilities is None:
            raise ValueError("An IID CIFAR-10 partition unexpectedly produced an empty client")
        donors = counts[:, client_totals > 1]
        candidates = np.flatnonzero(np.any(donors > 0, axis=1))
        if not len(candidates):
            raise ValueError("Not enough CIFAR-10 examples to give each client a nonempty split")
        class_id = int(candidates[class_probabilities[candidates, empty].argmax()])
        donor = int(np.where(client_totals > 1, counts[class_id], 0).argmax())
        counts[class_id, donor] -= 1
        counts[class_id, empty] += 1
        client_totals[donor] -= 1
        client_totals[empty] += 1
        repairs.append({"class": class_id, "donor": client_ids[donor], "recipient": client_ids[empty]})
    return counts, repairs


def _assign_split(
    labels: np.ndarray, counts: np.ndarray, rng: np.random.Generator, client_ids=CLIENT_IDS
) -> np.ndarray:
    assignment = np.empty(len(labels), dtype=np.uint8)
    client_ids = np.asarray(client_ids, dtype=np.uint8)
    for class_id, class_counts in enumerate(counts):
        indices = np.flatnonzero(labels == class_id)
        rng.shuffle(indices)
        assignment[indices] = np.repeat(client_ids, class_counts)
    return assignment


@dataclass
class CIFARClientData:
    """Share raw official splits and materialize each requested domain once."""

    _release: dict[str, CIFARArrays] = field(repr=False)
    _indices: dict[str, np.ndarray] = field(repr=False)
    _cache: dict[tuple[str, int], CIFARArrays] = field(default_factory=dict, init=False, repr=False)

    def arrays(self, split: str, rotation_quarters: int = 0) -> CIFARArrays:
        """Return contiguous NCHW float32 images and int64 labels for 0°, 90°, or 180°."""
        if split not in self._indices:
            raise ValueError(f"Expected split 'train' or 'test', got {split!r}")
        rotation = operator.index(rotation_quarters)
        if rotation not in (0, 1, 2):
            raise ValueError("Expected a rotation of 0, 1, or 2 counterclockwise quarter turns")
        key = (split, rotation)
        if key not in self._cache:
            source, labels = self._release[split]
            indices = self._indices[split]
            raw = source[indices]
            if rotation:
                raw = np.rot90(raw, rotation, axes=(-2, -1))
            images = np.empty(raw.shape, dtype=np.float32)
            np.copyto(images, raw)
            images *= np.float32(1.0 / 255.0)
            images -= np.asarray(MEAN, dtype=np.float32).reshape(1, 3, 1, 1)
            images /= np.asarray(STD, dtype=np.float32).reshape(1, 3, 1, 1)
            self._cache[key] = images, labels[indices]
        return self._cache[key]


def load_cifar10_clients(
    archive: str | Path,
    *,
    scenario: str,
    client_count: int = 30,
    seed: int = 42,
    beta: float = 0.3,
) -> tuple[dict[int, CIFARClientData], dict]:
    """Partition each official split independently, with a shared label profile if requested.

    Feature clients start with class-stratified IID allocations. Apply rotations
    through the returned client using the experiment's regime assignments.
    Label clients independently allocate images in the two official splits using
    the same per-class Dirichlet proportions and largest-remainder rounding.
    Every official image belongs to one client in its original split.
    """
    aliases = {"feature": "feature", "feature_shift": "feature", "label": "label", "label_skew": "label"}
    if scenario not in aliases:
        raise ValueError("Expected CIFAR-10 scenario 'feature' or 'label'")
    mode = aliases[scenario]
    if mode == "label" and (not isfinite(beta) or beta <= 0.0):
        raise ValueError("Expected a finite positive CIFAR-10 Dirichlet concentration")

    client_ids = tuple(range(1, client_count + 1))
    release = _read_archive(Path(archive))
    proportions_seed, train_seed, test_seed = np.random.SeedSequence(seed).spawn(3)
    probabilities = None
    if mode == "label":
        probabilities = np.random.default_rng(proportions_seed).dirichlet(
            np.full(len(client_ids), beta), size=CLASS_COUNT
        )

    assignments = {}
    repairs = {}
    counts = {}
    digest = sha256(b"cifar10-client-assignment-v1\0")
    for split, split_seed in (("train", train_seed), ("test", test_seed)):
        labels = release[split][1]
        allocation, repairs[split] = _class_counts(labels, probabilities, client_ids)
        counts[split] = {client: allocation[:, i].tolist() for i, client in enumerate(client_ids)}
        assignment = _assign_split(labels, allocation, np.random.default_rng(split_seed), client_ids)
        assignments[split] = assignment
        digest.update(split.encode("ascii") + b"\0")
        digest.update(assignment.tobytes())
    clients = {
        client: CIFARClientData(release, {
            split: np.flatnonzero(assignment == client) for split, assignment in assignments.items()
        })
        for client in client_ids
    }
    metadata = {
        "archive_md5": ARCHIVE_MD5,
        "assignment_sha256": digest.hexdigest(),
        "partition": "class_stratified_iid" if mode == "feature" else "shared_class_dirichlet",
        "partition_seed": seed,
        "beta": beta if mode == "label" else None,
        "class_counts_by_client": counts,
        "nonempty_repairs": repairs,
        "normalization_mean": MEAN,
        "normalization_std": STD,
    }
    return clients, metadata
