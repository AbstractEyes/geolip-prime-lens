"""Verified MNIST IDX files with training-only splits and explicit test access.

File names, compressed-file MD5s, and mirror are from the official torchvision
MNIST implementation:
https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py

Only prepare() can access the network. make_data() reads training files only;
Data.load_test() is an explicit local-only operation for a locked held evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import gzip
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import urllib.request

import numpy as np
from sklearn.model_selection import train_test_split

SOURCE = "https://ossci-datasets.s3.amazonaws.com/mnist/"
SOURCE_REFERENCE = "https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py"
FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
TRAIN_FILES = tuple(FILES)[:2]
TEST_FILES = tuple(FILES)[2:]
TRAIN_COUNT = 60000
TEST_COUNT = 10000
FEATURES = 784
SPLIT_SEED = 314161
PROBE_SEED = 24681
PILOT_SEED = 24682
DOWNLOAD_LIMIT = 15_000_000
_CHUNK = 1024 * 1024


def raw_directory(root: str | Path) -> Path:
    """Return a torchvision-compatible cache directory without creating it."""
    return Path(root) / "MNIST" / "raw"


def _file_record(path: Path, name: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing MNIST file: {path}. Call prepare(root) explicitly for training "
            "files, or prepare(root, include_test=True) only after held locks validate."
        )
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK):
            size += len(chunk)
            if size > DOWNLOAD_LIMIT:
                raise ValueError(f"MNIST compressed file exceeds budget: {name}")
            md5.update(chunk)
            sha256.update(chunk)
    if md5.hexdigest() != FILES[name]:
        raise ValueError(
            f"MNIST MD5 mismatch for {path}; leave the invalid file for inspection "
            "and restore the official file before retrying."
        )
    return {
        "name": name,
        "bytes": size,
        "md5": md5.hexdigest(),
        "sha256": sha256.hexdigest(),
        "source": SOURCE + name,
    }


def prepare(root: str | Path, include_test: bool = False) -> dict:
    """Explicitly fetch missing official gzip files; verify existing files too.

    By default only the two training files are touched. Existing invalid files
    raise rather than being silently overwritten. Downloads are atomic and the
    compressed-byte budget applies across this call, including existing files.
    """
    if not isinstance(include_test, bool):
        raise TypeError("include_test must be a bool")
    directory = raw_directory(root)
    names = TRAIN_FILES + (TEST_FILES if include_test else ())
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    total_bytes = downloaded_bytes = 0
    for name in names:
        destination = directory / name
        if destination.exists():
            record = _file_record(destination, name)
        else:
            temporary = None
            try:
                request = urllib.request.Request(
                    SOURCE + name, headers={"User-Agent": "geolip-prime-lens-mnist/3"}
                )
                with urllib.request.urlopen(request, timeout=30) as response:
                    if not response.geturl().startswith(SOURCE):
                        raise ValueError("MNIST download redirected outside the declared mirror")
                    with tempfile.NamedTemporaryFile(
                        dir=directory, prefix="." + name + ".", suffix=".part", delete=False
                    ) as output:
                        temporary = Path(output.name)
                        count = 0
                        while chunk := response.read(_CHUNK):
                            count += len(chunk)
                            if total_bytes + count > DOWNLOAD_LIMIT:
                                raise ValueError("MNIST download exceeds the 15 MB compressed budget")
                            output.write(chunk)
                record = _file_record(temporary, name)
                if destination.exists():
                    # Another cooperating process completed it; retain only a
                    # verified destination, never overwrite a differing cache.
                    record = _file_record(destination, name)
                else:
                    temporary.rename(destination)
                    temporary = None
                downloaded_bytes += count
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        total_bytes += record["bytes"]
        if total_bytes > DOWNLOAD_LIMIT:
            raise ValueError("MNIST cache selection exceeds the 15 MB compressed budget")
        records.append(record)
    return {
        "dataset": "MNIST",
        "include_test": include_test,
        "files": records,
        "compressed_bytes": total_bytes,
        "downloaded_bytes": downloaded_bytes,
    }


def _read_images(path: Path, count: int) -> np.ndarray:
    """Bound decompression and validate all IDX dimensions and payload length."""
    expected = count * FEATURES
    with gzip.open(path, "rb") as stream:
        header = stream.read(16)
        if len(header) != 16 or struct.unpack(">4I", header) != (2051, count, 28, 28):
            raise ValueError(f"Invalid MNIST image IDX header: {path}")
        payload = stream.read(expected + 1)
        if len(payload) != expected:
            raise ValueError(f"Invalid MNIST image IDX payload length: {path}")
    images = np.frombuffer(payload, dtype=np.uint8).reshape(count, FEATURES)
    images.flags.writeable = False
    return images


def _read_labels(path: Path, count: int) -> np.ndarray:
    with gzip.open(path, "rb") as stream:
        header = stream.read(8)
        if len(header) != 8 or struct.unpack(">2I", header) != (2049, count):
            raise ValueError(f"Invalid MNIST label IDX header: {path}")
        payload = stream.read(count + 1)
        if len(payload) != count:
            raise ValueError(f"Invalid MNIST label IDX payload length: {path}")
    labels = np.frombuffer(payload, dtype=np.uint8).astype(np.int64)
    if np.any(labels > 9):
        raise ValueError(f"MNIST labels outside 0..9: {path}")
    labels.flags.writeable = False
    return labels


def _load_pair(root: str | Path, names: tuple[str, str], count: int):
    directory = raw_directory(root)
    records = [_file_record(directory / name, name) for name in names]
    images = _read_images(directory / names[0], count)
    labels = _read_labels(directory / names[1], count)
    return images, labels, records


def _array_hash(images: np.ndarray, labels: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(images)
    digest.update(labels.astype("<i8", copy=False))
    return digest.hexdigest()


def _canonical_hash(value: dict) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def test_metadata(root: str | Path) -> dict:
    """Read verified local test provenance only; call after held lock validation."""
    images, labels, records = _load_pair(root, TEST_FILES, TEST_COUNT)
    return {
        "dataset": "MNIST official test",
        "examples": TEST_COUNT,
        "features": FEATURES,
        "files": records,
        "dataset_sha256": _array_hash(images, labels),
        "class_counts": np.bincount(labels, minlength=10).tolist(),
    }


@dataclass
class Data:
    root: Path
    raw_train: np.ndarray
    labels: np.ndarray
    train: np.ndarray
    dev: np.ndarray
    probes: np.ndarray
    metadata: dict
    test_metadata: dict | None = field(default=None, init=False)
    _test: tuple[np.ndarray, np.ndarray] | None = field(default=None, init=False, repr=False)

    def batch(self, indices) -> tuple[np.ndarray, np.ndarray]:
        """Normalize only the requested rows; no float64 full-dataset cache."""
        index = np.asarray(indices)
        if index.ndim != 1 or index.dtype.kind not in "iu":
            raise TypeError("batch indices must be a one-dimensional integer array")
        if index.size and (np.any(index < 0) or np.any(index >= len(self.labels))):
            raise IndexError("MNIST training batch index out of range")
        inputs = self.raw_train[index].astype(np.float64)
        inputs /= 255.0
        return inputs, self.labels[index]

    def load_test(self) -> tuple[np.ndarray, np.ndarray]:
        """Load verified existing test files, never download or select settings."""
        if self._test is None:
            images, labels, records = _load_pair(self.root, TEST_FILES, TEST_COUNT)
            self.test_metadata = {
                "dataset": "MNIST official test",
                "examples": TEST_COUNT,
                "features": FEATURES,
                "files": records,
                "dataset_sha256": _array_hash(images, labels),
                "class_counts": np.bincount(labels, minlength=10).tolist(),
            }
            self._test = (images, labels)
        return self._test


def make_data(root: str | Path, pilot: bool = False) -> Data:
    """Read only training files and construct the preregistered stratified splits."""
    if not isinstance(pilot, bool):
        raise TypeError("pilot must be a bool")
    images, labels, records = _load_pair(root, TRAIN_FILES, TRAIN_COUNT)
    official_indices = np.arange(TRAIN_COUNT, dtype=np.int64)
    full_train, dev = train_test_split(
        official_indices, test_size=6000, stratify=labels, random_state=SPLIT_SEED
    )
    train = full_train
    if pilot:
        train, _ = train_test_split(
            full_train, train_size=6000, stratify=labels[full_train], random_state=PILOT_SEED
        )
    probes, _ = train_test_split(
        train, train_size=32, stratify=labels[train], random_state=PROBE_SEED
    )
    if (
        len(full_train) != 54000
        or len(train) != (6000 if pilot else 54000)
        or len(dev) != 6000
        or len(probes) != 32
        or np.intersect1d(train, dev).size
        or not np.isin(probes, train).all()
    ):
        raise RuntimeError("MNIST split invariants failed")
    for index in (train, dev, probes):
        index.flags.writeable = False
    metadata = {
        "dataset": "MNIST official training split",
        "source_reference": SOURCE_REFERENCE,
        "examples": TRAIN_COUNT,
        "features": FEATURES,
        "classes": 10,
        "storage": "uint8 row-major flattened 28x28; original official row order",
        "normalization": "float64(raw)/255.0 per requested batch; no fitted normalization",
        "files": records,
        "dataset_sha256": _array_hash(images, labels),
        "pilot": pilot,
        "full_training_examples": 54000,
        "training_examples": len(train),
        "dev_examples": len(dev),
        "probe_examples": len(probes),
        "split_method": "sklearn.model_selection.train_test_split, stratify=labels",
        "seeds": {"split": SPLIT_SEED, "probes": PROBE_SEED, "pilot": PILOT_SEED},
        "train_indices": train.tolist(),
        "dev_indices": dev.tolist(),
        "probe_indices": probes.tolist(),
        "anchor_identities": [[int(index), label] for index in probes for label in range(10)],
        "class_counts": {
            name: np.bincount(labels[index], minlength=10).tolist()
            for name, index in (("train", train), ("dev", dev), ("probes", probes))
        },
    }
    metadata["split_sha256"] = _canonical_hash(metadata)
    metadata["logical_sha256"] = metadata["split_sha256"]
    return Data(Path(root), images, labels, train, dev, probes, metadata)
