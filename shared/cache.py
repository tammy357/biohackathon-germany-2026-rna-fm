"""The embedding cache, as "Embedding cache" in shared/README.md says.

The embedding runner (embed.py) writes the entries. A diagnostic reads them
with load_embeddings, which refuses a missing or stale entry.

load_nucleotide_embeddings validates native nucleotide entries without guessing
the dataset's label-array convention.
"""

import hashlib
import json
import zipfile

import numpy as np

from shared.data import ROOT, data_root, get_dataset_info, load_dataset
from shared.split_hash import split_hash

# The adapter's files, in the order that adapter_hash reads them.
ADAPTER_FILES = ("adapter.py", "pyproject.toml", "uv.lock")


def entry_path(model, variant, level, collection, dataset, major_version, split, seq_col):
    """The folder of one cache entry."""
    return (data_root() / "cache" / model / variant / level / collection / dataset
            / major_version / split / seq_col)


def adapter_hash(model):
    """SHA-256 over the adapter's files, one after the other, and over
    adapter_base's code for adapters that use it."""
    digest = hashlib.sha256()
    for name in ADAPTER_FILES:
        digest.update((ROOT / "models" / model / name).read_bytes())
    pyproject = (ROOT / "models" / model / "pyproject.toml").read_text()
    if "adapter-base" in pyproject:
        for name in ("pyproject.toml", "src/adapter_base/__init__.py"):
            digest.update((ROOT / "models" / "_adapter_base" / name).read_bytes())
    return digest.hexdigest()


def check_entry(path, current):
    """Why the entry at path can't be used, or None if it is up to date.
    current gives the split_hash and adapter_hash that it must have."""
    if not (path / "run.json").is_file():
        return "there is no such entry"
    run = json.loads((path / "run.json").read_text())
    stale = [key for key, value in current.items() if run[key] != value]
    if stale:
        return f"the entry is stale: {' and '.join(stale)} changed"
    return None


def load_embeddings(model, variant, collection, dataset, split):
    """The rows of a split, as load_dataset returns them, and their cached
    sequence-level embeddings: one row per row of the split, with the
    embeddings of the sequence columns side by side, in seq_col order."""
    info = get_dataset_info(collection, dataset)
    rows = load_dataset(collection, dataset, split)
    current = {"split_hash": split_hash(rows, info["seq_col"]),
               "adapter_hash": adapter_hash(model)}
    parts = []
    for seq_col in info["seq_col"]:
        path = entry_path(model, variant, "sequence", collection, dataset,
                          info["major_version"], split, seq_col)
        reason = check_entry(path, current)
        if reason:
            raise ValueError(f"{path}: {reason}. Run shared.embed")
        with np.load(path / "embeddings.npz") as npz:
            if npz["id"].tolist() != rows["id"].tolist():
                raise ValueError(f"{path}: the ids differ from the split's")
            parts.append(npz["embedding"])
    return rows, np.hstack(parts)


def load_nucleotide_embeddings(model, variant, collection, dataset, split, *, seq_col=None, max_bytes=None):
    """Return (dataset rows, float16 nucleotide vectors, int64 offsets).

One sequence column is selected explicitly for multi-sequence datasets. This
preserves adapter/split validity checks and native dtypes. Labels remain in
the returned dataset rows; their interpretation belongs to the task. NPZ
arrays load into RAM; max_bytes can refuse an oversized array before loading.
"""
    info = get_dataset_info(collection, dataset)
    columns = info["seq_col"]
    columns = [columns] if isinstance(columns, str) else list(columns)
    if seq_col is None:
        if len(columns) != 1:
            raise ValueError("choose seq_col explicitly for a multi-sequence dataset")
        seq_col = columns[0]
    if seq_col not in columns:
        raise ValueError(f"unknown sequence column {seq_col}")
    rows = load_dataset(collection, dataset, split)
    if rows.id.isna().any() or rows.id.duplicated().any():
        raise ValueError("native nucleotide IDs must be unique and present")
    current = {"split_hash": split_hash(rows, columns), "adapter_hash": adapter_hash(model)}
    path = entry_path(model, variant, "nucleotide", collection, dataset,
                      info["major_version"], split, seq_col)
    reason = check_entry(path, current)
    if reason:
        raise ValueError(f"{path}: {reason}. Run shared.embed --level nucleotide")
    archive_path = path/"embeddings.npz"
    with zipfile.ZipFile(archive_path) as archive, archive.open("embedding.npy") as f:
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
        else:
            raise ValueError("unsupported native nucleotide NPY version")
    if len(shape) != 2 or not shape[1] or dtype != np.dtype("float16"):
        raise ValueError("native nucleotide vectors must be a float16 matrix")
    required = int(np.prod(shape))*dtype.itemsize
    if max_bytes is not None:
        if max_bytes < 1:
            raise ValueError("max_bytes must be positive")
        if required > max_bytes:
            raise MemoryError(f"native nucleotide array needs {required} bytes, above limit {max_bytes}")
    with np.load(archive_path, allow_pickle=False) as z:
        if z["id"].tolist() != rows.id.tolist():
            raise ValueError("native nucleotide IDs differ from dataset order")
        offset = z["offset"]
        expected = np.concatenate([[0], np.cumsum(rows[seq_col].str.len().to_numpy())])
        if offset.dtype != np.dtype("int64") or not np.array_equal(offset, expected) or shape[0] != expected[-1]:
            raise ValueError("native nucleotide offsets do not match sequence lengths")
        vectors = z["embedding"]
    for start in range(0, len(vectors), 65536):
        if not np.isfinite(vectors[start:start+65536]).all():
            raise ValueError("native nucleotide vectors contain NaN or infinity")
    return rows, vectors, offset
