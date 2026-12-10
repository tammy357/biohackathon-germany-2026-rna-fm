"""Explicit one-vector-per-sequence nucleotide-label decoding.

Parquet arrays/lists are the default. CSV strings require explicit JSON mode;
Python expressions and implicit sentinel conventions are never evaluated.
"""

import json

import numpy as np
import pandas as pd


def flatten_labels(rows, seq_col, label_col, offsets, *, label_format="array", ignore_label=None):
    if label_format not in ("array", "json"):
        raise ValueError("label_format must be array or json")
    labels, positions, rnas = [], [], []
    for i, (_, row) in enumerate(rows.iterrows()):
        raw = row[label_col]
        length = len(row[seq_col])
        if int(offsets[i+1]-offsets[i]) != length:
            raise ValueError("label decoder offsets differ from sequence length")
        if raw is None or raw is pd.NA or (np.isscalar(raw) and not isinstance(raw, str) and pd.isna(raw)):
            array = np.full(length, np.nan)
        else:
            if label_format == "json":
                if not isinstance(raw, str):
                    raise ValueError("JSON mode requires an explicit string per sequence")
                raw = json.loads(raw)
            elif isinstance(raw, str):
                raise ValueError("string nucleotide labels require --label-format json")
            array = np.asarray(raw, dtype=float)
            if array.ndim != 1 or len(array) != length:
                raise ValueError(f"{row['id']}: expected {length} one-dimensional labels")
        if np.isinf(array).any():
            raise ValueError("infinite nucleotide labels are invalid")
        if ignore_label is not None:
            array = array.copy()
            array[array == ignore_label] = np.nan
        labels.append(array)
        positions.append(np.arange(length))
        rnas.extend([str(row['id'])]*length)
    target = np.concatenate(labels)
    return {"target": target, "labelled": np.isfinite(target),
            "position": np.concatenate(positions), "rna": np.asarray(rnas)}
