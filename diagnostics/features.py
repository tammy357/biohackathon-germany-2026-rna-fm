"""Sequence-only baselines; no fitted statistics or model inference.

U is treated as T. Frequencies use valid A/C/G/T windows as denominators;
ambiguous windows are excluded. Length counts all input characters.
MFE is intentionally absent until the QC pipeline supplies it.
"""

from itertools import product

import numpy as np
import pandas as pd


def sequence_features(rows, columns):
    """One length and 4+16 frequency features per sequence column."""
    columns = [columns] if isinstance(columns, str) else list(columns)
    blocks = {}
    for column in columns:
        if rows[column].isna().any():
            raise ValueError(f"missing sequence in {column}")
        sequences = rows[column].astype(str).str.upper().str.replace("U", "T", regex=False)
        if (sequences.str.len() == 0).any():
            raise ValueError(f"empty sequence in {column}")
        prefix = column + ":"
        blocks[prefix + "length"] = sequences.str.len().to_numpy(dtype=float)
        for k in (1, 2):
            words = ["".join(x) for x in product("ACGT", repeat=k)]
            index = {word: i for i, word in enumerate(words)}
            counts = np.zeros((len(rows), len(words)))
            for i, sequence in enumerate(sequences):
                for j in range(len(sequence) - k + 1):
                    pos = index.get(sequence[j:j+k])
                    if pos is not None:
                        counts[i, pos] += 1
            counts /= np.maximum(counts.sum(axis=1, keepdims=True), 1)
            for j, word in enumerate(words):
                blocks[prefix + "freq_" + word] = counts[:, j]
        valid = sequences.map(lambda s: sum(s.count(c) for c in "ACGT")).to_numpy()
        if (valid == 0).any():
            raise ValueError(f"sequence in {column} has no canonical nucleotide")
    return pd.DataFrame(blocks, index=rows.index)


def properties(rows, columns):
    """GC among canonical bases and log10 input length, per sequence column."""
    features = sequence_features(rows, columns)
    columns = [columns] if isinstance(columns, str) else list(columns)
    out = {}
    for column in columns:
        prefix = column + ":"
        name = "" if len(columns) == 1 else prefix
        out[name + "gc"] = features[prefix + "freq_G"] + features[prefix + "freq_C"]
        out[name + "length"] = np.log10(features[prefix + "length"])
    return pd.DataFrame(out, index=rows.index)
