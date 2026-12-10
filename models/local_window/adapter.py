"""CPU local sequence-window control; one vector per input nucleotide."""

import csv
import os
from pathlib import Path
import sys

import numpy as np


def encode(sequence, radius=2):
    sequence = sequence.upper().replace("U", "T")
    # Unknown input symbols use N; '-' is reserved for outside-sequence padding.
    sequence = "".join(c if c in "ACGT" else "N" for c in sequence)
    alphabet = "ACGTN-"
    padded = "-"*radius+sequence+"-"*radius
    result = np.zeros((len(sequence), (2*radius+1)*len(alphabet)), dtype=np.float16)
    for i in range(len(sequence)):
        for j in range(2*radius+1):
            result[i, j*len(alphabet)+alphabet.index(padded[i+j])] = 1
    return result


def main():
    if os.environ["ADAPTER_VARIANT"] != "default":
        sys.exit("local_window supports only variant default")
    if os.environ["ADAPTER_LEVEL"] != "nucleotide":
        sys.exit("local_window supports only nucleotide level")
    with open(os.environ["ADAPTER_INPUT"], encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    ids = np.array([row["id"] for row in rows], dtype=str)
    sequences = [row["sequence"] for row in rows]
    offset = np.concatenate([[0], np.cumsum([len(s) for s in sequences])]).astype(np.int64)
    embedding = np.concatenate([encode(s) for s in sequences]) if sequences else np.empty((0, 30), dtype=np.float16)
    np.savez(Path(os.environ["ADAPTER_OUT"])/"embeddings.npz", id=ids, embedding=embedding, offset=offset)


if __name__ == "__main__":
    main()
