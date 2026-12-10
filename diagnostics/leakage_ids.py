"""Map gb-qc/MMseqs positional hits only after input-hash/alignment checks.

Supports the explicitly identified seq_<zero-based-position>_<split> format.
Report and split hashes come from an existing QC manifest; they are not
inferred from the current input and presented as historical evidence.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from diagnostics.common import save, start_record
from shared.split_hash import split_hash


def alignment_matches(sequence, aligned, start, end):
    sequence = str(sequence).upper().replace("U", "T")
    aligned = str(aligned).upper().replace("U", "T").replace("-", "")
    start, end = int(start), int(end)
    if min(start, end) < 1 or max(start, end) > len(sequence):
        return False
    observed = sequence[min(start, end)-1:max(start, end)]
    if start > end:
        observed = observed.translate(str.maketrans("ACGTN", "TGCAN"))[::-1]
    return observed == aligned


def map_hits(hits, train, test, column, manifest, threshold, test_side):
    hashes = {"train": split_hash(train, column), "test": split_hash(test, column)}
    if any(manifest.get("split_hashes", {}).get(s) != digest for s, digest in hashes.items()):
        raise ValueError("QC manifest split hashes do not match the exact current input order")
    required = {"query", "target", "qcov", "tcov", "pident", "qstart", "qend", "tstart", "tend", "qaln", "taln"}
    if not required <= set(hits):
        raise ValueError(f"missing MMseqs columns: {sorted(required-set(hits))}")
    if not 0 <= threshold <= 100:
        raise ValueError("threshold must be between 0 and 100")
    for table in (train, test):
        if table.id.isna().any() or table.id.duplicated().any():
            raise ValueError("split IDs must be unique and present")
    records = []
    for row in hits.to_dict("records"):
        positions = {}
        for side, prefix in (("query", "q"), ("target", "t")):
            expected_split = "test" if side == test_side else "train"
            match = re.fullmatch(r"seq_(\d+)_"+expected_split, str(row[side]))
            if not match:
                raise ValueError(f"unexpected {side} identifier/orientation: {row[side]}")
            position = int(match.group(1))
            table = test if expected_split == "test" else train
            if position >= len(table):
                raise ValueError("MMseqs row position outside input split")
            if not alignment_matches(table.iloc[position][column], row[prefix+"aln"],
                                     row[prefix+"start"], row[prefix+"end"]):
                raise ValueError("MMseqs aligned sequence does not match the mapped source row")
            positions[expected_split] = position
        qcov, tcov, identity = (float(row[k]) for k in ("qcov", "tcov", "pident"))
        if not (np.isfinite([qcov, tcov, identity]).all() and 0 <= qcov <= 1 and
                0 <= tcov <= 1 and 0 <= identity <= 100):
            raise ValueError("invalid coverage or identity scale")
        similarity = min(qcov, tcov)*identity
        records.append({"id": str(test.iloc[positions["test"]].id),
                        "train_id": str(train.iloc[positions["train"]].id),
                        "test_position": positions["test"], "train_position": positions["train"],
                        "similarity": similarity, "flagged": similarity >= threshold})
    mapped = pd.DataFrame(records, columns=["id", "train_id", "test_position", "train_position", "similarity", "flagged"])
    flagged = mapped.loc[mapped.flagged.astype(bool), ["id"]].drop_duplicates().copy()
    flagged["split_hash"] = hashes["test"]
    return mapped, flagged, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--test-file", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True, help="existing QC JSON with split_hashes")
    parser.add_argument("--hits", type=Path, required=True)
    parser.add_argument("--test-side", choices=("query", "target"), required=True)
    parser.add_argument("--threshold", type=float, required=True, help="min(qcov,tcov)*percent_identity cutoff")
    parser.add_argument("--sequence-column", default="sequence")
    parser.add_argument("--collection", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = start_record()
    def read(path):
        separator = "\t" if ".tsv" in path.suffixes else ","
        return pd.read_csv(path, sep=separator, dtype={"id": str})
    train, test = read(args.train_file), read(args.test_file)
    hits = pd.read_csv(args.hits, sep="\t")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    mapped, flagged, hashes = map_hits(hits, train, test, args.sequence_column, manifest,
                                       args.threshold, args.test_side)
    args.model, args.variant, args.demo_root = "mmseqs", "mapped_hits", None
    bundle = {"tables": {"train": train, "test": test}, "provenance": {
        "qc_manifest": manifest, "hits_sha256": hashlib.sha256(args.hits.read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "position_convention": "zero-based split row position; aligned sequences checked"}, **started}
    save(args, bundle, "leakage_ids", [], extra={"test_hash": hashes["test"], "train_hash": hashes["train"],
         "n_flagged": len(flagged), "similarity_definition": "min(qcov,tcov)*percent_identity"},
         artifacts={"mapped_hits.tsv": mapped, "leaked_ids.tsv": flagged})


if __name__ == "__main__":
    main()
