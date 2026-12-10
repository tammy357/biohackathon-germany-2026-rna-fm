"""Inventory available teaching cache headers; not a full checksum/QC audit."""

import argparse
import json
from pathlib import Path
import tomllib
import zipfile

import numpy as np
import pandas as pd

from diagnostics.common import save, start_record


def array_headers(path):
    headers = {}
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.endswith(".npy"):
                continue
            with archive.open(name) as f:
                version = np.lib.format.read_magic(f)
                if version not in ((1, 0), (2, 0)):
                    raise ValueError(f"unsupported NPY header version {version}")
                reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
                shape, _, dtype = reader(f)
            headers[name[:-4]] = {"shape": list(shape), "dtype": str(dtype)}
    return headers


def inventory(root):
    with (root/"config.toml").open("rb") as f:
        config = tomllib.load(f)
    records = []
    for kind in ("precomputed", "precomputed_nucleotide", "precomputed_maps"):
        base = Path(config["precomputed_results"][kind])
        base = base if base.is_absolute() else root/base
        for path in sorted(base.rglob("run.json")):
            parts = path.relative_to(base).parts
            if len(parts) != 8:
                continue
            model, checkpoint, collection, dataset, version, split, seq_col, _ = parts
            row = {"kind": kind, "model": model, "checkpoint": checkpoint, "collection": collection,
                   "dataset": dataset, "version": version, "split": split, "sequence_column": seq_col,
                   "folder": str(path.parent), "status": "headers_readable", "error": ""}
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                target = path.parent/("index.npz" if kind == "precomputed_maps" else "embeddings.npz")
                headers = array_headers(target)
                row["array_headers"] = json.dumps(headers, sort_keys=True)
                row["n_rnas"] = headers["id"]["shape"][0]
                with np.load(target, allow_pickle=False) as z:
                    key = "attn_layer" if kind == "precomputed_maps" else "layer"
                    row["layers"] = ",".join(z[key].astype(str)) if key in z else "variant-defined"
                row["pooling"] = record.get("pooling", "")
                row["weight_training_overlap"] = "not established by this inventory"
            except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
                row.update(status="unavailable_or_invalid_header", error=str(error))
            records.append(row)
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = start_record()
    table = inventory(args.demo_root.resolve())
    if table.empty:
        raise ValueError("no downloaded teaching cache records found")
    coverage = table.groupby(["kind", "model", "checkpoint", "collection", "dataset"], dropna=False).agg(
        splits=("split", lambda s: ",".join(sorted(set(s)))), entries=("split", "size"),
        readable=("status", lambda s: int((s == "headers_readable").sum()))).reset_index()
    args.model, args.variant = "inventory", "available_files"
    args.collection, args.dataset = "teaching", "all"
    save(args, {"tables": {}, "provenance": {"scope": "metadata and array headers only"}, **started},
         "inventory", [], artifacts={"inventory.tsv": table, "coverage.tsv": coverage})


if __name__ == "__main__":
    main()
