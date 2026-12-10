"""Prepare real PDB teaching inputs as an explicitly local native collection.

This is a diagnostic conversion, not an accepted/released WP1 dataset recipe.
It copies no foundation-model embeddings and grants no redistribution rights.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import tomllib

import numpy as np
import pandas as pd
from jsonschema import Draft202012Validator
from genomic_benchmarks_data._core.identity import assign_sequence_ids

from diagnostics.structure import gold_records
from shared.split_hash import split_hash

COLLECTION = "wp3-local-demo"
DATASET = "pdb_paired"
OWNER = "diagnostics.prepare_native_structure"
ROOT = Path(__file__).resolve().parents[1]


def prepare(demo_root, data_root):
    demo_root, data_root = Path(demo_root).resolve(), Path(data_root).resolve()
    with (demo_root/"config.toml").open("rb") as handle:
        config = tomllib.load(handle)
    def path(key):
        value = Path(config["data"][key])
        return value if value.is_absolute() else demo_root/value
    gold_path = path("goldstandard")/"wang2026_pdb_ss_basepairs.npz"
    gold = gold_records(gold_path)
    destination = data_root/COLLECTION
    if destination.resolve().parent != data_root:
        raise ValueError("native collection must stay within its explicitly named data root")
    if destination.exists():
        marker = destination/"provenance.json"
        if not marker.is_file() or json.loads(marker.read_text(encoding="utf-8")).get("created_by") != OWNER:
            raise ValueError("refusing to replace an unrelated collection")
    data_root.mkdir(parents=True, exist_ok=True)
    provenance = {"created_by": OWNER, "source_root": str(demo_root),
                  "gold_sha256": hashlib.sha256(gold_path.read_bytes()).hexdigest(),
                  "source_split_mapping": {"train": "vl1", "test": "ts"},
                  "source_files": {}, "split_hashes": {},
                  "label_convention": "one numeric array per sequence, zero-based order; NaN means unlabelled",
                  "publication_status": "local diagnostic example, not a released benchmark"}
    metadata = {"schema_version": "1.0", "collection": COLLECTION,
                "collection_doi": "Local diagnostic conversion; source DOI 10.1093/bib/bbag098",
                "licence": {"redistribution": "unknown", "note": "Local source-derived example; not approved for redistribution."}}
    split_metadata = {}
    source_ids = {}
    with tempfile.TemporaryDirectory(prefix=".native-pdb-", dir=data_root) as work:
        stage = Path(work)/"out"; stage.mkdir()
        for split, source_split in provenance["source_split_mapping"].items():
            source = path("inputs")/"wang2026/pdb_ss/v1"/f"{source_split}.tsv.gz"
            rows = pd.read_csv(source, sep="\t", dtype={"id": str})
            if rows.id.isna().any() or rows.id.duplicated().any():
                raise ValueError("source RNA IDs are absent or duplicated")
            source_ids[split] = set(rows.id)
            labels = []
            for row in rows.itertuples():
                pairs, resolved = gold[row.id]
                if len(resolved) != len(row.sequence) or (pairs.size and (pairs.min() < 0 or pairs.max() >= len(resolved))):
                    raise ValueError("source gold labels differ from sequence coordinates")
                target = np.zeros(len(resolved), dtype=float)
                if pairs.size:
                    target[np.unique(pairs)] = 1.
                target[~resolved] = np.nan
                labels.append(target.tolist())
            frame = pd.DataFrame({"source_id": rows.id, "sequence": rows.sequence, "label": labels})
            frame = assign_sequence_ids(frame, COLLECTION, DATASET, split, "v1")
            filename = f"{DATASET}_{split}.parquet"
            file = stage/filename
            frame.to_parquet(file, engine="pyarrow", compression="zstd", index=False)
            flat = np.concatenate([np.asarray(x) for x in labels])
            finite = flat[np.isfinite(flat)]
            lengths = frame.sequence.str.len()
            split_metadata[split] = {
                "seq_length": {"sequence": {"min": int(lengths.min()), "max": int(lengths.max()), "median": float(lengths.median())}},
                "seq_alphabet": {"sequence": sorted(set("".join(frame.sequence)))},
                "labels": [0, 1], "dataset_size": len(frame),
                "class_ratio": {str(code): float(np.mean(finite == code)) for code in (0, 1)},
                "all_columns": list(frame.columns), "dataset_url": (destination/filename).as_uri(),
                "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}
            provenance["source_files"][split] = {"file": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
            provenance["split_hashes"][split] = split_hash(frame, "sequence")
        if source_ids["train"] & source_ids["test"]:
            raise ValueError("source train and test RNA IDs overlap")
        entry = {"dataset_name": DATASET, "major_version": "v1", "core_set": False,
                 "task_description": "Predict paired/unpaired state at resolved positions of PDB RNA sequences.",
                 "species": "Multiple species", "molecular_level": "RNA", "task_type": "Token classification",
                 "task_category": "RNA secondary structure", "seq_col": ["sequence"], "label_col": "label",
                 "label_categories": {"0": "unpaired", "1": "paired"}, "splits": ["train", "test"],
                 "split_metadata": split_metadata}
        metadata["datasets"] = [entry]
        schema = json.loads((ROOT/"schemas/metadata.schema.json").read_text(encoding="utf-8"))
        Draft202012Validator(schema).validate(metadata)
        (stage/f"{COLLECTION}_metadata.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
        (stage/"provenance.json").write_text(json.dumps(provenance, indent=2)+"\n", encoding="utf-8")
        if destination.exists():
            shutil.rmtree(destination)
        stage.rename(destination)
    print(f"wrote local native collection {destination}")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.demo_root, args.data_root)


if __name__ == "__main__":
    main()
