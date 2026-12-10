"""Decode sequence properties and explicitly selected metadata from embeddings."""

import numpy as np
import pandas as pd

from diagnostics.common import arguments, identity, load, probe_inputs, run_probe, save
from diagnostics.features import properties
from shared.probe import result_rows


def targets(args, bundle):
    properties_by_split = {s: properties(t, bundle["info"]["seq_col"])
                           for s, t in bundle["tables"].items()}
    out = {name: ("property", {s: p[name].to_numpy() for s, p in properties_by_split.items()})
           for name in properties_by_split["train"]}
    numeric = getattr(args, "property_column", None) or []
    categorical = getattr(args, "categorical_property", None) or []
    if set(numeric) & set(categorical):
        raise ValueError("a property cannot be both numeric and categorical")
    definitions = {}
    for column in dict.fromkeys(numeric+categorical):
        values = {}
        for split, rows in bundle["tables"].items():
            if column not in rows or rows[column].isna().any():
                raise ValueError(f"{split}: property {column} is absent or missing; supply complete metadata")
            values[split] = rows[column].to_numpy()
        if column in categorical:
            # Use explicit category strings and record their training-derived order.
            names = sorted(set(map(str, values["train"])))
            coding = {name: i for i, name in enumerate(names)}
            for split, value in values.items():
                if set(map(str, value)) - set(coding):
                    raise ValueError(f"{split}: property {column} contains a category absent from training")
                values[split] = np.array([coding[str(v)] for v in value])
            kind = "binary" if len(names) == 2 else "multiclass"
            definitions[column] = {"type": "categorical", "classes": names}
        else:
            values = {s: pd.to_numeric(v, errors="raise").astype(float) for s, v in values.items()}
            if any(not np.isfinite(v).all() for v in values.values()):
                raise ValueError(f"property {column} has nonfinite values")
            kind = "property"
            definitions[column] = {"type": "numeric", "transform": "none"}
        out["metadata:"+column] = kind, values
    bundle["provenance"]["metadata_property_definitions"] = definitions
    return out


def evaluate(args, bundle):
    rows, skipped = [], {}
    bundle["provenance"]["probe_warnings"] = {}
    for target, (kind, ys) in targets(args, bundle).items():
        if np.unique(ys["train"]).size < 2 or np.unique(ys["test"]).size < 2:
            skipped[target] = "constant in train or test; score/interval not informative"
            continue
        if kind in ("binary", "multiclass") and any(
                set(np.unique(y)) != set(np.unique(ys["train"])) for s, y in ys.items() if s != "train"):
            skipped[target] = "validation or test lacks a training category required by AUROC"
            continue
        result = run_probe(kind, probe_inputs(bundle, target=ys), **bundle.get("probe_options", {}))
        bundle["provenance"]["probe_warnings"][target] = result["warnings"]
        rows += result_rows(result, **identity(args, bundle, "decodability", target), quantity="score")
    return rows, skipped


def main():
    parser = arguments(__doc__)
    parser.add_argument("--property-column", action="append", default=[],
                        help="complete numeric metadata column to decode, unchanged; repeatable")
    parser.add_argument("--categorical-property", action="append", default=[],
                        help="complete categorical metadata column to decode; repeatable")
    args = parser.parse_args()
    bundle = load(args)
    rows, skipped = evaluate(args, bundle)
    save(args, bundle, "decodability", rows, extra={"skipped_properties": skipped})
    for target, reason in skipped.items():
        print(f"skipped {target}: {reason}")


if __name__ == "__main__":
    main()
