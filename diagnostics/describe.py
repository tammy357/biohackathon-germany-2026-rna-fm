"""Describe validated input splits, metadata, length, GC and labels."""

import pandas as pd

from diagnostics.common import arguments, load, save
from diagnostics.features import properties


def main():
    args = arguments(__doc__).parse_args()
    bundle = load(args)
    summary, examples, details, labels = [], [], [], []
    for split, table in bundle["tables"].items():
        props = properties(table, bundle["info"]["seq_col"])
        label = table[bundle["info"]["label_col"]]
        if bundle["info"]["task_type"] == "Regression":
            valid = pd.to_numeric(label, errors="raise").dropna()
            labels.append({"split": split, "kind": "continuous", "n": len(valid),
                           "min": valid.min(), "median": valid.median(), "max": valid.max(),
                           "mean": valid.mean(), "std": valid.std()})
        else:
            for value, n in label.value_counts(dropna=False).items():
                labels.append({"split": split, "kind": "class", "label": value, "n": n})
        summary.append({"split": split, "rows": len(table), "unique_ids": table.id.nunique(),
                        "missing_labels": int(label.isna().sum()),
                        "embedding_dimensions": bundle["vectors"][split].shape[1]})
        for col in props:
            details.append({"split": split, "property": col, "min": props[col].min(),
                            "median": props[col].median(), "max": props[col].max()})
        examples.append(table.head(5).assign(source_split=split))
    overlap = []
    splits = list(bundle["tables"])
    for i, first in enumerate(splits):
        for second in splits[i+1:]:
            cols = bundle["info"]["seq_col"]
            a = set(map(tuple, bundle["tables"][first][cols].to_numpy()))
            b = set(map(tuple, bundle["tables"][second][cols].to_numpy()))
            overlap.append({"first": first, "second": second, "exact_sequence_overlap": len(a & b)})
    save(args, bundle, "describe", [], extra={"columns": list(bundle["tables"]["train"])},
         artifacts={"splits.tsv": pd.DataFrame(summary), "properties.tsv": pd.DataFrame(details),
                    "labels.tsv": pd.DataFrame(labels),
                    "examples.tsv": pd.concat(examples, ignore_index=True),
                    "overlap.tsv": pd.DataFrame(overlap)})


if __name__ == "__main__":
    main()
