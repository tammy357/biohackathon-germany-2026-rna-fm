"""Compare a dataset with a separately prepared QC-cleaned counterpart.

No matching/cleaning is invented here. Different test sets are resampled
independently; a gap is not a causal estimate of reliance on a shortcut.
"""

from copy import copy

import numpy as np

from diagnostics.common import arguments, identity, load, save
from diagnostics.residual import evaluate, rows_for
from shared.probe import resamples, score


def independent_gap(first, second, metric):
    a = first["scores"][metric][0]
    b = second["scores"][metric][0]
    # Distinct fixed seeds make this independent, unlike paired score differences.
    rng = np.random.default_rng(1)
    y = second["target"]
    needed = len(np.unique(y)) if second["kind"] in ("binary", "multiclass") else 2
    differences = []
    for selected_a in resamples(first["kind"], first["target"]):
        while True:
            selected_b = rng.integers(len(y), size=len(y))
            if len(np.unique(y[selected_b])) >= needed:
                break
        differences.append(score(metric, first["target"][selected_a], first["prediction"][selected_a]) -
                           score(metric, y[selected_b], second["prediction"][selected_b]))
    return a - b, *np.nanpercentile(differences, [2.5, 97.5])


def main():
    parser = arguments(__doc__)
    parser.add_argument("--cleaned-dataset", required=True)
    parser.add_argument("--cleaned-collection")
    args = parser.parse_args()
    other = copy(args)
    other.dataset = args.cleaned_dataset
    other.collection = args.cleaned_collection or args.collection
    original, first, features = evaluate(load(args))
    cleaned, second, other_features = evaluate(load(other))
    # The QC features take their bases from each dataset's train split, so the
    # column lists may differ (an N in one dataset only) under one definition:
    # compare the sequence columns, not the names.
    def columns(names):
        return [name.split(":", 1)[0] for name in names if name.endswith(":log10_length")]
    if (original["info"]["task_type"] != cleaned["info"]["task_type"]
            or columns(features) != columns(other_features)):
        raise ValueError("counterparts need the same task type and sequence columns")
    if original["info"]["task_type"] != "Regression":
        classes = [np.unique(b["tables"]["train"][b["info"]["label_col"]]).tolist()
                   for b in (original, cleaned)]
        if classes[0] != classes[1]:
            raise ValueError("counterparts have different label classes")
    rows = rows_for(args, original, first) + rows_for(other, cleaned, second)
    for row in rows:
        row["diagnostic"] = "debiasing"
    for name in ("embedding", "qc_features", "joint"):
        for metric in first[name]["scores"]:
            value, lo, hi = independent_gap(first[name], second[name], metric)
            base = identity(args, original, "debiasing")
            if name == "qc_features":
                base.update(model="qc_features", variant="default")
            rows.append({**base, "quantity": "gap_joint" if name == "joint" else "gap",
                         "metric": metric, "value": value, "ci_low": lo, "ci_high": hi})
    save(args, original, "debiasing", rows, extra={"cleaned_collection": other.collection,
         "cleaned_dataset": other.dataset, "cleaned_provenance": cleaned["provenance"],
         "interpretation": "different test populations; not a causal shortcut estimate"})


if __name__ == "__main__":
    main()
