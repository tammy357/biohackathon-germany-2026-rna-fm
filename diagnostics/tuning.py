"""Exploratory alpha sensitivity on validation data, without test scoring.

This never changes shared.probe.ALPHAS or overwrites benchmark runs. A protocol
change needs team review; already viewed test results are not a fresh holdout.
"""

from pathlib import Path
import tempfile
import warnings

import numpy as np
import pandas as pd

from diagnostics.common import arguments, labelled, load, save
from diagnostics.groups import holdout
from shared.qc_features import qc_features
from shared.probe import CLASSIFICATION, LABEL_KINDS, METRICS, codes, fit, predict, score, standardise


def validation_curves(bundle, alphas):
    alphas = np.asarray(alphas, dtype=float)
    if not len(alphas) or not np.isfinite(alphas).all() or (alphas <= 0).any():
        raise ValueError("alphas must be finite and positive")
    alphas = np.unique(alphas)
    bundle = {**bundle, "tables": {s: bundle["tables"][s] for s in ("train", "val")},
              "vectors": {s: bundle["vectors"][s] for s in ("train", "val")}}
    bundle = labelled(bundle)
    kind = LABEL_KINDS[bundle["info"]["task_type"]]
    primary = METRICS[kind][0]
    label = bundle["info"]["label_col"]
    y = {s: rows[label].to_numpy() for s, rows in bundle["tables"].items() if s in ("train", "val")}
    if kind in CLASSIFICATION:
        classes, y["train"] = np.unique(y["train"], return_inverse=True)
        y["val"] = codes(classes, y["val"])
    features = qc_features({s: bundle["tables"][s] for s in ("train", "val")},
                           bundle["info"]["seq_col"])
    matrices = {"embedding": {s: bundle["vectors"][s] for s in ("train", "val")},
                "qc_features": features,
                "joint": {s: np.hstack([bundle["vectors"][s], features[s]]) for s in ("train", "val")}}
    rows = []
    for name, data in matrices.items():
        train, val = standardise(data["train"], data["val"])
        for alpha in alphas:
            with warnings.catch_warnings(record=True) as messages:
                warnings.simplefilter("always")
                estimator = fit(kind, train, y["train"], alpha,
                                max_iter=bundle.get("probe_options", {}).get("max_iter", 1000))
                value = score(primary, y["val"], predict(kind, estimator, val))
            rows.append({"predictor": name, "alpha": alpha, "metric": primary, "validation_score": value,
                         "warnings": " | ".join(str(w.message) for w in messages),
                         "n_train": len(y["train"]), "n_val": len(y["val"])})
    table = pd.DataFrame(rows)
    table["chosen_on_validation"] = False
    for name, selected in table.groupby("predictor"):
        if not np.isfinite(selected.validation_score).any():
            raise ValueError(f"no finite validation score for {name}")
        table.loc[selected.validation_score.idxmax(), "chosen_on_validation"] = True
    table["grid_endpoint"] = table.alpha.isin([alphas[0], alphas[-1]])
    return table


def main():
    parser = arguments(__doc__)
    parser.add_argument("--alphas", nargs="+", type=float, required=True)
    parser.add_argument("--group")
    parser.add_argument("--held-out")
    args = parser.parse_args()
    if bool(args.group) != bool(args.held_out):
        parser.error("--group and --held-out must be provided together")
    if args.group:
        original = labelled(load(args))
        for split, table in original["tables"].items():
            table["source_split"] = split
        bundle = holdout(original, args.group, args.held_out)
        # Held-out labels never enter fitting or validation scoring.
        bundle = {**bundle, "tables": {s: bundle["tables"][s] for s in ("train", "val")},
                  "vectors": {s: bundle["vectors"][s] for s in ("train", "val")}}
    else:
        # Neither the test sequence file nor its embedding is opened.
        bundle = load(args, splits=("train", "val"), require_test=False)
    table = validation_curves(bundle, args.alphas)
    with tempfile.TemporaryDirectory() as work:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        for name, selected in table.groupby("predictor"):
            ax.semilogx(selected.alpha, selected.validation_score, "o-", label=name)
        ax.set(xlabel="Regularization alpha", ylabel="Validation "+table.metric.iloc[0])
        ax.legend(); fig.tight_layout()
        image = Path(work)/"validation.png"
        fig.savefig(image, dpi=150); plt.close(fig)
        save(args, bundle, "tuning", [], extra={"test_scored": False, "official_alpha_grid_changed": False,
             "interpretation": "exploratory validation sensitivity; not a new held-out benchmark"},
             artifacts={"validation_curves.tsv": table, "validation.png": image})


if __name__ == "__main__":
    main()
