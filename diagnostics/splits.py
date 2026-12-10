"""Describe split differences with shared-bin plots and effect sizes.

No causal interpretation or pass/fail threshold is attached to these numbers.
KS is a distribution-distance statistic, not a significance claim here.
"""

from itertools import combinations
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

from diagnostics.common import arguments, load, save
from diagnostics.features import properties


def distributions(bundle):
    frames = []
    for split, table in bundle["tables"].items():
        frame = properties(table, bundle["info"]["seq_col"]).copy()
        if bundle["info"]["task_type"] == "Regression":
            frame["target"] = pd.to_numeric(table[bundle["info"]["label_col"]], errors="raise")
        frame["split"] = split
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def compare_distributions(frame):
    summaries, comparisons = [], []
    for feature in frame.columns.drop("split"):
        values = {}
        for split, rows in frame.groupby("split", sort=False):
            x = rows[feature].to_numpy(dtype=float)
            x = x[np.isfinite(x)]
            values[split] = x
            if not len(x):
                continue
            summaries.append({"feature": feature, "split": split, "n": len(x),
                              "mean": x.mean(), "std": x.std(), "min": x.min(),
                              "q05": np.quantile(x, .05), "median": np.median(x),
                              "q95": np.quantile(x, .95), "max": x.max()})
        for first, second in combinations(values, 2):
            a, b = values[first], values[second]
            if not len(a) or not len(b):
                continue
            pooled_sd = np.sqrt((a.var() + b.var()) / 2)
            delta = b.mean() - a.mean()
            distance = wasserstein_distance(a, b)
            comparisons.append({"feature": feature, "first": first, "second": second,
                                "n_first": len(a), "n_second": len(b),
                                "mean_second_minus_first": delta,
                                "standardized_mean_difference": delta / pooled_sd if pooled_sd else np.nan,
                                "ks_statistic": ks_2samp(a, b).statistic,
                                "wasserstein": distance,
                                "standardized_wasserstein": distance / pooled_sd if pooled_sd else np.nan})
    return pd.DataFrame(summaries), pd.DataFrame(comparisons)


def class_distributions(bundle):
    if bundle["info"]["task_type"] == "Regression":
        return pd.DataFrame(columns=["split", "label", "n", "fraction"])
    rows = []
    for split, table in bundle["tables"].items():
        labels = table[bundle["info"]["label_col"]].astype("string").fillna("<missing>")
        for label, n in labels.value_counts().items():
            rows.append({"split": split, "label": label, "n": n, "fraction": n/len(labels)})
    return pd.DataFrame(rows)


def plot_distributions(frame, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    features = list(frame.columns.drop("split"))
    fig, axes = plt.subplots(1, len(features), figsize=(5*len(features), 4), squeeze=False)
    for ax, feature in zip(axes.flat, features):
        valid = frame[feature].to_numpy(dtype=float)
        valid = valid[np.isfinite(valid)]
        if not len(valid):
            continue
        bins = np.histogram_bin_edges(valid, bins=40)
        for split, rows in frame.groupby("split", sort=False):
            x = rows[feature].to_numpy(dtype=float)
            x = x[np.isfinite(x)]
            if len(x):
                ax.hist(x, bins=bins, density=True, histtype="step", linewidth=1.5,
                        label=f"{split} (n={len(x):,})")
        ax.set(xlabel={"length": "log10 length (nt)", "gc": "GC fraction",
                       "target": "Target (dataset label)"}.get(feature, feature), ylabel="Density")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def main():
    args = arguments(__doc__).parse_args()
    bundle = load(args)
    frame = distributions(bundle)
    summary, differences = compare_distributions(frame)
    with tempfile.TemporaryDirectory() as work:
        image = Path(work) / "distributions.png"
        plot_distributions(frame, image)
        save(args, bundle, "splits", [], extra={"interpretation": "descriptive distribution differences, not leakage proof"},
             artifacts={"summary.tsv": summary, "differences.tsv": differences,
                        "classes.tsv": class_distributions(bundle), "distributions.png": image})


if __name__ == "__main__":
    main()
