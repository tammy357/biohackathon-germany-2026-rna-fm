"""Paired comparisons between the label probes of a dataset: model against
model, and each model against the QC-feature baseline. Run it from the
repository root, after shared.embed:

    uv run python -m explorations.variant_effects.model_comparison

For every dataset and every pair of (structrfm, rna_fm, kmer, qc_features) it
gives the difference in the primary metric on the same test rows, with:
- a 95% bootstrap interval over test rows, as the repository's probe does;
- where the dataset has a group column (exon in the Vex-seq datasets, or the
  group_col of its dataset.json), a second interval that resamples whole
  groups, because rows of a group are not independent;
- a two-sided bootstrap p-value against zero (from the group bootstrap where
  there is one), Holm-corrected over all the comparisons of the run.

The probes are fitted as diagnostics.residual fits them: the rows come from
diagnostics.common.load and labelled, the baseline from shared.qc_features, and
the fit from shared.probe. It prints the table and writes
model_comparison_results.tsv to the data root.
"""

import sys
import warnings
from argparse import Namespace
from itertools import combinations

import numpy as np
import pandas as pd

from diagnostics.common import labelled, load
from shared.data import data_root
from shared.probe import LABEL_KINDS, METRICS, probe, score
from shared.qc_features import qc_features

COLLECTION = "denbi-rna-fm"
DATASETS = ("planted_gc", "planted_gc_matched", "vexseq_psi", "vexseq_nmd", "beacon_isoform")
MODELS = ("structrfm", "rna_fm", "kmer")
BASELINE = "qc_features"
# The group column of a dataset whose dataset.json doesn't name one as group_col.
GROUPS = {"vexseq_psi": "exon", "vexseq_nmd": "exon"}
RESAMPLES = 2000
RNG = np.random.default_rng(0)


def bootstrap(gap, n, groups=None):
    """gap(rows) over resamples of the n test rows, or of whole groups."""
    if groups is None:
        samples = (RNG.integers(0, n, n) for _ in range(RESAMPLES))
    else:
        members = [np.flatnonzero(groups == g) for g in pd.unique(groups)]
        samples = (np.concatenate([members[i] for i in RNG.integers(0, len(members), len(members))])
                   for _ in range(RESAMPLES))
    values = []
    for rows in samples:
        try:
            values.append(gap(rows))
        except ValueError:  # a resample with one class has no AUROC
            continue
    return np.array(values)


def two_sided(values):
    values = values[~np.isnan(values)]
    return float(max(2 * min((values <= 0).mean(), (values >= 0).mean()), 1 / (len(values) + 1)))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty(len(p))
    out[order] = np.minimum(adjusted, 1)
    return out


def fit(kind, bundle, features):
    label = bundle["info"]["label_col"]
    splits = {s: (features[s], rows[label].to_numpy()) for s, rows in bundle["tables"].items()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return probe(kind, splits["train"], splits.get("val"), splits["test"])


def fitted_probes(dataset):
    """The probe of each model that is cached, and of the baseline, with the
    test rows' groups if the dataset has a group column."""
    probes, groups, baseline = {}, None, None
    for model in MODELS:
        args = Namespace(model=model, variant="default", collection=COLLECTION, dataset=dataset,
                         demo_root=None, checkpoint=None, layer=None, task=None, max_rows=None)
        try:
            bundle = labelled(load(args))
        except (ValueError, KeyError, SystemExit, FileNotFoundError) as error:
            print(f"{dataset}: no {model} ({str(error).splitlines()[0][:80]})")
            continue
        info, tables = bundle["info"], bundle["tables"]
        kind = LABEL_KINDS[info["task_type"]]
        probes[model] = fit(kind, bundle, bundle["vectors"])
        if baseline is None:  # the baseline needs the rows only, so any model's will do
            baseline = fit(kind, bundle, qc_features(tables, info["seq_col"]))
        column = info.get("group_col") or GROUPS.get(dataset)
        if column is not None:
            groups = tables["test"][column].to_numpy()
    if baseline is not None:
        probes[BASELINE] = baseline
    return probes, groups


def main():
    rows = []
    for dataset in DATASETS:
        probes, groups = fitted_probes(dataset)
        for first, second in combinations(probes, 2):
            a, b = probes[first], probes[second]
            if not np.array_equal(a["target"], b["target"]):
                print(f"{dataset}: {first} and {second} were scored on different rows: skipped")
                continue
            metric, target = METRICS[a["kind"]][0], a["target"]

            def gap(r):
                return (score(metric, target[r], a["prediction"][r])
                        - score(metric, target[r], b["prediction"][r]))

            by_row = bootstrap(gap, len(target))
            row = {"dataset": dataset, "comparison": f"{first} minus {second}", "metric": metric,
                   "n_test": len(target), "difference": gap(slice(None)),
                   "ci_low": np.percentile(by_row, 2.5), "ci_high": np.percentile(by_row, 97.5),
                   "alpha_first": a["alpha"], "alpha_second": b["alpha"]}
            tested = by_row
            if groups is not None:
                by_group = bootstrap(gap, len(target), groups)
                row.update(n_groups=len(pd.unique(groups)),
                           group_ci_low=np.percentile(by_group, 2.5),
                           group_ci_high=np.percentile(by_group, 97.5))
                tested = by_group
            row["p"] = two_sided(tested)
            rows.append(row)
    if not rows:
        sys.exit("nothing to compare: run shared.embed first")
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table["p"])
    for _, r in table.iterrows():
        group = (f"  exon bootstrap [{r['group_ci_low']:6.3f}, {r['group_ci_high']:6.3f}]"
                 if "group_ci_low" in r and pd.notna(r.get("group_ci_low")) else "")
        print(f"{r['dataset']:19} {r['comparison']:28} {r['metric']:8} {r['difference']:7.3f} "
              f"[{r['ci_low']:6.3f}, {r['ci_high']:6.3f}]{group}  p={r['p']:.4f}  "
              f"p_holm={r['p_holm']:.4f}")
    out = data_root() / "model_comparison_results.tsv"
    table.to_csv(out, sep="\t", index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
