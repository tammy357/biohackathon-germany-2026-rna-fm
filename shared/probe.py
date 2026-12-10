"""The probe protocol in diagnostics/PROBE.md.

probe() fits a linear probe from frozen embeddings to a target. It
standardises the features with the train split, chooses alpha on the
validation split (by 5-fold cross-validation on train if there is none), and
scores the chosen probe once on the test split, with a 95% bootstrap interval.
difference() bootstraps the difference between two probes scored on the same
test rows, paired. result_rows(), difference_rows() and write_results() write
results.tsv, in the format of "Output" in PROBE.md.

A target is one of the kinds in METRICS. For a binary label, the positive
class is the larger of the two labels: 1 of 0 and 1.

This module scores sequence rows. Native single-target nucleotide tasks use
shared.grouped_probe with whole-RNA folds/intervals. Multi-label targets remain unsupported.
"""

import csv
import warnings

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold

ALPHAS = 10.0 ** np.arange(-3, 7)  # 10^-3, 10^-2, ..., 10^6
FOLDS = 5
RESAMPLES = 1000
SEED = 0
MAX_ITER = 1000  # of the logistic regression solver
# The metrics of each kind of target, the primary one first.
METRICS = {
    "binary": ("auroc", "auprc"),
    "multiclass": ("auroc", "accuracy"),
    "continuous": ("spearman", "pearson", "r2"),
    "property": ("r2", "spearman"),
}
CLASSIFICATION = {"binary", "multiclass"}
# The kind of a dataset's label, by its task_type.
LABEL_KINDS = {
    "Binary classification": "binary",
    "Multi-class classification": "multiclass",
    "Regression": "continuous",
}
# The columns of results.tsv.
COLUMNS = ("diagnostic", "collection", "dataset", "split_hash", "model", "variant",
           "target", "quantity", "metric", "value", "ci_low", "ci_high", "alpha",
           "n_train", "n_test")


def probe(kind, train, val, test, *, max_iter=MAX_ITER):
    """Fits a probe for a target of this kind, and scores it on the test split.

    train, val and test are (features, target) pairs of arrays, one row per
    row of the split. val is None for a dataset without a validation split.
    Returns a dict with the chosen alpha, the row counts, the scores as
    {metric: (value, ci_low, ci_high)}, and what difference() needs.
    """
    if kind not in METRICS:
        raise ValueError(f"unknown kind of target {kind!r}: one of {', '.join(METRICS)}")
    (x_train, y_train), (x_test, y_test) = train, test
    if kind in CLASSIFICATION:
        classes, y_train = np.unique(y_train, return_inverse=True)
        if kind == "binary" and len(classes) != 2:
            raise ValueError(f"a binary label has two classes, train has {len(classes)}")
        y_test = codes(classes, y_test)
        if val is not None:
            val = (val[0], codes(classes, val[1]))
    else:
        y_train, y_test = np.asarray(y_train, dtype=float), np.asarray(y_test, dtype=float)
        if val is not None:
            val = (val[0], np.asarray(val[1], dtype=float))

    if max_iter < 1:
        raise ValueError("max_iter must be positive")
    alpha = choose_alpha(kind, x_train, y_train, val, max_iter=max_iter)
    if alpha in (ALPHAS[0], ALPHAS[-1]):
        warnings.warn(f"the chosen alpha, {alpha:g}, is at an end of the grid: "
                      "inspect validation sensitivity; a boundary does not by itself prove the grid is too narrow")
    x_fit, x_test = standardise(x_train, x_test)
    estimator = fit(kind, x_fit, y_train, alpha, max_iter=max_iter)
    prediction = predict(kind, estimator, x_test)

    scores = {}
    for metric in METRICS[kind]:
        resampled = [score(metric, y_test[rows], prediction[rows])
                     for rows in resamples(kind, y_test)]
        scores[metric] = (score(metric, y_test, prediction),
                          *np.percentile(resampled, [2.5, 97.5]))
    return {"kind": kind, "alpha": float(alpha), "n_train": len(y_train),
            "n_test": len(y_test), "scores": scores, "target": y_test,
            "prediction": prediction, "max_iter": max_iter,
            "selected_fit_converged": bool(kind not in CLASSIFICATION or
                                           np.max(estimator.n_iter_) < max_iter)}


def difference(first, second, metric=None):
    """The first probe's score minus the second's, bootstrapped paired.

    Both are what probe() returned, scored on the same test rows. metric is the
    primary one if not given. Returns (value, ci_low, ci_high).
    """
    if first["kind"] != second["kind"] or not np.array_equal(first["target"],
                                                              second["target"]):
        raise ValueError("the two probes were not scored on the same test rows")
    metric = metric or METRICS[first["kind"]][0]
    target = first["target"]

    def gap(rows):
        return (score(metric, target[rows], first["prediction"][rows])
                - score(metric, target[rows], second["prediction"][rows]))

    resampled = [gap(rows) for rows in resamples(first["kind"], target)]
    return (gap(slice(None)), *np.percentile(resampled, [2.5, 97.5]))


def result_rows(result, **columns):
    """The rows of results.tsv for the scores of a probe, one per metric.
    columns gives the other columns: diagnostic, collection, dataset,
    split_hash, model, variant, target and quantity."""
    return [{**columns, "metric": metric, "value": value, "ci_low": low,
             "ci_high": high, "alpha": result["alpha"], "n_train": result["n_train"],
             "n_test": result["n_test"]}
            for metric, (value, low, high) in result["scores"].items()]


def difference_rows(first, second, **columns):
    """The rows of results.tsv for the first probe's scores minus the
    second's, one per metric, bootstrapped paired as difference() does.
    alpha is empty, as PROBE.md says for a difference. columns gives the other
    columns, as for result_rows()."""
    return [{**columns, "metric": metric,
             **dict(zip(("value", "ci_low", "ci_high"), difference(first, second, metric))),
             "alpha": "", "n_train": first["n_train"], "n_test": first["n_test"]}
            for metric in METRICS[first["kind"]]]


def write_results(path, rows):
    """Writes the rows to results.tsv at path. A column a row lacks is empty."""
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, COLUMNS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def codes(classes, labels):
    """Each label as its position in classes, the classes of the train split."""
    position = {label: i for i, label in enumerate(classes.tolist())}
    unknown = set(np.asarray(labels).tolist()) - set(position)
    if unknown:
        raise ValueError(f"labels that the train split doesn't have: {sorted(unknown)}")
    return np.array([position[label] for label in np.asarray(labels).tolist()])


def standardise(x_train, *others):
    """The features of each split, standardised with the train split's mean and
    standard deviation. A feature that is constant in train stays constant."""
    x_train = np.asarray(x_train, dtype=float)
    mean, sd = x_train.mean(axis=0), x_train.std(axis=0)
    sd[sd == 0] = 1
    return [(np.asarray(x, dtype=float) - mean) / sd for x in (x_train, *others)]


def fit(kind, x, y, alpha, *, max_iter=MAX_ITER):
    if kind in CLASSIFICATION:
        return LogisticRegression(C=1 / alpha, max_iter=max_iter).fit(x, y)
    return Ridge(alpha=alpha).fit(x, y)


def predict(kind, model, x):
    """Class probabilities for a classification target, values otherwise."""
    return model.predict_proba(x) if kind in CLASSIFICATION else model.predict(x)


def score(metric, y, prediction):
    if metric == "auroc" and prediction.shape[1] == 2:
        return roc_auc_score(y, prediction[:, 1])
    if metric == "auroc":
        return roc_auc_score(y, prediction, multi_class="ovr",
                             labels=np.arange(prediction.shape[1]))
    if metric == "auprc":
        return average_precision_score(y, prediction[:, 1])
    if metric == "accuracy":
        return accuracy_score(y, prediction.argmax(axis=1))
    if metric == "spearman":
        return stats.spearmanr(y, prediction).statistic
    if metric == "pearson":
        return stats.pearsonr(y, prediction).statistic
    if metric == "r2":
        return r2_score(y, prediction)
    raise ValueError(f"unknown metric {metric!r}")


def choose_alpha(kind, x_train, y_train, val, *, max_iter=MAX_ITER):
    """The alpha whose probe, fitted on train, scores best with the primary
    metric: on the validation split, or over 5 folds of train without one."""
    primary = METRICS[kind][0]
    if val is not None:
        x_fit, x_val = standardise(x_train, val[0])
        scores = [score(primary, val[1], predict(kind, fit(kind, x_fit, y_train, alpha, max_iter=max_iter), x_val))
                  for alpha in ALPHAS]
    else:
        folds = (StratifiedKFold if kind in CLASSIFICATION else KFold)(
            FOLDS, shuffle=True, random_state=SEED)
        x_train = np.asarray(x_train)
        scores = np.zeros(len(ALPHAS))
        for fit_rows, held_rows in folds.split(x_train, y_train):
            x_fit, x_held = standardise(x_train[fit_rows], x_train[held_rows])
            for i, alpha in enumerate(ALPHAS):
                model = fit(kind, x_fit, y_train[fit_rows], alpha, max_iter=max_iter)
                scores[i] += score(primary, y_train[held_rows],
                                   predict(kind, model, x_held)) / FOLDS
    return ALPHAS[int(np.nanargmax(scores))]


def resamples(kind, target):
    """The bootstrap resamples of the test rows. They depend only on the
    target, so every probe scored on the same test rows gets the same ones.
    A resample on which the metric is undefined is drawn again: one that lacks
    a class, or that holds one value of a continuous target only."""
    if len(target) < 2 or len(np.unique(target)) < 2:
        raise ValueError("a bootstrap target needs at least two rows and two distinct values")
    rng = np.random.default_rng(SEED)
    needed = len(np.unique(target)) if kind in CLASSIFICATION else 2
    drawn = 0
    while drawn < RESAMPLES:
        rows = rng.integers(len(target), size=len(target))
        if len(np.unique(target[rows])) >= needed:
            drawn += 1
            yield rows
