"""Layer by layer: a trained model against its own untrained copies.

The question: does a probe read more from a trained model's embeddings than
from the same architecture with random weights, and at which layer?

Run it from the repository root, once shared.embed has cached the
sequence-level embeddings of every layer (--layers all) for each model and for
its random-weight controls (--random-seed), as run.sh next to this file does:

    uv run python -m explorations.layer_controls.layer_controls \
        --datasets vexseq_psi --models rna_fm:default structrfm:mean --seeds 20

For each dataset, model, variant and layer it fits the probe of
diagnostics/PROBE.md with the functions of shared.probe: features standardised
with the train split, alpha chosen on the validation split, one score on the
test split. The variants are the trained model (rna_fm:default) and its
random-weight controls (default@random0, default@random1, ...). The probe is
fitted on the embedding alone, and on the embedding next to the QC features
("joint", as diagnostics.residual does).

Intervals resample the test split 1,000 times with shared.probe.resamples:
whole groups where the dataset declares group_col (the exons of the Vex-seq
datasets), rows otherwise. Every predictor of a dataset is scored on the same
resamples, so differences are paired.

What it reports, for each dataset and model:
- By layer: the trained model's score, the scores of its untrained copies, and
  the trained score minus the mean of the copies. The interval of that
  difference resamples the test split and the copies together. This table
  describes: with one test split and many layers, it tests nothing.
- For the layer chosen on the validation split, separately for the trained
  model and for each copy: the same comparison, once. This is the test.
- Between the models at their last layer, the references (--references, for
  example kmer:default) and the QC-feature baseline: paired differences with a
  two-sided bootstrap p-value, Holm-corrected over a dataset's comparisons.
- The smallest difference that the test split can detect (80% power, 5%
  two-sided), from the bootstrap standard error of each difference, and the
  number of groups that a test split would need for a difference of 0.05 and
  of 0.10.

It writes scores.tsv, layers.tsv, comparisons.tsv, power.tsv, run.json,
predictions.npz and bootstrap.npz to --out. predictions.npz holds every
probe's validation and test predictions (as float32), with the labels and
groups, so any other statistic can be computed later without the embeddings.
"""

import os

# One numerical thread per process, set before numpy loads: the work is spread
# over forked worker processes (--jobs).
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import importlib.metadata
import json
import multiprocessing
import platform
import subprocess
import sys
import time
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from shared.cache import available_layers, load_embeddings, random_variant
from shared.data import ROOT, data_root, get_dataset_info, load_dataset
from shared.probe import (ALPHAS, CLASSIFICATION, LABEL_KINDS, MAX_ITER, METRICS, codes, fit,
                          predict, probe, resamples, score, standardise)
from shared.qc_features import qc_features

COLLECTION = "denbi-rna-fm"
SPLITS = ("train", "val", "test")
FEATURES = ("embedding", "joint")
BASELINE = "qc_features"
# The smallest detectable difference: 5% two-sided, 80% power.
Z = 1.959964 + 0.841621
TARGET_DIFFERENCES = (0.05, 0.10)
CONTEXT = {}  # per dataset; filled before the worker processes are forked


def parse(spec):
    """rna_fm or structrfm:mean as (model, variant)."""
    model, _, variant = spec.partition(":")
    return model, variant or "default"


def name_of(model, variant):
    return model if variant == "default" else f"{model}:{variant}"


def last_layer(model, variant):
    layers = available_layers(model, variant)
    return None if layers == [None] else max(layers)


def context(dataset):
    """What every probe of a dataset shares: the labelled rows, the labels, the
    groups, the QC features and the bootstrap resamples of the test split."""
    info = get_dataset_info(COLLECTION, dataset)
    if not set(SPLITS) <= set(info["splits"]):
        sys.exit(f"{dataset}: this analysis needs the splits train, val and test")
    kind = LABEL_KINDS[info["task_type"]]
    if kind == "multiclass":
        sys.exit(f"{dataset}: multi-class labels are not supported here")
    seq_cols = [info["seq_col"]] if isinstance(info["seq_col"], str) else list(info["seq_col"])
    tables, mask = {}, {}
    for split in SPLITS:
        rows = load_dataset(COLLECTION, dataset, split)
        # The rows with a label, as diagnostics.common.labelled keeps them.
        label = rows[info["label_col"]]
        keep = label.notna().to_numpy(copy=True)
        if kind == "continuous":
            keep &= np.isfinite(pd.to_numeric(label, errors="raise").to_numpy(dtype=float))
        mask[split], tables[split] = keep, rows.loc[keep].reset_index(drop=True)
    labels = {split: table[info["label_col"]].to_numpy() for split, table in tables.items()}
    if kind in CLASSIFICATION:
        classes = np.unique(labels["train"])
        y = {split: codes(classes, label) for split, label in labels.items()}
    else:
        y = {split: np.asarray(label, dtype=float) for split, label in labels.items()}
    groups, column = None, info.get("group_col")
    if column:
        groups = {split: table[column].astype(str).to_numpy() for split, table in tables.items()}
    test_groups = None if groups is None else groups["test"]
    return {"dataset": dataset, "kind": kind, "metric": METRICS[kind][0], "mask": mask, "y": y,
            "groups": groups, "unit": column or "row",
            "n_units": len(y["test"]) if groups is None else len(np.unique(test_groups)),
            "qc": qc_features(tables, seq_cols),
            "ids": {split: table["id"].astype(str).to_numpy() for split, table in tables.items()},
            "draws": list(resamples(kind, y["test"], test_groups)),
            "row_draws": None if groups is None else list(resamples(kind, y["test"])),
            "dropped": {split: int((~keep).sum()) for split, keep in mask.items()}}


def as_scored(kind, prediction):
    """A stored prediction as shared.probe.score takes it. For a binary label,
    the stored column is the probability of the positive class."""
    return np.column_stack([1 - prediction, prediction]) if kind == "binary" else prediction


def bootstrap(ctx, prediction, draws=None):
    """The score of a test prediction on each resample of the test split."""
    y, prediction = ctx["y"]["test"], as_scored(ctx["kind"], prediction)
    return np.array([score(ctx["metric"], y[rows], prediction[rows])
                     for rows in (ctx["draws"] if draws is None else draws)])


def evaluate(ctx, x):
    """The probe that shared.probe.probe() fits on the features x, {split:
    array}: standardised with train, alpha chosen on val, scored on test. It
    keeps what probe() doesn't return: the validation score and predictions.
    None if no alpha gives a defined validation score (constant features)."""
    kind, y = ctx["kind"], ctx["y"]
    x_train, x_val, x_test = standardise(x["train"], x["val"], x["test"])
    best = None
    for alpha in ALPHAS:
        estimator = fit(kind, x_train, y["train"], alpha)
        value = score(ctx["metric"], y["val"], predict(kind, estimator, x_val))
        if not np.isnan(value) and (best is None or value > best[0]):  # the first best, as np.nanargmax
            best = (value, alpha, estimator)
    if best is None:
        return None
    value, alpha, estimator = best
    val, test = predict(kind, estimator, x_val), predict(kind, estimator, x_test)
    if kind == "binary":
        val, test = val[:, 1], test[:, 1]
    return {"alpha": float(alpha), "val_score": float(value),
            "test_score": float(score(ctx["metric"], y["test"], as_scored(kind, test))),
            "val": val, "test": test, "boot": bootstrap(ctx, test).astype(np.float32),
            "converged": bool(kind not in CLASSIFICATION or np.max(estimator.n_iter_) < MAX_ITER)}


def run_task(task):
    """One worker's job: the probes of one cached embedding."""
    dataset, model, variant, layer = task
    ctx = CONTEXT[dataset]
    record = {"dataset": dataset, "model": model, "variant": variant, "layer": layer}
    try:
        x = {split: np.asarray(load_embeddings(model, variant, COLLECTION, dataset, split,
                                               layer=-1 if layer is None else layer)[1],
                               dtype=float)[ctx["mask"][split]] for split in SPLITS}
    except (ValueError, FileNotFoundError, KeyError) as error:
        record["missing"] = str(error).splitlines()[0][-160:]
        return record
    if not all(np.isfinite(values).all() for values in x.values()):
        record["missing"] = "the embedding has NaN or infinity"
        return record
    record["dimensions"] = int(x["train"].shape[1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # constant predictions, slow solvers: the scores record them
        record["embedding"] = evaluate(ctx, x)
        record["joint"] = evaluate(ctx, {split: np.hstack([x[split], ctx["qc"][split]])
                                         for split in SPLITS})
    return record


def result(grid, dataset, model, variant, layer, features="embedding"):
    record = grid.get((dataset, model, variant, layer))
    return None if record is None or "missing" in record else record.get(features)


def chosen_on_val(grid, dataset, model, variant, layers, features):
    """The layer with the best validation score, and its result: (layer, result),
    or (None, None) if the variant isn't cached. Ties go to the lower layer."""
    best = (None, None)
    for layer in layers:
        found = result(grid, dataset, model, variant, layer, features)
        if found is not None and (best[1] is None or found["val_score"] > best[1]["val_score"]):
            best = (layer, found)
    return best


def interval(values):
    return tuple(np.nanpercentile(values, [2.5, 97.5]))


def describe(trained, copies, baseline):
    """One row of layers.tsv: the trained model, its untrained copies, and the
    differences. The interval of trained minus the copies' mean resamples the
    test split's units and the copies together."""
    row = {"n_copies": len(copies)}
    if trained is not None:
        low, high = interval(trained["boot"])
        gap = trained["boot"] - baseline["boot"]
        row.update(trained=trained["test_score"], trained_ci_low=low, trained_ci_high=high,
                   trained_val=trained["val_score"], trained_alpha=trained["alpha"],
                   trained_minus_qc=trained["test_score"] - baseline["test_score"],
                   trained_minus_qc_ci_low=interval(gap)[0], trained_minus_qc_ci_high=interval(gap)[1])
    if copies:
        scores = np.array([copy["test_score"] for copy in copies])
        boots = np.stack([copy["boot"] for copy in copies]).astype(float)  # (copies, resamples)
        gap = boots.mean(axis=0) - baseline["boot"]
        row.update(copies_mean=np.nanmean(scores), copies_median=np.nanmedian(scores),
                   copies_min=np.nanmin(scores), copies_max=np.nanmax(scores),
                   copies_sd=np.nanstd(scores, ddof=1) if len(copies) > 1 else np.nan,
                   copies_minus_qc=np.nanmean(scores) - baseline["test_score"],
                   copies_minus_qc_ci_low=interval(gap)[0], copies_minus_qc_ci_high=interval(gap)[1])
        if trained is not None:
            count = boots.shape[1]
            draw = np.random.default_rng(0).integers(len(copies), size=(count, len(copies)))
            gap = trained["boot"] - boots[draw, np.arange(count)[:, None]].mean(axis=1)
            at_least = int((scores >= trained["test_score"]).sum())
            low, high = np.nanpercentile(trained["boot"][None, :] - boots, [2.5, 97.5], axis=1)
            row.update(difference=trained["test_score"] - np.nanmean(scores),
                       difference_ci_low=interval(gap)[0], difference_ci_high=interval(gap)[1],
                       difference_se=np.nanstd(gap, ddof=1),
                       copies_at_least_trained=at_least, p_rank=(1 + at_least) / (len(copies) + 1),
                       trained_clearly_higher=int((low > 0).sum()),
                       trained_clearly_lower=int((high < 0).sum()))
    return row


def two_sided(values):
    """A bootstrap p-value of a difference against zero."""
    values = values[~np.isnan(values)]
    return float(min(1, max(2 * min((values <= 0).mean(), (values >= 0).mean()), 1 / (len(values) + 1))))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty(len(p))
    out[order] = np.minimum(adjusted, 1)
    return out


def unit_draws(ctx, size, count=1000, seed=1):
    """Resamples of the test split with `size` units (groups, or rows) each,
    drawn as shared.probe.resamples draws them."""
    y, kind = ctx["y"]["test"], ctx["kind"]
    members = None
    if ctx["groups"] is not None:
        groups = ctx["groups"]["test"]
        order = np.argsort(groups, kind="stable")
        members = np.split(order, np.flatnonzero(groups[order][1:] != groups[order][:-1]) + 1)
    rng = np.random.default_rng(seed)
    needed = len(np.unique(y)) if kind in CLASSIFICATION else 2
    draws = []
    while len(draws) < count:
        if members is None:
            rows = rng.integers(len(y), size=size)
        else:
            rows = np.concatenate([members[i] for i in rng.integers(len(members), size=size)])
        if len(np.unique(y[rows])) >= needed:
            draws.append(rows)
    return draws


def power_row(ctx, comparison, gap):
    """The smallest difference detectable with the test split's units, and the
    units needed for the target differences, from a difference's bootstrap
    distribution: the standard error falls with the square root of the units."""
    se = float(np.nanstd(gap, ddof=1))
    row = {"dataset": ctx["dataset"], "comparison": comparison, "metric": ctx["metric"],
           "unit": ctx["unit"], "n_units": ctx["n_units"], "se": se, "detectable_difference": Z * se}
    for target in TARGET_DIFFERENCES:
        row[f"units_needed_for_{target:.2f}"] = int(np.ceil(ctx["n_units"] * (Z * se / target) ** 2))
    return row


def show(value, width=6):
    return f"{value:{width}.3f}" if value is not None and np.isfinite(value) else " " * (width - 3) + "nan"


def git(*command):
    done = subprocess.run(["git", "-c", f"safe.directory={ROOT.as_posix()}", *command],
                          cwd=ROOT, capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--models", nargs="+", required=True,
                        help="model or model:variant; each is compared with its random-weight controls")
    parser.add_argument("--references", nargs="*", default=[],
                        help="model or model:variant, trained, last layer: for the comparison between models")
    parser.add_argument("--seeds", type=int, default=20,
                        help="look for the controls of seeds 0 to SEEDS-1; a seed that isn't cached is left out")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--jobs", type=int, default=min(os.cpu_count() or 1, 24))
    args = parser.parse_args()
    out = (args.out or data_root() / "layer_controls").resolve()
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    specs, references = [parse(s) for s in args.models], [parse(s) for s in args.references]

    grid, tasks = {}, []
    for dataset in args.datasets:
        ctx = CONTEXT[dataset] = context(dataset)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            grid[(dataset, BASELINE, "default", None)] = {"embedding": evaluate(ctx, ctx["qc"])}
        for model, variant in specs:
            for name in [variant] + [random_variant(variant, seed) for seed in range(args.seeds)]:
                tasks += [(dataset, model, name, layer) for layer in available_layers(model, variant)]
        tasks += [(dataset, model, variant, last_layer(model, variant)) for model, variant in references]
    tasks = list(dict.fromkeys(tasks))
    print(f"{len(tasks)} cached embeddings to look for, {args.jobs} processes", flush=True)
    with multiprocessing.get_context("fork").Pool(args.jobs) as pool:
        for done, record in enumerate(pool.imap_unordered(run_task, tasks), 1):
            grid[(record["dataset"], record["model"], record["variant"], record["layer"])] = record
            if done % 100 == 0 or done == len(tasks):
                print(f"  {done} of {len(tasks)} ({time.time() - started:.0f} s)", flush=True)
    missing = [record for record in grid.values() if "missing" in record]

    scores, layer_rows, comparison_rows, power_rows, found_seeds = [], [], [], [], {}
    predictions, boots = {}, {}
    for (dataset, model, variant, layer), record in grid.items():
        ctx = CONTEXT[dataset]
        for features in FEATURES:
            found = None if "missing" in record else record.get(features)
            if found is None:
                continue
            low, high = interval(found["boot"])
            scores.append({"dataset": dataset, "model": model, "variant": variant,
                           "layer": "" if layer is None else layer, "features": features,
                           "dimensions": record.get("dimensions", ctx["qc"]["train"].shape[1]),
                           "metric": ctx["metric"], "alpha": found["alpha"],
                           "val_score": found["val_score"], "test_score": found["test_score"],
                           "ci_low": low, "ci_high": high, "unit": ctx["unit"],
                           "n_units": ctx["n_units"], "n_train": len(ctx["y"]["train"]),
                           "n_val": len(ctx["y"]["val"]), "n_test": len(ctx["y"]["test"]),
                           "converged": found["converged"]})
            key = f"{dataset}|{model}|{variant}|{'none' if layer is None else layer}|{features}"
            predictions[f"{key}|val"] = found["val"].astype(np.float32)
            predictions[f"{key}|test"] = found["test"].astype(np.float32)
            boots[key] = found["boot"]
    for dataset in args.datasets:
        ctx = CONTEXT[dataset]
        for split in ("val", "test"):
            predictions[f"{dataset}|y|{split}"] = ctx["y"][split]
            # as fixed-width text, which np.load reads without pickle
            predictions[f"{dataset}|id|{split}"] = np.asarray(ctx["ids"][split], dtype=str)
            if ctx["groups"] is not None:
                predictions[f"{dataset}|group|{split}"] = np.asarray(ctx["groups"][split], dtype=str)

    for dataset in args.datasets:
        ctx = CONTEXT[dataset]
        baseline = grid[(dataset, BASELINE, "default", None)]["embedding"]
        low, high = interval(baseline["boot"])
        print(f"\n######## {dataset}: {ctx['metric']} on test, {len(ctx['y']['test'])} rows"
              + (f" from {ctx['n_units']} groups ({ctx['unit']}); intervals resample groups"
                 if ctx["groups"] is not None else "; intervals resample rows"))
        print(f"QC-feature baseline {show(baseline['test_score'])} [{show(low)}, {show(high)}]")

        # the trained model against its untrained copies
        chosen = {}
        for model, variant in specs:
            layers = available_layers(model, variant)
            copies_cached = [seed for seed in range(args.seeds)
                             if any(result(grid, dataset, model, random_variant(variant, seed), layer)
                                    is not None for layer in layers)]
            found_seeds[f"{dataset}|{name_of(model, variant)}"] = copies_cached
            for features in FEATURES:
                rows = []
                for layer in layers:
                    trained = result(grid, dataset, model, variant, layer, features)
                    copies = [c for c in (result(grid, dataset, model, random_variant(variant, seed),
                                                 layer, features) for seed in copies_cached)
                              if c is not None and np.isfinite(c["test_score"])]
                    rows.append({"layer": "" if layer is None else layer, "trained_layer": layer,
                                 **describe(trained, copies, baseline)})
                trained_layer, trained = chosen_on_val(grid, dataset, model, variant, layers, features)
                picks = [chosen_on_val(grid, dataset, model, random_variant(variant, seed), layers,
                                       features) for seed in copies_cached]
                picks = [(layer, c) for layer, c in picks if c is not None and np.isfinite(c["test_score"])]
                final = {"layer": "chosen on val", "trained_layer": trained_layer,
                         "copies_layers": " ".join(str(layer) for layer, _ in picks),
                         **describe(trained, [c for _, c in picks], baseline)}
                rows.append(final)
                for row in rows:
                    layer_rows.append({"dataset": dataset, "model": name_of(model, variant),
                                       "features": features, "metric": ctx["metric"],
                                       "unit": ctx["unit"], "n_units": ctx["n_units"], **row})
                if features == "embedding":
                    chosen[(model, variant)] = (trained, [c for _, c in picks])
                    if trained is not None and "difference_se" in final:
                        count = len(ctx["draws"])
                        stack = np.stack([c["boot"] for _, c in picks]).astype(float)
                        draw = np.random.default_rng(0).integers(len(picks), size=(count, len(picks)))
                        power_rows.append(power_row(
                            ctx, f"{name_of(model, variant)} minus its untrained copies (layers chosen on val)",
                            trained["boot"] - stack[draw, np.arange(count)[:, None]].mean(axis=1)))
                title = "embedding" if features == "embedding" else "embedding and QC features (joint)"
                print(f"\n{dataset} · {name_of(model, variant)} · probe on the {title} · "
                      f"{len(copies_cached)} untrained copies")
                print(" layer   trained [95% interval]     untrained: median [min, max]   "
                      "trained - untrained mean [95%]   copies >= trained")
                for row in rows:
                    label = f"{row['layer']:>5}" if row["layer"] != "chosen on val" else "  val"
                    line = (f" {label}   {show(row.get('trained'))} [{show(row.get('trained_ci_low'))}, "
                            f"{show(row.get('trained_ci_high'))}]")
                    if row["n_copies"]:
                        line += (f"    {show(row['copies_median'])} [{show(row['copies_min'])}, "
                                 f"{show(row['copies_max'])}]")
                    if "difference" in row:
                        line += (f"         {show(row['difference'])} [{show(row['difference_ci_low'])}, "
                                 f"{show(row['difference_ci_high'])}]         "
                                 f"{row['copies_at_least_trained']:2d} of {row['n_copies']}")
                    if row["layer"] == "chosen on val":
                        line += (f"   (trained: layer {row['trained_layer']}; rank p = "
                                 f"{row['p_rank']:.3f})" if "p_rank" in row
                                 else f"   (trained: layer {row['trained_layer']})")
                    print(line)

        # between the models at their last layer, the references and the baseline
        players = {BASELINE: baseline}
        for model, variant in references + specs:
            found = result(grid, dataset, model, variant, last_layer(model, variant))
            if found is not None:
                players[name_of(model, variant)] = found
        rows = []
        for first, second in combinations(players, 2):
            a, b = players[first], players[second]
            gap = a["boot"].astype(float) - b["boot"]
            row = {"dataset": dataset, "comparison": f"{first} minus {second}", "metric": ctx["metric"],
                   "difference": a["test_score"] - b["test_score"], "unit": ctx["unit"],
                   "n_units": ctx["n_units"], "ci_low": interval(gap)[0], "ci_high": interval(gap)[1],
                   "p": two_sided(gap)}
            if ctx["row_draws"] is not None:
                by_row = bootstrap(ctx, a["test"], ctx["row_draws"]) - bootstrap(ctx, b["test"], ctx["row_draws"])
                row.update(row_ci_low=interval(by_row)[0], row_ci_high=interval(by_row)[1])
            rows.append(row)
            power_rows.append(power_row(ctx, f"{first} minus {second} (last layer)", gap))
        if rows:
            for row, adjusted in zip(rows, holm([row["p"] for row in rows])):
                row["p_holm"] = float(adjusted)
            comparison_rows += rows
            print(f"\n{dataset} · between the models (trained, last layer), paired on the test split")
            for row in rows:
                by_row = (f"  by row [{show(row['row_ci_low'])}, {show(row['row_ci_high'])}]"
                          if "row_ci_low" in row else "")
                print(f" {row['comparison']:40} {show(row['difference'])} "
                      f"[{show(row['ci_low'])}, {show(row['ci_high'])}]{by_row}  "
                      f"p={row['p']:.3f}  p_holm={row['p_holm']:.3f}")

        # checks: the same probe as shared.probe.probe(), and the square-root law of the power rows
        model, variant = specs[0]
        mine = result(grid, dataset, model, variant, last_layer(model, variant))
        if mine is not None:
            x = {split: np.asarray(load_embeddings(model, variant, COLLECTION, dataset, split)[1],
                                   dtype=float)[ctx["mask"][split]] for split in SPLITS}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                theirs = probe(ctx["kind"], *((x[split], ctx["y"][split]) for split in SPLITS),
                               groups=ctx["groups"])
            same = (theirs["alpha"] == mine["alpha"] and np.allclose(
                theirs["scores"][ctx["metric"]], (mine["test_score"], *interval(mine["boot"])), atol=1e-6))
            print(f"\ncheck: {name_of(model, variant)}, last layer, equals shared.probe.probe(): {same}")
            sizes = sorted({max(4, ctx["n_units"] // 4), ctx["n_units"] // 2, ctx["n_units"]})
            base = None
            for size in reversed(sizes):
                draws = unit_draws(ctx, size)
                se = float(np.nanstd(bootstrap(ctx, mine["test"], draws)
                                     - bootstrap(ctx, baseline["test"], draws), ddof=1))
                base = base or (size, se)
                print(f"check: {name_of(model, variant)} minus {BASELINE}, {size:5d} {ctx['unit']}s drawn: "
                      f"standard error {se:.4f}, square-root law from {base[0]} gives "
                      f"{base[1] * np.sqrt(base[0] / size):.4f}")

    if power_rows:
        print("\n######## What the test splits can detect (80% power, 5% two-sided)")
        for row in power_rows:
            needed = ", ".join(f"{target:.2f}: {row[f'units_needed_for_{target:.2f}']:,}"
                               for target in TARGET_DIFFERENCES)
            print(f" {row['dataset']:19} {row['comparison'][:70]:70} {row['n_units']:5d} {row['unit']}s: "
                  f"differences from {row['detectable_difference']:.3f}; {row['unit']}s needed for {needed}")

    pd.DataFrame(scores).sort_values(["dataset", "model", "variant", "features", "layer"],
                                     key=lambda column: column.astype(str)).to_csv(
        out / "scores.tsv", sep="\t", index=False)
    pd.DataFrame(layer_rows).to_csv(out / "layers.tsv", sep="\t", index=False)
    pd.DataFrame(comparison_rows).to_csv(out / "comparisons.tsv", sep="\t", index=False)
    pd.DataFrame(power_rows).to_csv(out / "power.tsv", sep="\t", index=False)
    np.savez_compressed(out / "predictions.npz", **predictions)
    np.savez_compressed(out / "bootstrap.npz", **boots)
    versions = {}
    for package in ("numpy", "pandas", "scipy", "scikit-learn"):
        versions[package] = importlib.metadata.version(package)
    (out / "run.json").write_text(json.dumps({
        "commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain")),
        "settings": {**vars(args), "out": str(out)}, "python": platform.python_version(),
        "packages": versions, "probes": len(scores), "seeds_cached": found_seeds,
        "rows_without_a_label": {d: CONTEXT[d]["dropped"] for d in args.datasets},
        "not_cached": sorted({f"{r['dataset']} {r['model']} {r['variant']}: {r['missing']}"
                              for r in missing})[:200],
        "elapsed_seconds": round(time.time() - started)}, indent=2) + "\n")
    print(f"\n{len(scores)} probes; {len(missing)} embeddings were not cached (run.json lists them)")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
