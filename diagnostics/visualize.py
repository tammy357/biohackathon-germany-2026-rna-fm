"""Linked PCA/UMAP views: same RNA coordinates, different metadata colours.

PCA/scaling are fitted on train. UMAP is descriptive on the selected rows;
its coordinates must not be used as independently evaluated probe inputs.
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from diagnostics.common import arguments, load, save
from diagnostics.features import properties


def project(bundle, max_points=3000, seed=0, neighbors=15, min_dist=0.1, with_umap=True, sample_seed=0):
    scaler = StandardScaler().fit(bundle["vectors"]["train"])
    train = scaler.transform(bundle["vectors"]["train"])
    dimensions = min(50, *train.shape)
    if dimensions < 2:
        raise ValueError("visualization needs at least two training rows and embedding dimensions")
    # Keep preprocessing fixed while varying the UMAP layout seed.
    pca = PCA(n_components=dimensions, svd_solver="randomized", random_state=0).fit(train)
    metadata, vectors = [], []
    for split, rows in bundle["tables"].items():
        table = rows.copy()
        table["split"] = split
        props = properties(rows, bundle["info"]["seq_col"])
        # Prefix derived properties to preserve the source metadata unchanged.
        for col in props:
            table["property:" + col] = props[col].to_numpy()
        metadata.append(table)
        vectors.append(bundle["vectors"][split])
    metadata = pd.concat(metadata, ignore_index=True)
    x = np.concatenate(vectors)
    if max_points < 4:
        raise ValueError("--max-points must be at least 4")
    selected = np.sort(np.random.default_rng(sample_seed).choice(len(x), min(max_points, len(x)), replace=False))
    table = metadata.iloc[selected].reset_index(drop=True)
    reduced = pca.transform(scaler.transform(x[selected]))
    table["pca_1"], table["pca_2"] = reduced[:, 0], reduced[:, 1]
    if with_umap:
        from umap import UMAP
        n = min(neighbors, len(table) - 1)
        if n < 2 or not 0 <= min_dist <= 1:
            raise ValueError("UMAP needs neighbors >= 2 and min_dist between 0 and 1")
        import inspect
        layout = {"compatibility_layout": True} if "compatibility_layout" in inspect.signature(UMAP).parameters else {}
        xy = UMAP(n_components=2, n_neighbors=n, min_dist=min_dist, random_state=seed,
                  n_jobs=1, init="random", **layout).fit_transform(reduced)
        table["umap_1"], table["umap_2"] = xy[:, 0], xy[:, 1]
    return table, pca.explained_variance_ratio_.tolist()


def plot(table, colours, folder, limits=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = {}
    limits = limits or {}
    for method in ("pca", "umap"):
        if method + "_1" not in table:
            continue
        fig, axes = plt.subplots(1, len(colours), figsize=(5 * len(colours), 4), squeeze=False)
        for ax, col in zip(axes.flat, colours):
            values = table[col]
            if pd.api.types.is_numeric_dtype(values) and values.nunique() > 10:
                points = ax.scatter(table[method+"_1"], table[method+"_2"], c=values,
                                    s=7, alpha=.7, cmap="viridis",
                                    vmin=limits.get(col, (None, None))[0],
                                    vmax=limits.get(col, (None, None))[1])
                fig.colorbar(points, ax=ax)
            else:
                categories = values.astype("string").fillna("<missing>")
                names = sorted(categories.unique())
                if len(names) > 30:
                    raise ValueError(f"{col}: too many categories to colour clearly")
                for i, name in enumerate(names):
                    mask = categories == name
                    colour = (plt.get_cmap("tab20")(i) if len(names) <= 20 else
                              plt.get_cmap("gist_ncar")(i / max(1, len(names)-1)))
                    ax.scatter(table.loc[mask, method+"_1"], table.loc[mask, method+"_2"],
                               s=7, alpha=.7, label=name, color=colour)
                ax.legend(fontsize=6, markerscale=2)
            title = {"label": "Target (dataset label)", "property:gc": "GC fraction",
                     "property:length": "log10 length (nt)", "split": "Dataset split"}.get(col, col)
            ax.set(title=title, xlabel=method.upper()+" 1", ylabel=method.upper()+" 2")
        fig.tight_layout()
        path = folder / f"{method}.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        files[path.name] = path
    return files


def main():
    parser = arguments(__doc__)
    parser.add_argument("--colours", nargs="+", default=None, help="metadata columns to colour")
    parser.add_argument("--max-points", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sample-seed", type=int, default=0,
                        help="point sampling, independent of the UMAP layout seed")
    parser.add_argument("--colour-limit", nargs=3, action="append", default=[],
                        metavar=("COLUMN", "MIN", "MAX"), help="fixed numeric colour range; repeat per column")
    parser.add_argument("--neighbors", type=int, default=15)
    parser.add_argument("--min-dist", type=float, default=.1)
    parser.add_argument("--pca-only", action="store_true")
    args = parser.parse_args()
    bundle = load(args)
    table, explained = project(bundle, args.max_points, args.seed, args.neighbors,
                               args.min_dist, not args.pca_only, args.sample_seed)
    colours = args.colours or [bundle["info"]["label_col"], "property:gc", "property:length", "split"]
    missing = set(colours) - set(table)
    if missing:
        raise ValueError(f"unknown colour columns: {sorted(missing)}")
    limits = {column: (float(lo), float(hi)) for column, lo, hi in args.colour_limit}
    if any(column not in colours or not lo < hi for column, (lo, hi) in limits.items()):
        raise ValueError("colour limits need a plotted column and MIN < MAX")
    with tempfile.TemporaryDirectory() as work:
        artifacts = {"coordinates.tsv": table, **plot(table, colours, Path(work), limits)}
        save(args, bundle, "visualize", [], extra={"pca_explained_variance": explained,
             "umap_is_descriptive": True}, artifacts=artifacts)


if __name__ == "__main__":
    main()
