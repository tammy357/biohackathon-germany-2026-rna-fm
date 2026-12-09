"""Variant effects, two ways, against measured splicing effects, with the
statistics to read them. Run it from the repository root, in the environment
of the model it scores, structRFM or RNA-FM:

    uv run --project models/structrfm python explorations/variant_effects/variant_effects.py
    uv run --project models/rna_fm python explorations/variant_effects/variant_effects.py --model rna_fm

Part A, embedding shift (no model run): for each Vex-seq variant, the distance
between its cached embedding and its exon's reference's, against the measured
|ΔPSI|. For the model, and in the structRFM run for the kmer control too,
whichever is cached.

Part B, zero-shot masked-LM score (runs the model): the masked-marginal rule
that issue #75 gives. Mask each mutated position in turn inside the variant's
own sequence, and sum log p(variant base) - log p(reference base) over the
mutated positions. On rnagym_splicing_fitness, per assay, and on the Vex-seq
substitutions against ΔPSI. The control is the untrained twin: the model's
architecture with random weights, over several seeds.

Statistics:
- Every Spearman correlation has a 95% bootstrap interval: over exons for
  Vex-seq, whose constructs are not independent within an exon, and over rows
  for RNAGym.
- Every correlation has a two-sided p-value against zero: a permutation test
  for RNAGym (10,000 shuffles of the scores), and the exon bootstrap for
  Vex-seq (twice the share of resamples on the far side of zero).
- The model against the GC floor is a paired bootstrap of the difference, on
  the same rows.
- The p-values of the tests of a model (not the floors, not the twins) are
  Holm-corrected together, as one family, in the column p_holm.

It prints the table and writes it to variant_effects_results.tsv, and every
variant's scores to variant_effects_scores.tsv, in the data root (HACKATHON_DATA,
or data/). The RNA-FM run's files end in _rna_fm.tsv.
"""

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

COLLECTION = "denbi-rna-fm"
ROOT = Path(os.environ.get("HACKATHON_DATA") or "data")  # as shared.data.data_root()
DATA = ROOT / COLLECTION
CACHE = ROOT / "cache"
MODEL = "heqin-zhu/structRFM"
REVISION = "5fca714bd82815c65a83d12d008a7b217ae57224"  # as models/structrfm/adapter.py
RNA_FM = ("cuhkaih/rnafm", "RNA-FM_pretrained.pth",
          "91d4a46d28d8054a7b429955e8fc0c253ba0afd6")  # as models/rna_fm/adapter.py
# The models whose cached embeddings part A reads, by the model of the run.
SHIFT_MODELS = {"structrfm": ("structrfm", "kmer"), "rna_fm": ("rna_fm",)}
# A sequence that both models encode as one token per nucleotide.
CHECK = "GAUCCAGAUCUAACUUGGGG"
TWIN_SEEDS = (0, 1, 2, 3, 4)
RESAMPLES = 2000
PERMUTATIONS = 10000
RNG = np.random.default_rng(0)
ROWS = []
SCORES = []


def ranks(x):
    return pd.Series(np.asarray(x, float)).rank().to_numpy()


def spearman(x, y):
    x, y = ranks(x), ranks(y)
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def draws(n, groups=None):
    """Bootstrap resamples of n rows: of rows, or of whole groups."""
    if groups is None:
        for _ in range(RESAMPLES):
            yield RNG.integers(0, n, n)
    else:
        members = [np.flatnonzero(np.asarray(groups) == g) for g in pd.unique(groups)]
        for _ in range(RESAMPLES):
            yield np.concatenate([members[i] for i in RNG.integers(0, len(members), len(members))])


def two_sided(values):
    """A bootstrap p-value against zero: twice the share of resamples on the
    far side of zero, and at least 1 / (resamples + 1)."""
    values = np.asarray(values)[~np.isnan(values)]
    share = min((values <= 0).mean(), (values >= 0).mean())
    return float(max(2 * share, 1 / (len(values) + 1)))


def permutation_p(x, y):
    """A two-sided permutation p-value of the Spearman correlation."""
    x, y = ranks(x), ranks(y)
    x, y = (x - x.mean()) / x.std(), (y - y.mean()) / y.std()
    observed = abs(float(x @ y) / len(x))
    hits = sum(abs(float(RNG.permutation(x) @ y) / len(x)) >= observed
               for _ in range(PERMUTATIONS))
    return (hits + 1) / (PERMUTATIONS + 1)


def report(part, dataset, subset, predictor, target, x, y, groups=None, family=True):
    """One correlation with its interval and p-value. family says whether its
    p-value joins the Holm correction."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    resampled = [spearman(x[d], y[d]) for d in draws(len(x), groups)]
    low, high = np.nanpercentile(resampled, [2.5, 97.5])
    value = spearman(x, y)
    if np.isnan(value):
        p = float("nan")
    elif groups is None:
        p = permutation_p(x, y)
    else:
        p = two_sided(resampled)
    ROWS.append({"part": part, "dataset": dataset, "subset": subset, "predictor": predictor,
                 "target": target, "n": len(x), "spearman": value, "ci_low": low,
                 "ci_high": high, "p": p, "test": "exon bootstrap" if groups is not None
                 else "permutation", "family": family})
    print(f"{part} {dataset:24} {subset:22} {predictor:34} vs {target:9} n={len(x):5d}  "
          f"{value:6.3f} [{low:6.3f}, {high:6.3f}]  p={p:.4f}", flush=True)
    return value


def report_difference(part, dataset, subset, first, second, target, x1, x2, y, groups=None):
    """The first predictor's Spearman minus the second's, bootstrapped paired."""
    x1, x2, y = (np.asarray(v, float) for v in (x1, x2, y))
    resampled = [spearman(x1[d], y[d]) - spearman(x2[d], y[d]) for d in draws(len(y), groups)]
    low, high = np.nanpercentile(resampled, [2.5, 97.5])
    value = spearman(x1, y) - spearman(x2, y)
    ROWS.append({"part": part, "dataset": dataset, "subset": subset,
                 "predictor": f"{first} minus {second}", "target": target, "n": len(y),
                 "spearman": value, "ci_low": low, "ci_high": high, "p": two_sided(resampled),
                 "test": "paired bootstrap", "family": True})
    print(f"{part} {dataset:24} {subset:22} {first + ' minus ' + second:34} vs {target:9} "
          f"n={len(y):5d}  {value:6.3f} [{low:6.3f}, {high:6.3f}]  p={ROWS[-1]['p']:.4f}",
          flush=True)


def holm(p):
    """Holm-adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty(len(p))
    out[order] = np.minimum(adjusted, 1)
    return out


def vexseq_pairs():
    """Every Vex-seq variant that has a reference, with the reference's row
    position and the measured ΔPSI (variant minus its exon's reference)."""
    table = pd.concat([pd.read_csv(DATA / f"vexseq_psi_{split}.csv.gz").assign(split=split)
                       for split in ("train", "val", "test")], ignore_index=True)
    table["sequence"] = table["sequence"].str.upper().str.replace("T", "U")
    reference = table[table["construct_type"] == "reference"].drop_duplicates("exon")
    reference = reference.set_index("exon")
    variants = table[(table["construct_type"] == "variant")
                     & table["exon"].isin(reference.index)].copy()
    variants["ref_id"] = reference.loc[variants["exon"], "id"].to_numpy()
    variants["ref_sequence"] = reference.loc[variants["exon"], "sequence"].to_numpy()
    variants["delta_psi"] = variants["label"] - reference.loc[variants["exon"], "label"].to_numpy()
    return table, variants


def keep_scores(dataset, ids, measured, **predictors):
    for name, values in predictors.items():
        SCORES.append(pd.DataFrame({"dataset": dataset, "id": np.asarray(ids),
                                    "measured": np.asarray(measured, float),
                                    "predictor": name, "score": np.asarray(values, float)}))


# ---------------------------------------------------------------- Part A


def embedding_shift(table, variants, models):
    for model in models:
        folder = CACHE / model / "default" / "sequence" / COLLECTION / "vexseq_psi" / "v1"
        vectors = {}
        try:
            for split in ("train", "val", "test"):
                with np.load(folder / split / "sequence" / "embeddings.npz") as npz:
                    vectors.update(zip(npz["id"].tolist(), npz["embedding"].astype(float)))
        except FileNotFoundError:
            print(f"A: no cached {model} embeddings of vexseq_psi: skipped "
                  f"(run shared.embed {model} {COLLECTION} vexseq_psi)")
            continue
        if not set(table["id"]) <= set(vectors):
            print(f"A: the {model} cache doesn't hold every row of vexseq_psi: skipped")
            continue
        a = np.stack([vectors[i] for i in variants["id"]])
        b = np.stack([vectors[i] for i in variants["ref_id"]])
        cosine = 1 - (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        effect = variants["delta_psi"].abs().to_numpy()
        test = (variants["split"] == "test").to_numpy()
        keep_scores("vexseq_psi", variants["id"], effect, **{f"{model} cosine distance": cosine})
        for subset, rows in (("all variants", np.ones(len(test), bool)), ("test variants", test)):
            report("A", "vexseq_psi", subset, f"{model} cosine distance", "|dPSI|", cosine[rows],
                   effect[rows], variants["exon"].to_numpy()[rows], family=subset == "test variants")


# ---------------------------------------------------------------- Part B


def load_structrfm():
    """structRFM, how to encode a sequence for it, and a function that gives
    an untrained twin for a seed."""
    import torch
    from transformers import AutoConfig, AutoModelForMaskedLM, AutoTokenizer

    torch.set_grad_enabled(False)
    model = AutoModelForMaskedLM.from_pretrained(MODEL, revision=REVISION).eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    vocab = tokenizer.get_vocab()
    missing = [t for t in ("A", "C", "G", "U", "[CLS]", "[SEP]", "[MASK]") if t not in vocab]
    if missing:
        sys.exit(f"the tokenizer has no token {missing}")

    def encode(sequence):
        return [vocab["[CLS]"]] + [vocab[base] for base in sequence] + [vocab["[SEP]"]]

    # The ids are built by hand, one token per nucleotide between [CLS] and
    # [SEP]. Check that against the tokenizer, called as the adapter does.
    its_own = tokenizer([f"[CLS]{CHECK}[SEP]"], add_special_tokens=True)["input_ids"][0]
    if its_own != encode(CHECK):
        sys.exit(f"the tokenizer encodes a sequence differently from one token per "
                 f"nucleotide: {tokenizer.convert_ids_to_tokens(its_own)}")
    config = AutoConfig.from_pretrained(MODEL, revision=REVISION)

    def twin(seed):
        torch.manual_seed(seed)
        return AutoModelForMaskedLM.from_config(config).eval()

    def logits(model, ids):
        return model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits

    return SimpleNamespace(name="structRFM", model=model, twin=twin, encode=encode,
                           logits=logits, mask=vocab["[MASK]"], base=vocab)


def load_rna_fm():
    """RNA-FM, loaded as its adapter loads it, with the same three things."""
    import fm
    import torch
    from huggingface_hub import hf_hub_download

    torch.set_grad_enabled(False)
    repo, filename, revision = RNA_FM
    path = hf_hub_download(repo_id=repo, filename=filename, revision=revision)
    # The checkpoint stores its training args as an argparse.Namespace.
    with torch.serialization.safe_globals([argparse.Namespace]):
        # The loader stops if the checkpoint lacks a weight of the prediction
        # head (lm_head), so the head that scores here is the trained one.
        model, alphabet = fm.pretrained.rna_fm_t12(model_location=path)
    return rna_fm_backend(model.eval(), alphabet)


def rna_fm_backend(model, alphabet):
    import torch

    base = alphabet.tok_to_idx  # a letter RNA-FM has no token for is a KeyError
    missing = [b for b in "ACGU" if b not in base]
    if missing:
        sys.exit(f"RNA-FM's alphabet has no token {missing}")

    def encode(sequence):
        return [alphabet.cls_idx] + [base[b] for b in sequence] + [alphabet.eos_idx]

    # As for structRFM: the ids by hand against the model's own batch converter.
    its_own = alphabet.get_batch_converter()([("0", CHECK)])[2][0].tolist()
    if its_own != encode(CHECK):
        sys.exit("RNA-FM's batch converter encodes a sequence differently from one token "
                 f"per nucleotide between <cls> and <eos>: {its_own}")

    def twin(seed):
        # The same class and arguments, without the checkpoint's weights: the
        # initialisation is the one the model's own code gives a new model.
        torch.manual_seed(seed)
        return type(model)(model.args, alphabet).eval()

    def logits(model, ids):
        return model(ids)["logits"]

    return SimpleNamespace(name="RNA-FM", model=model, twin=twin, encode=encode,
                           logits=logits, mask=alphabet.mask_idx, base=base)


LOADERS = {"structrfm": load_structrfm, "rna_fm": load_rna_fm}


def masked_marginal(model, backend, sequences, references, batch_size=128):
    """For each sequence, the sum over the positions where it differs from its
    reference of log p(its base) - log p(the reference's base), each read with
    that position masked in the sequence itself. Sequence and reference have
    the same length. model is the backend's model or one of its twins."""
    import torch

    jobs = []
    for row, (sequence, reference) in enumerate(zip(sequences, references)):
        if len(sequence) != len(reference):
            raise ValueError("a sequence and its reference differ in length")
        jobs += [(row, i) for i in range(len(sequence)) if sequence[i] != reference[i]]
    scores = np.zeros(len(sequences))
    by_length = {}  # a batch holds one length, so it needs no padding
    for job in jobs:
        by_length.setdefault(len(sequences[job[0]]), []).append(job)
    for same_length in by_length.values():
        for start in range(0, len(same_length), batch_size):
            batch = same_length[start:start + batch_size]
            ids = torch.tensor([backend.encode(sequences[row]) for row, _ in batch])
            rows = torch.arange(len(batch))
            positions = torch.tensor([position + 1 for _, position in batch])
            ids[rows, positions] = backend.mask
            log_p = torch.log_softmax(backend.logits(model, ids)[rows, positions], dim=-1)
            for k, (row, position) in enumerate(batch):
                scores[row] += float(log_p[k, backend.base[sequences[row][position]]]
                                     - log_p[k, backend.base[references[row][position]]])
    return scores


def rna(sequences):
    """Upper case, with U for T: the alphabet both models read."""
    return sequences.str.upper().str.replace("T", "U").tolist()


def zero_shot(variants, model_name):
    backend = LOADERS[model_name]()
    model, twin, name = backend.model, backend.twin, backend.name

    # Vex-seq: substitutions only, where variant and reference align base for base.
    same = variants["sequence"].str.len() == variants["ref_sequence"].str.len()
    subs = variants[same].copy()
    changed = [sum(a != b for a, b in zip(s, r))
               for s, r in zip(subs["sequence"], subs["ref_sequence"])]
    subs = subs[[0 < c <= 3 for c in changed]]
    exon, test = subs["exon"].to_numpy(), (subs["split"] == "test").to_numpy()
    delta = subs["delta_psi"].to_numpy()
    vex = (subs["sequence"].tolist(), subs["ref_sequence"].tolist())

    path = DATA / "rnagym_splicing_fitness_test.csv.gz"
    rnagym = pd.read_csv(path) if path.exists() else None
    if rnagym is None:
        print("B: rnagym_splicing_fitness isn't built: skipped "
              "(run shared.build rnagym_splicing_fitness)")
    assays = [] if rnagym is None else list(rnagym.groupby("assay", sort=False))

    # The trained model
    print(f"B {name}", flush=True)
    per_assay = []
    for assay, rows in assays:
        score = masked_marginal(model, backend, rna(rows["sequence"]),
                                rna(rows["wt_sequence"]))
        measured = rows["DMS_score"].to_numpy()
        gc = (rows["sequence"].str.count("G") + rows["sequence"].str.count("C")).to_numpy()
        keep_scores("rnagym_splicing_fitness", rows["id"], measured,
                    **{f"{name} masked-marginal": score, "GC content": gc})
        per_assay.append(report("B", "rnagym_splicing_fitness", assay,
                                f"{name} masked-marginal", "DMS_score", score, measured))
        report("B", "rnagym_splicing_fitness", assay, "GC content (floor)", "DMS_score",
               gc, measured, family=False)
        report_difference("B", "rnagym_splicing_fitness", assay, name, "GC floor",
                          "DMS_score", score, gc, measured)
        single = (rows["n_mutations"] == 1).to_numpy()
        if 1 < single.sum() < len(rows):
            report("B", "rnagym_splicing_fitness", f"{assay} singles",
                   f"{name} masked-marginal", "DMS_score", score[single], measured[single])
    if assays:
        print(f"B rnagym_splicing_fitness: mean over assays, {name}: {np.mean(per_assay):.3f}"
              f"  (issue #75: RNA-FM 0.10, RiNALMo 0.35)")
    print(f"B vexseq_psi: {len(subs)} of {len(variants)} variants are substitutions "
          f"(indels left out)")
    score = masked_marginal(model, backend, *vex)
    keep_scores("vexseq_psi", subs["id"], delta, **{f"{name} masked-marginal": score})
    for subset, rows in (("all substitutions", np.ones(len(subs), bool)),
                         ("test substitutions", test)):
        primary = subset == "test substitutions"
        report("B", "vexseq_psi", subset, f"{name} masked-marginal", "dPSI",
               score[rows], delta[rows], exon[rows], family=primary)
        report("B", "vexseq_psi", subset, f"|{name} masked-marginal|", "|dPSI|",
               np.abs(score[rows]), np.abs(delta[rows]), exon[rows], family=primary)

    # The untrained twins: a score they reach too comes from the library's
    # design, not from what the model learned.
    by_subset = {}
    for seed in TWIN_SEEDS:
        print(f"B untrained twin, seed {seed}", flush=True)
        untrained = twin(seed)
        for assay, rows in assays:
            score = masked_marginal(untrained, backend, rna(rows["sequence"]),
                                    rna(rows["wt_sequence"]))
            keep_scores("rnagym_splicing_fitness", rows["id"], rows["DMS_score"],
                        **{f"untrained twin {seed} masked-marginal": score})
            by_subset.setdefault(("rnagym_splicing_fitness", assay, "DMS_score"), []).append(
                report("B", "rnagym_splicing_fitness", assay, f"untrained twin, seed {seed}",
                       "DMS_score", score, rows["DMS_score"], family=False))
        score = masked_marginal(untrained, backend, *vex)
        by_subset.setdefault(("vexseq_psi", "test substitutions", "dPSI"), []).append(
            report("B", "vexseq_psi", "test substitutions", f"untrained twin, seed {seed}",
                   "dPSI", score[test], delta[test], exon[test], family=False))
    for (dataset, subset, target), values in by_subset.items():
        values = np.array(values)
        print(f"B {dataset:24} {subset:22} untrained twins, {len(values)} seeds: "
              f"min {values.min():.3f}, max {values.max():.3f}, mean {values.mean():.3f}, "
              f"mean |rho| {np.abs(values).mean():.3f}")
        ROWS.append({"part": "B", "dataset": dataset, "subset": subset,
                     "predictor": f"untrained twins, {len(values)} seeds (mean; ci = min, max)",
                     "target": target, "spearman": values.mean(), "ci_low": values.min(),
                     "ci_high": values.max(), "family": False})


def main():
    parser = argparse.ArgumentParser(description="Variant effects against measured splicing effects.")
    parser.add_argument("--model", choices=sorted(LOADERS), default="structrfm",
                        help="the model to score; run in its environment")
    parser.add_argument("--no-model", action="store_true", help="part A only: load no model")
    args = parser.parse_args()
    if not (DATA / "vexseq_psi_test.csv.gz").exists():
        sys.exit("vexseq_psi isn't built: run shared.build vexseq_psi")
    table, variants = vexseq_pairs()
    print(f"vexseq_psi: {len(variants)} variants with a reference, "
          f"{int((variants['split'] == 'test').sum())} of them in test")
    embedding_shift(table, variants, SHIFT_MODELS[args.model])
    if not args.no_model:
        zero_shot(variants, args.model)

    results = pd.DataFrame(ROWS)
    family = results["family"].astype(bool) & results["p"].notna()
    results.loc[family, "p_holm"] = holm(results.loc[family, "p"])
    print(f"\nHolm correction over the {int(family.sum())} tests of a model:")
    for _, row in results[family].iterrows():
        print(f"  {row['dataset']:24} {row['subset']:22} {row['predictor']:34} "
              f"{row['spearman']:6.3f}  p={row['p']:.4f}  p_holm={row['p_holm']:.4f}")
    suffix = "" if args.model == "structrfm" else f"_{args.model}"
    out = ROOT / f"variant_effects_results{suffix}.tsv"
    results.drop(columns="family").to_csv(out, sep="\t", index=False)
    if SCORES:
        pd.concat(SCORES).to_csv(ROOT / f"variant_effects_scores{suffix}.tsv", sep="\t",
                                 index=False)
    print(f"wrote {out} and variant_effects_scores{suffix}.tsv")


if __name__ == "__main__":
    main()
