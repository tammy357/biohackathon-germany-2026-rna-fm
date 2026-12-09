# Variant effects and paired model comparisons on the splicing datasets

Two questions about structRFM and the k-mer control, with the statistics to
read the answers: bootstrap intervals that keep the constructs of an exon
together, paired comparisons on the same test rows, p-values, a Holm
correction over the tests of a run, and untrained controls over five seeds.

1. When two models are compared on the same test rows, how sure is the
   difference? (`model_comparison.py`)
2. Does a model respond to a mutation the way the cell did, on variants with a
   measured effect? (`variant_effects.py`)

It needs the datasets `vexseq_psi` (#85) and `rnagym_splicing_fitness` (#99),
built and embedded with `kmer`, `structrfm` and `rna_fm`; a model that isn't
cached is left out. Run it from the repository root:

```bash
uv run python -m explorations.variant_effects.model_comparison
uv run --project models/structrfm python explorations/variant_effects/variant_effects.py
uv run --project models/rna_fm python explorations/variant_effects/variant_effects.py --model rna_fm
```

The first takes about 5 minutes on 28 CPUs and each of the others about an
hour, without a GPU. They write their tables to the data root; the RNA-FM
run's files end in `_rna_fm.tsv`.

`variant_effects.py` scores one model per run, and corrects the p-values of
that run together. For RNA-FM it builds the token ids by hand, one per
nucleotide between `<cls>` and `<eos>`, checks them against the model's own
batch converter, and puts the mask in after that: the converter reads a string
letter by letter, so `<mask>` can't be written into the sequence. RNA-FM's
untrained twin is a new model of the same class with the checkpoint's
arguments, so its weights come from the model's own initialisation.

## What it shows

From the run of 8 December 2026 on a de.NBI VM. Scores are on the test split.
structRFM is the `default` variant (the `[CLS]` vector), frozen. The tables
below are structRFM's and the k-mer control's; RNA-FM is not in them yet.

### Paired model comparisons

The difference in the primary metric between two label probes, fitted as
`diagnostics.residual` fits them. Intervals are 95% bootstrap intervals over
test rows; for `vexseq_psi`, the second interval resamples whole exons, and
the p-value comes from it. `p_holm` is corrected over the ten comparisons.

| dataset | comparison | difference | rows | exons | p | p_holm |
|---|---|---|---|---|---|---|
| planted_gc | structrfm − kmer | −0.097 | [−0.126, −0.071] | | 0.0005 | 0.005 |
| planted_gc | structrfm − qc_features | −0.011 | [−0.024, 0.003] | | 0.101 | 0.303 |
| planted_gc | kmer − qc_features | 0.087 | [0.062, 0.113] | | 0.0005 | 0.005 |
| planted_gc_matched | structrfm − kmer | −0.277 | [−0.357, −0.203] | | 0.0005 | 0.005 |
| planted_gc_matched | structrfm − qc_features | −0.029 | [−0.098, 0.040] | | 0.418 | 0.836 |
| planted_gc_matched | kmer − qc_features | 0.248 | [0.182, 0.320] | | 0.0005 | 0.005 |
| vexseq_psi | structrfm − kmer | 0.283 | [0.209, 0.358] | [−0.026, 0.541] | 0.072 | 0.288 |
| vexseq_psi | structrfm − qc_features | 0.014 | [−0.028, 0.058] | [−0.148, 0.182] | 0.872 | 0.872 |
| vexseq_psi | kmer − qc_features | −0.269 | [−0.332, −0.206] | [−0.478, −0.026] | 0.030 | 0.150 |
| beacon_isoform | kmer − qc_features | 0.022 | [0.019, 0.025] | | 0.0005 | 0.005 |

- **The frozen structRFM embedding never beats the QC-feature baseline**, on
  any of the three datasets it ran on.
- **The k-mer control beats structRFM on both planted datasets**, where it can
  see part of the planted motif.
- **On `vexseq_psi`, the unit of resampling decides the conclusion.** structRFM
  is 0.283 above the k-mer control. Resampling test rows gives [0.209, 0.358],
  a clear difference. Resampling the 60 test exons gives [−0.026, 0.541], and
  the difference is not significant (p 0.07, 0.29 after correction). The
  constructs of an exon share nearly their whole sequence, so the second
  interval is the one to read.

### Variant effects

**Embedding shift** (no model run). The cosine distance between a variant's
embedding and its exon's reference's, against the measured |ΔPSI|, on the
1,098 test variants of `vexseq_psi`: Spearman −0.054 [−0.125, 0.020] for
structRFM and −0.055 [−0.153, 0.061] for the k-mer control (exon bootstrap).
Neither tracks the size of the measured effect.

**Zero-shot masked-LM score**, with the masked-marginal rule of issue #75:
mask each mutated position in turn inside the variant's own sequence, and sum
log p(variant base) − log p(reference base). Spearman against the measured
score:

| | Julien_2016_mRNA | Ke_2017_mRNA | vexseq_psi, test substitutions (ΔPSI) |
|---|---|---|---|
| structRFM | −0.141 [−0.276, −0.000] | 0.017 [−0.012, 0.044] | −0.016 [−0.082, 0.045] |
| untrained twins, 5 seeds (min to max) | −0.355 to 0.095 | −0.574 to 0.073 | −0.023 to 0.078 |
| GC content | 0.453 [0.335, 0.569] | 0.493 [0.472, 0.512] | |
| structRFM − GC content | −0.594 [−0.768, −0.403] | −0.476 [−0.513, −0.439] | |

The untrained twins, by seed 0 to 4: −0.348, −0.355, 0.040, −0.273, 0.095 on
`Julien_2016_mRNA`, and −0.506, −0.574, −0.320, −0.435, 0.073 on
`Ke_2017_mRNA`.

- **structRFM's zero-shot score is not distinguishable from zero** on either
  assay or on Vex-seq (p_holm 0.38 to 1 over the nine tests of the run). On
  the 142 single substitutions of `Ke_2017_mRNA` it is 0.073 [−0.103, 0.250].
- **An untrained model reaches a large correlation, and its sign depends on
  the seed.** A likely reason: random weights give a fixed preference for
  some substitutions over others, and in these libraries the substitution
  correlates with the score (position 10 in `Ke_2017_mRNA`, GC content in
  both). structRFM's scores lie inside the range of its untrained twins.
- **So a zero-shot score on these assays needs untrained controls over several
  seeds, and should be reported signed.** An absolute correlation would count
  −0.5 from random weights as a good score.
- **structRFM is far below the GC floor** on both assays (p 0.0005, p_holm
  0.0045).
- One untrained seed reaches Spearman 0.078 with p 0.003 on Vex-seq, uncorrected:
  with many tests, some pass by chance.

## Limits

One foundation model, in one variant, and a k-mer control, on four datasets.
This shows what the statistics change. It is not a ranking of RNA foundation
models. `beacon_isoform` has no structRFM embeddings here, because its 228,000
sequences would take many CPU hours.
