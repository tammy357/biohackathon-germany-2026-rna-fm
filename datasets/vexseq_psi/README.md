# vexseq_psi

Predict the percent spliced in (PSI, 0–100) of an alternative exon construct in
HepG2 cells from its sequence: 161–166 nt of human genomic sequence holding an
exon of 68–97 nt with its flanking intron, as assayed in the Vex-seq splicing
reporter. The single-sequence framing of the Vex-seq data; the variant-pair
framing (ΔPSI from ref and alt), `vexseq_delta_psi` in issue #82, stays a
candidate in [`_candidates/vex_seq.md`](../_candidates/vex_seq.md).

## Biological question

How strongly is an alternative exon recognised by the spliceosome, given only
its sequence? To predict PSI a model has to read splice-site strength (the
5'SS and 3'SS, the polypyrimidine tract and branch point in the ~50 nt of
flanking intron), exonic and intronic splicing enhancers and silencers, and how
a single nucleotide change or small indel shifts that balance. The constructs
come in families: for each exon there is the reference, up to 45
variants that differ from it by one ExAC variant, and controls with consensus
or mutated splice sites. The score difference between a variant and its exon's
reference is the predicted change in inclusion, comparable to the measured
ΔPSI (see Metric).

## Source

- Publication: Adamson, Zhan & Graveley 2018, Genome Biology 19:71,
  https://doi.org/10.1186/s13059-018-1437-x
- Data: the authors' release v1.1 of https://github.com/scottiadamson/Vex-seq
  (tag `v1.1`, commit `31d1ae27`, 2018-06-05; archived as Zenodo
  https://doi.org/10.5281/zenodo.1283388). The recipe reads two files, which
  are byte-identical at the head of `master` (`36d9c4a6`, 2019-04-22):
  - `preprocess_data/68_97_final_sequences_fixed.tsv`: the library, one row
    per barcode. It is the list in the article's Additional file 1 (Table S1,
    the oligo sequences used to assemble the reporters).
  - `processed_files/read_counts_PSI_values.tsv`: per-replicate read counts
    and PSI with their means. Its read counts are identical to the
    per-replicate tables in GEO GSE113163 (GSM3098249–GSM3098254, public
    2018-04-17), where the article deposits the processed data; checked for
    all six replicates.

  The CAGI5 copies of the data are not used (License).
- Processing level: L3 task-ready. The recipe joins the two tables, collapses
  the barcodes of a construct and applies the chromosome split.

## Input

`sequence`: the `Sequence` column of the library table, the genomic part of a
construct from GRCh37/hg19: about 50–64 nt of upstream intron, the alternative
exon (68–97 nt) and about 20–34 nt of downstream intron. The sequence is in
the gene's own (sense) orientation for both strands: in all 110 references the
3' splice-site AG sits just before the exon, and in 108 the 5' splice-site GT
just after it. It is 161–166 nt long (165 or 166 for 97% of the constructs),
in DNA letters, A/C/G/T only, with the variant applied for the variant
constructs. Shorter exons get longer intron flanks, so sequence length isn't
exon length, and the exon starts at a different position in each construct.
`Final Sequence`, which adds the constant reporter flanks and the construct's
barcode (225–230 nt), is not used: each variant has three barcodes and each
control four, which would make three or four near-identical rows of one
construct. The barcodes of a construct share one `Sequence`, so the 7,490
barcode rows collapse to 2,389 constructs, 2,385 of which have read counts.

One row per construct, 2,385 rows in all: 2,062 variants, 110 references
(`Control_Original`, the exon as in the genome), 109 with consensus splice
sites (`Control_Consensus`) and 104 with mutated splice sites
(`Control_Mutated`). Columns besides `sequence` and `label`:

| Column | What it holds |
|---|---|
| `psi_k562` | The same construct's mean PSI in K562 cells: a second label, for a cross-cell-line check |
| `reads_hepg2`, `reads_k562` | Inclusion plus exclusion reads over the three replicates of the cell line: the depth behind the PSI |
| `construct` | The upstream ID: chromosome, hg19 position, ref and alt joined by underscores, as in `chr10_114724268_T_C`; for the controls `chr10_114724268_Control_Original`, `_Control_Consensus` or `_Control_Mutated` |
| `construct_type` | `variant`, `reference`, `consensus` or `mutated` |
| `exon` | The exon's hg19 coordinates, `chr:start-end`: the grouping key. All constructs of an exon are in one split |
| `chromosome`, `strand` | Of the exon |

## Label

`label`: PSI in HepG2 cells, 0–100, in percentage points. For each biological
replicate, PSI = 100 × inclusion reads / (inclusion + exclusion reads) from
amplicon sequencing of the reporter's spliced RNA, with UMI-collapsed reads;
reads of other, unannotated isoforms are not counted. The label is the mean of
the three replicates (`mean_PSI_H` upstream; the K562 label is `mean_PSI_K`).
Upstream dropped barcodes with 15% or more of their reads lacking the correct
variant; 4 of the 2,389 library constructs have no counts upstream and
are not in the dataset.

HepG2 is the label because issue #82 asks for it and the CAGI5 challenge
scored HepG2. The paper's own analyses used the mean of the two cell lines, so
K562 is kept as `psi_k562`: the two agree at Pearson r = 0.96 here, and the
paper reports that 76.45% of variants agree in the direction of their ΔPSI
between the cell lines.

Median PSI by construct type: reference 69.8, variant 72.1, consensus splice
sites 88.3, mutated splice sites 0.0. The controls behave as designed in the
data: every mutated construct has PSI below 5 and lies below its exon's
reference (in 103 of 104 exons; in the last one both are 0),
and the consensus construct lies above its reference in 103 of 109 exons (the
6 others are references already at 80–95). Depth: the median construct has
587 HepG2 reads, the 5th percentile 136, the minimum 28.

## Splits

The CAGI5 Vex-seq challenge split, by chromosome, with a validation chromosome
taken out of train:

| Split | Chromosomes | Constructs | Exons | Variants |
|---|---|---|---|---|
| train | chr1–5, chr7, chr8 | 953 | 44 | 825 |
| val | chr6 | 160 | 9 | 133 |
| test | chr9–22, chrX | 1,272 | 60 | 1,104 |

The split is by exon, never by variant: all constructs of an exon (reference,
variants, controls) share about 160 nt and the exon's baseline inclusion, and
the median exon has 21 constructs, so a random split would hand a model the
exon's PSI. The test set is CAGI5's: train and val together hold 958 variants
and test 1,104. Seven variants belong to the three exons that have no
reference construct (one exon on chr5, on the training side; two on chr13 and
chr18, on the test side), so they have no ΔPSI. Without them that leaves 957
and 1,098: exactly the CAGI5 training and test sets, and exactly the 2,055
variants of the authors' `delta_PSI_values.tsv`. These seven stay in the
dataset, grouped by their exon coordinates like the others. chr6 was chosen as
the validation chromosome on counts alone, before any model was run: among
the training chromosomes it is the one whose constructs come closest to a
seventh of the training set while holding more than a handful of exons (9
exons; chr2 would take 210 constructs, chr1 361).

## Metric

Two scores, on the test exons.

- **Construct level (primary):** Spearman correlation between predicted and
  measured PSI, with Pearson alongside, as the issue asks. Report it for all
  constructs pooled and separately for each `construct_type` (variant,
  reference, consensus, mutated). PSI is bounded and the controls sit at its
  ends, so a rank metric is the robust one, and the pooled number is
  dominated by which exons are well included (see Known confounders).
- **Variant effect:** for each test variant whose exon has a reference (1,098
  variants), the predicted ΔPSI is the variant's score minus its exon
  reference's score, and the measured ΔPSI is the variant's label minus the
  reference's. Report Pearson, which is what CAGI5 reported, and Spearman, and
  the median over exons of the within-exon Spearman, the strictest version.
  Optionally, the AUROC for telling the variants with |ΔPSI| ≥ 10 (211 of the
  1,098) from the rest, as `vexseq_nmd` (#83) does for its change. This is the
  measured change of `vexseq_delta_psi`, as issue #82 puts it, so the two
  framings compare.

For context, not as a baseline for a frozen-embedding probe: on the CAGI5
test variants, MMSplice, a splicing-specific model and the CAGI5 winner,
reported Pearson R = 0.68 for ΔPSI, against 0.44 and 0.26 for HAL and SPANR,
each on the variants it could score (Cheng et al. 2019,
https://doi.org/10.1186/s13059-019-1653-z). Floors that need no training, on
the test constructs: GC content alone (lower GC, higher PSI) reaches Spearman
0.21 (0.26 on the variants), and construct type alone (mutated < reference =
variant < consensus) reaches 0.40.

The replicates bound what any model can reach. The upstream table gives each
HepG2 replicate's PSI (`H1`, `H2`, `H3`). On the test split they agree at
Spearman 0.97 for PSI (Pearson 0.99), but only at 0.66 for ΔPSI (Pearson
0.89), because most variants barely move inclusion. By the Spearman–Brown
formula for the mean of three replicates, the label's noise caps the
correlation that a predictor can be expected to reach at above 0.99 for PSI,
and at about 0.92 (Spearman) or 0.98 (Pearson) for ΔPSI.

Reading a probe score here: with 44 training and 9 validation exons, a probe
learns from few independent examples, and its choice of regularisation is
unstable. In the first run of `diagnostics.residual` on this dataset (#85),
choosing alpha on the validation split gave the k-mer control a test Spearman
of −0.06 and structRFM 0.22. Choosing it by 5-fold cross-validation on train,
with whole exons held out, gave 0.23 and 0.09: the two rules rank the two
models the opposite way. Read a probe score here next to its curve over the
alpha grid, and hold out whole exons (`exon`) in cross-validation. A bootstrap
over constructs gives too narrow an interval, because the constructs of an
exon are not independent and the test split holds 60 exons.

## Known confounders

- **Exon identity.** The PSI of a variant correlates with its exon's reference
  PSI at Spearman 0.89, and with the mean PSI of its sibling variants
  (leave-one-out) at 0.90: the between-exon SD of variant PSI is 29.7
  points, the within-exon SD 10.7. Most variants barely move inclusion (the
  median |variant − reference| is 3.9 points, 60% are within 5). So the
  construct-level score mostly measures how well a model ranks exons by
  inclusion; a high one isn't evidence that it reads variant effects, which
  the variant-effect score tests. The exon-disjoint split keeps a model from
  memorising an exon it was trained on.
- **GC content and composition.** GC content correlates with PSI at Spearman
  −0.22 (−0.28 among the variants). The gb-qc report flags per-sequence GC,
  nucleotide and dinucleotide content as Warning (AU-ROC 0.64–0.66 for high
  versus low PSI), none as Fail. Run on the variants and references alone,
  without the controls, the Warnings stay (GC AU-ROC 0.65, dinucleotides
  0.67): they come from the exons, not from the controls. Length is nearly
  constant (165 or 166 nt for 97% of constructs, shorter only in indel
  variants) and correlates with PSI at Spearman −0.15.
- **Splice-site controls.** The consensus and mutated constructs carry
  textbook splice sites and the extreme labels (PSI 88 versus 0): any model
  with a splice-site motif scores them, and construct type alone reaches
  Spearman 0.40 over all test constructs. Report each construct type on its
  own (Metric).
- **Nonsense-mediated decay.** PSI is measured on the reporter RNA in the
  cells, so an isoform that NMD degrades is under-counted. In the paper's
  UPF1-knockdown experiment of the same library, which weakens NMD, the PSI of
  nearly a quarter of the constructs moves by 10 points or more, nearly always
  up (issue #83, `vexseq_nmd`). Part of what a model must predict here is
  therefore RNA stability, not splicing alone.
- **Read depth.** PSI from few reads is noisier; depth correlates weakly with
  PSI (Spearman 0.10). `reads_hepg2` and `reads_k562` are in the table for a
  depth-stratified check.
- **Library design.** The exons are 68–97 nt long, the variants are ExAC
  population variants (not disease-enriched), 91 of them indels, and the
  reporter context is a fixed globin minigene, so there is no genomic context
  beyond the 161–166 nt and no cell-type-specific context. HepG2 and K562
  agree at r = 0.96, so `psi_k562` is a replication rather than an
  independent task. The exon starts at a different position in each
  construct, so position-wise checks compare different parts of the exons.
- **Near-duplicates within a split.** Every variant differs from its reference
  by one variant, so each split is a set of 160-nt near-duplicate families.
  Between splits there is no overlap: the gb-qc leakage check on the splits
  finds no test or validation sequence in train, so at gb-qc's default
  thresholds no exon has a paralogue across the splits (the card's open
  question).

## License

The upstream license, where it was read, whether it permits redistribution and
the evidence go in `licence` in `dataset.json`. In short: the article is CC BY
4.0, and its rights statement puts "the data made available in this article"
under the CC0 1.0 waiver. That covers the sequences, which are the article's
Table S1. The PSI values are the processed data that the article deposits in
GEO GSE113163, read here from the authors' release v1.1 with identical counts.
GEO states no licence of its own; the release's README states MIT for the
software, and its Zenodo record shows "Other (Open)". The CAGI5 copies of the
data are not used, so the CAGI data use agreement doesn't apply.

- This dataset: CC BY 4.0, the project's licence for datasets where the
  upstream terms allow it (CONTRIBUTING, "Licensing of contributions"), as the
  terms above do.
