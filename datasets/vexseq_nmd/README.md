# vexseq_nmd

Predict how much the inclusion of an alternative exon construct rises when
nonsense-mediated decay (NMD) is weakened, from its sequence: the construct's
PSI in K562 cells with UPF1 knocked down minus its PSI with a scrambled
control, in percentage points, for 161–166 nt of human genomic sequence
(exon of 68–97 nt with flanking intron) in the Vex-seq splicing reporter.
A dataset that upstream didn't publish as such: it combines two measurements
of the same constructs from the Vex-seq paper. The constructs, sequences,
exon grouping and splits are those of `vexseq_psi` (issue #82).

## Biological question

Does the spliced transcript carry a signal that NMD acts on? NMD degrades
transcripts with a premature termination codon, so when an exon's inclusion
isoform (or its skipping isoform) is an NMD target, the measured PSI is
distorted by decay. Knocking down UPF1, the central NMD factor, by 63% with an
shRNA lets those transcripts survive, and PSI moves: up when the included
isoform was degraded, down when the skipped one was. Of the 151 constructs
whose change the paper calls significant, 95 have a predicted premature stop
codon. To predict the change, a model has to find the reading frame through
the exon in the reporter context, tell whether including the exon puts a stop
codon far enough upstream of the last exon junction to trigger NMD, and how
strongly the exon is included to begin with, since a change needs something to
change. The exon's length alone doesn't decide it. Only 22 of the 110 exons
have a length that is a multiple of three (from their coordinates). The
constructs whose exon length isn't one, so that including the exon shifts the
frame downstream (1,684 of 2,163, counting the 20 indels that change it),
change no more than the rest: median +3.8 against +4.4 points, and on the test
split Spearman −0.01 with the label and AUROC 0.51 for the ≥ 10-point class.
So a frame rule is no shortcut here: whatever marks a construct for NMD has to
be read from more than the exon's length.

## Source

- Publication: Adamson, Zhan & Graveley 2018, Genome Biology 19:71,
  https://doi.org/10.1186/s13059-018-1437-x
- Data:
  - Knockdown experiment: GEO GSE113163 (public 2018-04-17), the per-sample
    tables of the scrambled-shRNA control (GSM3098255–GSM3098257) and the
    UPF1 shRNA knockdown (GSM3098258–GSM3098260), three biological replicates
    each, with per-construct inclusion, exclusion and other read counts and
    PSI.
  - Sequences: `preprocess_data/68_97_final_sequences_fixed.tsv` from the
    authors' release v1.1 of https://github.com/scottiadamson/Vex-seq (tag
    `v1.1`, commit `31d1ae27`, 2018-06-05; archived as Zenodo
    https://doi.org/10.5281/zenodo.1283388), byte-identical at the head of
    `master` (`36d9c4a6`, 2019-04-22) and the same file as in `vexseq_psi`.
    The same table is Table S1 of the article.
- Processing level: L2 curated. The counts and PSI are published per
  replicate; the recipe computes the label (the difference of the replicate
  means), joins the sequences and applies the chromosome split.

## Input

`sequence`: the `Sequence` column of the library table, the genomic part of a
construct: at least 50 nt of upstream intron, an alternative exon of 68–97 nt
and at least 20 nt of downstream intron, from GRCh37/hg19, 161–166 nt long
(165 or 166 for 97% of the constructs), in DNA letters, A/C/G/T only, with the
variant applied for the variant constructs. `Final Sequence`, which adds the
constant reporter flanks and the barcode, is not used: each variant has three
barcodes and each reference four, which would make one construct three or four
near-identical rows. The barcodes of a construct share one `Sequence`, so the
library's 7,490 barcode rows collapse to 2,389 constructs, of which the
knockdown tables hold 2,163.

One row per construct that has a value in all six replicates: 2,163 rows,
2,053 variants and 110 references (`Control_Original`, the exon as in the
genome). The knockdown experiment holds no consensus or mutated splice-site
controls. Every one of the 2,163 constructs in the six GEO tables has a value
in all of them, so none was dropped (each table lists one construct,
`chrX_107413290_C_G`, twice with identical values; the recipe keeps one row).
Columns besides `sequence` and `label`:

| Column | What it holds |
|---|---|
| `psi_control`, `psi_upf1` | The two means the label is the difference of: PSI with the scrambled shRNA and with the UPF1 shRNA |
| `reads_control`, `reads_upf1` | Inclusion plus exclusion reads over the three replicates of the condition: the depth behind each mean |
| `construct` | The upstream ID: chromosome, hg19 position, ref and alt joined by underscores, as in `chr10_114724268_T_C`; for the references `chr10_114724268_Control_Original` |
| `construct_type` | `variant` or `reference` |
| `exon` | The exon's hg19 coordinates, `chr:start-end`: the grouping key. All constructs of an exon are in one split |
| `chromosome`, `strand` | Of the exon |

## Label

`label`: PSI under UPF1 knockdown minus PSI under the scrambled control, in
percentage points, from −100 to 100 in principle and −24.4 to 42.0 here. For
each replicate, PSI = 100 × inclusion reads / (inclusion + exclusion reads)
from amplicon sequencing of the reporter's spliced RNA with UMI-collapsed
reads; reads of other, unannotated isoforms are not counted. Each condition's
PSI is the mean over its three replicates, and the label is the difference of
the two means. Reading it: a positive label means the exon is included more
once NMD is weakened, so the included isoform was being degraded. Most changes are
increases (below), and the paper reports that 95 of the 151 significant changes
carry a predicted premature stop codon.

The label is a difference of two measurements, so it is noisier than one PSI
(the replicate PSIs within a condition correlate at Pearson r = 0.94–0.97). Its
median is +4.0 and its mean +5.4 (SD 7.4, interquartile range 0.4 to 9.2):
most constructs move a little upward. 507 constructs change by at least 10
points, 485 of them upward; 99 by at least 20, 96 upward; 22 fall by 10 or
more. Depth: the median construct has 243 control reads, the 5th percentile
55, the minimum 7.

The issue's figures (median +3.8, 577 constructs changing by at least 10
points and 161 by at least 20) are exactly those of replicate 1 alone (UPF1
replicate 1 minus scrambled replicate 1). Replicates 2 and 3 give 717 and
702 changes of at least 10 points, and 247 and 210 of at least 20. Averaging
the three, as the label does, removes much of that spread, which is why the
label has fewer large changes (507 and 99).

## Splits

The CAGI5 Vex-seq challenge split, by chromosome, with a validation chromosome
taken out of train, as in `vexseq_psi`:

| Split | Chromosomes | Constructs | Exons |
|---|---|---|---|
| train | chr1–5, chr7, chr8 | 867 | 43 |
| val | chr6 | 142 | 9 |
| test | chr9–22, chrX | 1,154 | 58 |

The split is by exon, never by variant: all constructs of an exon share about
160 nt, the same reading frame and the same baseline inclusion, and the median
exon has about 20 constructs, so a random split would hand a model the exon's
answer. chr6 was chosen as the validation chromosome on construct counts
alone, before any model was run, for `vexseq_psi`; the same choice is kept
here so the two datasets' splits agree construct for construct. Each of the
110 exons has its reference construct here: the three exons of `vexseq_psi`
that lack one (7 variants), and two further variants, are not in the
knockdown tables.

## Metric

Spearman correlation between predicted and measured change on the held-out
exons. The label is small for most constructs and heavy-tailed upward, so a
rank metric is the robust one. Alongside it, as the issue asks: how well the
score separates the constructs that change by at least 10 points (507 of
2,163; 298 in test) from the rest, as AUROC and AUPRC with the ≥ 10 constructs
as the positive class. Report the variants alone as well as all constructs,
and score the references as a sanity check: a model that reads the reading
frame should rank the 110 references by their change too.

The replicates bound what any model can reach, and here the bound is low.
Taking each replicate's change on its own (UPF1 replicate minus scrambled
replicate of the same number), two replicates' changes agree over the test
constructs at only Spearman 0.27 on average (Pearson 0.24). From the spread of the three
replicates within each condition, which needs no pairing, about half of the
label's variance on the test split is replicate noise (reliability 0.47). So
the correlation that a predictor can be expected to reach is capped at about
0.7 (Pearson 0.68–0.70 by the two estimates, Spearman about 0.72 by the
Spearman–Brown formula). A score near 0.7 is close to the ceiling, not a
middling one.

Reading a probe score here: with 43 training and 9 validation exons, a probe
learns from few independent examples, and its choice of regularisation is
unstable. On `vexseq_psi`, whose exons and split these are, the first run of
`diagnostics.residual` ranked the k-mer control and structRFM the opposite
way depending on whether alpha was chosen on the validation split or by
cross-validation on train with whole exons held out (#85). Read a probe score
here next to its curve over the alpha grid, and hold out whole exons (`exon`)
in cross-validation. A bootstrap over constructs gives too narrow an
interval, because the constructs of an exon are not independent and the test
split holds 58 exons.

## Known confounders

- **Baseline inclusion.** The change is bounded by the construct's control
  PSI: a construct at PSI 0 or 100 cannot move far, and the largest increases
  come from the middle (median change by control PSI: +0.7 below 10, +5.8 at
  10–30, +11.9 at 30–50, +10.6 at 50–70, +3.7 at 70–90, −0.3 above 90;
  Spearman with the label −0.23). `psi_control` is in the table for this; it
  is also a label of `vexseq_psi` in all but the shRNA, so a model's PSI
  prediction is a legitimate input to a change prediction, but
  `psi_control` itself is a measurement, not a sequence feature.
- **Read depth.** Depth correlates with the label at Spearman −0.23
  (`reads_control`): constructs with fewer control reads change more. Part of
  this is biology (an NMD-degraded isoform yields fewer reads in the control
  condition) and part is noise (a mean from few reads is noisier, so its
  difference is more extreme). Stratify by `reads_control` before reading too
  much into the tails.
- **Exon identity.** A variant's change correlates with its exon's
  reference change at Spearman 0.49, and with the mean change of its sibling
  variants (leave-one-out) at 0.60: the between-exon SD of variant changes is
  5.1 points, the within-exon SD 4.7. Exon identity explains about half the
  variance; the frame and stop-codon status of the exon is shared by its
  siblings unless a variant changes it. The exon-disjoint split keeps a model
  from memorising the exon, but any feature that marks the exon still works
  within a split.
- **Label noise.** The label is a difference of two three-replicate means,
  from reads whose depth ranges a hundredfold. Small changes (within a few
  points) are within noise, which is why the issue asks for the ≥ 10-point
  separation alongside the correlation.
- **Composition.** GC content correlates with the label at Spearman −0.12,
  and the gb-qc report passes GC, nucleotide and dinucleotide content (AU-ROC
  0.57–0.59 for high versus low change). Its one Warning is a T at position 17
  from the 3' end, in the downstream intron (AU-ROC 0.62). Length is nearly
  constant (165–166 nt for 97% of constructs; Spearman 0.06).
- **Library design.** The exons are 68–97 nt, the variants are ExAC population
  variants, the reporter context is a fixed globin minigene, and the reading
  frame through the exon depends on that context, which the 161–166 nt don't
  show. K562 only; the knockdown is partial (63%).
- **Near-duplicates within a split.** Every variant differs from its reference
  by one variant, so each split is a set of 160-nt near-duplicate families.
  Between splits there is no overlap: the gb-qc leakage check finds no test
  or validation sequence in train.

The gb-qc report (`evaluate-classes --regression`, high versus low change)
flags no check as Fail.

## License

The upstream license, where it was read, whether it permits redistribution and
the evidence go in `licence` in `dataset.json`.

- This dataset: CC BY 4.0. The article is CC BY 4.0 and its publisher's note
  puts the data made available in it under the CC0 1.0 waiver; the recipe
  reads that data from GEO (which states no licence of its own) and from the
  authors' repository (whose README states MIT for the software). The CAGI5
  copies of the data are not used, so the CAGI data use agreement doesn't
  apply.
