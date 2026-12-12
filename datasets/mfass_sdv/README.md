# mfass_sdv

Predict whether a single-nucleotide variant disrupts the recognition of an
exon, from 170 nt of human sequence holding the exon, its flanking intron and
the variant, as measured by the MFASS splicing reporter assay. The
splice-disrupting variants (SDVs) are the authors' call: the exon's inclusion
drops by 0.50 or more against its wild-type sequence.

This dataset exists for its size. The Vex-seq test split (`vexseq_psi`, #85)
holds 60 exons, and a layer-by-layer comparison of trained models with their
untrained copies (#103) found that 60 exons can only detect differences of
about 0.26 in Spearman correlation. The MFASS test split holds 487 exons and
6,207 variants.

## Biological question

Can a model tell, from the sequence alone, which rare variants break exon
recognition? Most of the variants are harmless: the median change in
inclusion is +0.03. The 3.8% that disrupt splicing sit everywhere in the
construct, not only at the canonical splice sites: in the paper, 83% of SDVs
lie outside them. To find them a model has to read splice-site strength, the
polypyrimidine tract and branch point, and exonic and intronic splicing
enhancers and silencers.

## Source

- Publication: Cheung, Insigne et al. 2019, Molecular Cell 73:183–194,
  https://doi.org/10.1016/j.molcel.2018.10.037 (author manuscript free at
  https://escholarship.org/uc/item/34t226m8).
- Data: `processed_data/snv/snv_data_clean.txt` in the authors' repository
  https://github.com/KosuriLab/MFASS at commit `9a8e4f27` (2019-04-12, the
  head of `master`), which the repository's README names as the file to work
  with. The authors' `scripts/snv/snv_data_clean.R` writes it from the
  per-bin read counts.
- Processing level: L3 task-ready. The recipe keeps the measured variants,
  derives the variant's position and applies the chromosome split.

## Input

`sequence`: the assayed sequence (`original_seq` upstream), 170 nt in DNA
letters, A/C/G/T only: the upstream intron (41–81 nt), the exon (18–99 nt,
median 81) and the downstream intron (30–71 nt), with the variant applied. It
is in the gene's own (sense) orientation for both strands: in all 2,339
wild-type exons of the library the 3' splice site AG sits just before the
exon, and the 5' splice site GT (or GC, in 13) just after it. The table's own
`sequence` column, which isn't in that orientation for minus-strand exons, is
not used.

One row per variant, 27,733 rows: every variant differs from its exon's
wild-type sequence at exactly one position, no two variants share a sequence,
and 14,130 sit in the exon, 7,595 in the upstream intron and 6,008 in the
downstream intron. Columns besides `sequence` and `label`:

| Column | What it holds |
|---|---|
| `dpsi`, `dpsi_r1`, `dpsi_r2` | The change in inclusion index against the wild type, the mean of the two replicates and each replicate (`v2_dpsi`, `v2_dpsi_R1`, `v2_dpsi_R2` upstream) |
| `wild_type_index` | The wild-type exon's inclusion index (0.50–1.00; median 0.95) |
| `wild_type_sequence` | The wild-type sequence of the variant's exon, 170 nt, for variant-pair models |
| `variant` | The upstream construct ID: the Ensembl exon ID and a three-digit number, as in `ENSE00000332835_007` |
| `exon` | The Ensembl exon ID: the grouping key. All variants of an exon are in one split |
| `region` | `exon`, `upstream_intron` or `downstream_intron`, in the sense orientation |
| `variant_position`, `exon_start`, `exon_end` | 0-based positions in `sequence`: the variant, the exon's first base, and one past its last base |
| `ref`, `alt` | The alleles, in the genome's forward strand as upstream gives them |
| `chromosome`, `strand`, `hg19_position` | The variant's locus (1-based, GRCh37) |

## Label

`label`: 1 for a splice-disrupting variant, 0 otherwise. Each construct's
inclusion index is the read-weighted mean of four Sort-seq bins of GFP
reporter cells (HEK293T), 0 for fully skipped and 1 for fully included; its
change against the wild type is computed per replicate and averaged (`dpsi`).
An SDV has `dpsi` ≤ −0.50, the authors' `strong_lof`; the recipe recomputes
the call and checks that it agrees with theirs.

The authors' script, before this recipe, keeps only constructs with at least
10 reads in each replicate, replicate inclusion indices within 0.20 of each
other, and a wild-type exon that is itself included (index ≥ 0.50), so that a
drop can be seen. The recipe then keeps the variants (`category` `mutant`)
with a measurement from the second sequencing run (`v2`), which the paper
uses, and drops the wild-type sequences and the designed controls that break
a splice site. That gives exactly the paper's numbers: 27,733 variants, of
which 1,050 (3.8%) are SDVs, around 2,198 exons, and the 1,050 SDVs are
exactly those of the authors' `sdv_simple_list.txt`. 2,185 of the exons have
at least one variant in the dataset.

## Splits

By chromosome, so that all variants of an exon are in one split, and so are
paralogous exons on one chromosome:

| Split | Chromosomes | Variants | Exons | SDVs | Exons with an SDV |
|---|---|---|---|---|---|
| train | chr1–12, chrX, chrY | 19,247 | 1,528 | 716 (3.7%) | 367 |
| val | chr13–15 | 2,279 | 170 | 82 (3.6%) | 41 |
| test | chr16–22 | 6,207 | 487 | 252 (4.1%) | 135 |

The rule was chosen on exon counts alone (about 70, 8 and 22% of exons),
before any model was run. The median exon has 13 variants, so a random split
would put sibling variants, which share 169 of 170 nt, in train and test.

## Metric

AUROC on the test variants, with AUPRC alongside (the positive class is 4.1%
of the test split, so a random AUPRC is 0.041). Report intervals that
resample whole exons (`group_col`): the variants of an exon share its
sequence and its wild-type inclusion. Optionally, Spearman correlation with
`dpsi` for the variants that are not SDVs, which asks for small effects.

The replicates bound what a model can reach, and here they hardly bind: the
two replicates disagree on the SDV call for 35 of the 27,733 variants (Cohen's
κ 0.98), and replicate 1's change ranks replicate 2's SDVs at AUROC 0.9999.
The continuous change is a different matter: the replicates agree on it at
Spearman 0.36 (Pearson 0.88), because most variants barely move inclusion.
That is why the label is the SDV call and not `dpsi`.

Floors that need no training, on the test split: how close the variant is to
an exon boundary reaches AUROC 0.70 (AUPRC 0.16); the wild-type exon's
inclusion, lower for SDVs, 0.73; GC content, lower for SDVs, 0.56.

## Known confounders

- **Distance to the splice sites.** SDVs concentrate at the exon boundaries:
  25.8% of the 1,197 variants within 2 nt of an exon boundary are SDVs,
  against 2.8% elsewhere, and 55.7% of the 88 intronic test variants within
  2 nt of one. Distance alone reaches AUROC 0.70 (Metric). Report the score
  for the variants more than 2 nt from a boundary as well, where the paper's
  point lies: most SDVs are elsewhere.
- **Wild-type inclusion.** An exon that the wild type includes only weakly
  (index near 0.50) is closer to the edge, and its variants are more often
  SDVs: wild-type inclusion alone reaches AUROC 0.73. A model sees only the
  variant's sequence, so it can learn the exon's strength from it; a high
  score is not on its own evidence that it reads the variant's effect.
  `wild_type_sequence` allows the variant-pair framing.
- **Exon families.** The 27,733 variants come from 2,185 exons, a median of
  13 each, and differ from each other by two nucleotides at most. Variant-level
  intervals are too narrow; resample exons.
- **Near-duplicates between splits.** A 20-mer index of the wild-type
  sequences finds two test exons that share a 20-mer with a train exon, and
  none in validation; no test or validation variant is identical to a train
  sequence. One pair is paralogous: `ENSE00001635327` (chr16, test, 23
  variants, 1 SDV) is 97% identical to `ENSE00001710254` (chr11, train), with
  a shared stretch of 69 nt. That is 0.4% of the test variants, and they stay
  in. gb-qc's MMseqs2 search (`evaluate-splits`) needs more memory than the
  7 GB machine where this was built; it is to be run on a larger machine.
- **gb-qc class report.** `gb-qc evaluate-classes` on all three splits flags
  none of its 1,397 checks (every one Pass), GC content included.
- **Library design.** The variants are rare ExAC variants (98.1% with global
  minor allele frequency below 0.5%, in the preprint, bioRxiv 199927), not disease-enriched. The exons
  sit in a fixed GFP minigene in HEK293T cells, with no genomic context beyond
  the 170 nt. Only exons that the wild type includes are in the dataset, so it
  asks about losing an exon, not gaining one.

## License

The upstream license, where it was read, whether it permits redistribution and
the evidence go in `licence` in `dataset.json`. In short: the authors'
repository, which the article names as the data source, has no licence file
and its README states no terms; the article is not open access. So
redistribution is unknown. The recipe downloads the table from the authors'
repository at build time, and nothing of it is committed here. Whether the
built data may go into `genomic-benchmarks-data` is for the maintainers to
decide, and asking the authors for a licence would settle it.

- This dataset: upstream's terms, which state no licence (CONTRIBUTING,
  "Licensing of contributions": CC BY 4.0 only where the upstream licence
  allows it). The recipe and this card are Apache-2.0, as code and
  documentation.
