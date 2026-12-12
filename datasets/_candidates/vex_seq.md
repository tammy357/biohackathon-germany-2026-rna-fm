# Vex-seq variant pairs (`vexseq_delta_psi`)

Predict the change in exon inclusion (ΔPSI) that a human genetic variant causes, from the reference and variant sequence of a short exon with its flanking introns in a splicing reporter.

**Status:** candidate, to be built as `vexseq_delta_psi` (the name issue #82 gives it). Regression on ref/alt variant pairs (ΔPSI); it needs a variant-pair representation, so it does not fit the current one-sequence-per-row QC as-is. The single-sequence framing of the same data is built as [`vexseq_psi`](../vexseq_psi/) (PSI per construct in HepG2, with K562 as a second label); the UPF1-knockdown framing (change in PSI when NMD is weakened) is issue #83, `vexseq_nmd`. The `vexseq_psi` README holds the source, input, license and confounder notes that this card used to carry; what follows is what the variant-pair framing still needs.

## Biological question
Can the model tell how a single nucleotide change (or small indel) in an exon, its splice sites or up to ~50 nt of intron shifts spliceosome recognition of an alternative exon? To solve it, a model has to know splice-site strength (5'SS/3'SS, branch point, polypyrimidine tract), exonic and intronic splicing enhancers and silencers (ESE/ESS, ISE/ISS), and how an effect depends on the exon's baseline inclusion.

## Source
- Publication: Adamson, Zhan & Graveley 2018, Genome Biology 19:71, https://doi.org/10.1186/s13059-018-1437-x
- Data: as in [`vexseq_psi/source.json`](../vexseq_psi/source.json), plus `processed_files/delta_PSI_values.tsv` in the same repository (2,055 variants with `delta_psi_K`, `delta_psi_H` and their mean). The CAGI5 HepG2 train/test files are mirrored in the MMSplice analysis repo (Apache-2.0 repo licence): https://github.com/gagneurlab/MMSplice_paper/tree/master/data/vexseq (`HepG2_delta_PSI_CAGI_training.csv`, `Vexseq_HepG2_delta_PSI_CAGI_test_true.tsv`); they fall under the CAGI data use agreement and are for comparison only.
- Processing level: L3 task-ready. Per-variant ΔPSI tables with hg19 coordinates, the full construct sequences and a published CAGI train/test split all exist.

## Input
- Ref and alt: both are available as sequences in `68_97_final_sequences_fixed.tsv` (the reference is the exon's `Control_Original` row, the alt the variant's row; `vexseq_psi` has both as rows, keyed by `exon` and `construct`). The CAGI files instead give only a variant spec (hg19 position, ref, alt, exon start/end), so a recipe would have to rebuild the sequences from hg19 or join them to the GitHub sequences.
- Three exons have variants but no reference construct (7 variants in all), so they have no ΔPSI.

## Label
- `delta_psi_H` / `delta_psi_K` (GitHub `delta_PSI_values.tsv`, 2,055 variants) or `HepG2_delta_psi` (CAGI).
- Units: ΔPSI in percentage points, from −100 to 100. ΔPSI = PSI(variant) − PSI(reference), from the replicate means.
- In the full table, the K562 and HepG2 ΔPSI have Pearson r = 0.91 (our computation). The paper reports that 76.45% of variants agree in direction between the two cell lines.

## Task type
Regression, on a ref/alt pair: predict ΔPSI from (ref, alt). This is the recommended framing and the CAGI one.
- Alternatives:
  - Multi-label regression over the two cell lines (ΔPSI in K562 and HepG2).
- Beyond the current QC tool, this needs:
  - ref/alt variant pairs (a schema extension)
  - optionally two cell lines as multi-label targets
  - a grouping key (exon ID) for group-aware splitting and duplicate checks (`vexseq_psi` carries `exon`)

## Splits
- Upstream CAGI5 split, by chromosome (checked in the mirrored files): train 957 variants on chr1–8 (52 exons), test 1,098 variants on chr9–22 and chrX (58 exons); the two sets share no exons. The CAGI page gives the counts as 958 and 1,099, probably counting the header line. The authors' `delta_PSI_values.tsv` holds exactly these 2,055 variants (957 on chr1–8, 1,098 on chr9–22 and X): the variants whose exon has a reference construct. The MMSplice paper (https://pmc.ncbi.nlm.nih.gov/articles/PMC6396468/) says "the remaining 1054 variants" were held out, but its exonic and intronic counts (572 + 526) give 1,098, it scores "all 1098 variants of the test set", and 1,098 minus its 44 indels is 1,054: 1,054 is probably the SNV count (our inference; the paper doesn't say).
- `vexseq_psi` uses this split with chr6 held out of train as validation; `vexseq_delta_psi` should reuse it, so that the two framings compare.

## Metric
- Pearson and Spearman correlation of predicted vs measured ΔPSI. The CAGI5 assessment also used RMSD and a 3-class (up/neutral/down) call from SD thresholds (https://pmc.ncbi.nlm.nih.gov/articles/PMC6744318/).
- MMSplice reports R = 0.68 on the test set vs 0.44 (HAL) and 0.26 (SPANR) (https://pmc.ncbi.nlm.nih.gov/articles/PMC6396468/).
- Spearman is the more robust choice because the ΔPSI distribution is heavy-tailed: in the training set the median is −0.12, the SD 14.3 and the range −88.7 to 53.9 (our computation).

## Known confounders
- **Baseline inclusion of the reference exon.** ΔPSI is bounded by [−refPSI, 100 − refPSI]. In the training set, |ΔPSI| correlates with `HepG2_ref_psi` at Spearman −0.23 (our computation), and highly included exons can only go down. A per-exon baseline (the exon's mean ΔPSI, or refPSI) may explain much of the variance.
- **Variant position class.** Variants in the canonical GT/AG dinucleotides have large, predictable effects, and position relative to the splice sites (`Vex-seq_positions.tsv`) is a strong shortcut. Stratify evaluation into exonic, splice-site and intronic variants.
- **Indels vs SNVs.** 91 indels among the 2,062 variants with counts, 44 in the CAGI test set per MMSplice. Length change alone may be predictive.
- **Controls.** The consensus/mutated splice-site controls have no ΔPSI and must stay out of `vexseq_delta_psi`.
- The sequence-level confounders (exon identity, GC, depth, library design) are in [`vexseq_psi/README.md`](../vexseq_psi/README.md#known-confounders).

## License
As recorded in [`vexseq_psi/dataset.json`](../vexseq_psi/dataset.json): the article is CC BY 4.0 with the CC0 waiver on its data, the repository README states MIT for the software, GEO states no licence. CAGI data are covered by the CAGI Data Use Agreement (http://genomeinterpretation.org/data-use-agreement.html); build from GitHub/GEO, not from the CAGI files.

## Triage notes
- Size: 2,055 variants with ΔPSI (957 train + 1,098 test in CAGI). Files are under 4 MB.
- Effort: easy once the ref/alt schema extension exists: the labels and sequences are ready, and `vexseq_psi` already has the sequences, the exon grouping and the split.
- Open questions:
  - Does gb-qc need a ref/alt "delta" mode before this dataset can be accepted?
  - Where does the 1,054 vs 1,098 test count come from?
