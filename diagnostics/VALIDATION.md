# WP3 validation record

Validated on 8 December 2026. Data, predictions and generated figures remain
outside Git; keep their run.json files beside the scalar results. The latest
test/provenance fixes do not alter the probe grid, metrics or selected datasets.

## Repository checks

- 48 focused tests passed in both Windows and WSL before final review.
- All 50 final focused tests passed directly in WSL. Final review added
  regression coverage for structural solver-warning records and for a whole-RNA
  classification fold missing a class.
- Structure check passes for three datasets and three models.
- The end-to-end smoke test passed on Windows and WSL with k-mer AUROC
  0.9305695665. CI runs focused tests before the existing smoke test.
- No data, weights or environments are included. Whitespace checks pass.

## Real-data demonstrations exercised

| Demonstration | Scope |
|---|---|
| BEACON MRL | Full supplied 34,800/7,600/7,600 splits; residual scores, properties, split distributions and controls |
| MRL representation comparison | RNA-FM, UTR-LM and Orthrus final-layer embeddings, available random-seed0 counterparts, and 1-4-mers |
| PCA/UMAP | Fixed RNA IDs, training-fitted preprocessing and two-seed geometry comparison |
| BEACON Isoform | Full subgroup scores, paired subgroup gains and all nine full library holdouts |
| Isoform metadata decodability | Trained/untrained RNA-FM and k-mers on identical 1,200-row-per-split development samples |
| Planted GC and matched counterpart | Full supplied inputs; original/cleaned comparison rerun with max_iter=5000 and no recorded convergence warnings |
| Long-mRNA MRL | Full supplied sequence-level residual evaluation |
| PDB nucleotide probes | VL1 training/CV, TS evaluation; trained/untrained RNA-FM and local-window control |
| PDB maps | All available attention layers/heads selected on VL1 only, then evaluated on TS |
| ArchiveII | All nine held-out families, 5,000 sampled training nucleotides per experiment and all test nucleotides |
| Native nucleotide example | Real PDB local collection -> local_window adapter -> native cache -> grouped probe, on Windows and WSL |
| WP1 similarity connection | Existing local QC report; historical hashes and alignments checked, seven test RNAs flagged at cutoff 90, then native k-mer leakage sensitivity |
| Inventory | 105 readable cache/index headers; not a full numerical/checksum audit |

## Selected observations

- Full MRL Spearman: trained RNA-FM 0.3411, untrained RNA-FM 0.1400, QC features
  0.2913 and 1-4-mers 0.7110. The RNA-FM/QC joint score was 0.3800.
- MRL split GC distributions differ; validation/test length distributions match.
  These are descriptive findings, not proof of leakage. DATA_CONTEXT.md explains
  the published split context and the unresolved exact target normalization.
- For 1,500 identical plotted RNAs, two UMAP seeds gave mean 15-neighbour overlap
  0.514 and sampled distance Spearman 0.724. PCA was unchanged.
- Eight of nine Isoform embedding-minus-QC subgroup Spearman pointwise intervals
  were above zero. One crossed zero. These are exploratory intervals without
  simultaneous multiple-comparison adjustment.
- With Simple held out, RNA-FM/QC/joint Spearman was 0.0857/0.0965/0.0815;
  embedding/joint gains over QC had intervals crossing zero.
- Isoform library recovery was almost perfect even without trained weights:
  development-sample accuracy 0.9942 trained, 0.9942 untrained and 0.9967 k-mers.
  This is category accessibility, not evidence that an APA predictor uses it.
- Validation-only alpha sensitivity retained the original Simple embedding/joint
  choice of 1e6 and the original k-mer joint choice of .001. The official grid
  and test scores were not changed. Endpoint warnings are retained where present.
- PDB trained-minus-untrained nucleotide AUROC difference was 0.01850, with
  whole-RNA interval [-0.01072, 0.05266]. The local-window differences also had
  intervals crossing zero.
- VL1 selected trained body_6/head 11 and untrained body_10/head 10. On 70 TS
  RNAs, trained-minus-untrained map micro-F1 difference was 0.16909
  [0.13928, 0.20310]; macro-RNA AUPRC difference was 0.25645
  [0.20015, 0.31775]. Both PDB control runs and the summary completed in WSL.
- Native local-window AUROC 0.6543921574 and AUPRC 0.8111483903 matched exactly
  across Windows/WSL. Alpha 100; 40 training and 70 test RNAs; 3,338 and 7,653
  labelled nucleotides. Unresolved positions remain in cache coordinates and
  are excluded from fitting/scoring.

## Resources and remaining limits

The WSL native probe used about 8.6 seconds and 274 MiB peak process RSS under
Python 3.15.2 with numerical threads limited to one. The Windows full Isoform
holdout sweep took about 512 seconds/1.36 GiB peak; capped ArchiveII about
462 seconds/2.04 GiB peak. These are measured conditions, not hardware promises.

WSL's untrained PDB probe was slow while using nearly all eight logical CPUs;
the remaining stages completed after limiting numerical threads. New run
records retain explicit thread environment settings. The uv hardlink warning
was followed by successful copying/installation and was not a test failure.

No architecture-wide ranking or causal interpretation follows. Pretraining
overlap remains a model-specific review item. ArchiveII training is capped;
exact MRL normalization and further task-specific feature definitions remain
unresolved. The native nucleotide-label convention requires team review; the
local converter is not a public WP1 release.
