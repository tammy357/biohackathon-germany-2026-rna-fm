# Layer by layer: a trained model against its own untrained copies

Does a probe read more from a trained model's embeddings than from the same
architecture with random weights, and at which layer?

`diagnostics/PROBE.md` asks for a random-weight control next to every model.
One untrained copy is not enough: its score depends on the seed. So this
exploration runs several copies, at every layer, and scores them with the
statistics of the probe protocol.

## Design

- **Models**: RNA-FM (`rna_fm`, variant `default`) and structRFM (variant
  `mean`). Both give the mean of the nucleotide vectors at sequence level, so
  layer 0 is close to base composition for a trained model and for a copy.
- **Controls**: the random-weight controls of the adapters (`--random-seed`):
  20 seeds on the main dataset, 5 on the others.
- **Layers**: all of them, 0 (the input embeddings) to 12, from one forward
  pass each (`--layers all`).
- **Datasets**:
  - `vexseq_psi`, the main dataset: exon inclusion of 2,385 constructs. Its
    test split has 1,272 rows from 60 exons, and the intervals resample exons
    (`group_col`).
  - `planted_gc_matched`: a planted motif without the GC shortcut. A model
    that knows motifs can beat its untrained copy here.
  - `planted_gc`: the same motif with GC content as a shortcut. An untrained
    copy can read GC content, so it should score well too.
  - `vexseq_nmd`: no model has scored above zero. It shows how far the
    scores of the copies spread by chance.
- **Probe**: the functions of `shared.probe`, so the last layer's score equals
  that of `diagnostics.residual`. The script checks this on every run.
- **The test**: the layer is chosen on the validation split, separately for
  the trained model and for each copy, and compared once on the test split.
  The table by layer describes; it tests nothing.
- **Power**: from the bootstrap standard error of each difference, the
  smallest difference that the test split can detect, and the number of
  groups a test split would need.

## Run it

```bash
nohup bash explorations/layer_controls/run.sh > run.log 2>&1 &
```

About 8.5 hours on 28 cores without a GPU (8 h 24 min on the de.NBI VM). The comment at the top of `run.sh` gives the settings for the run on `mfass_sdv`, the larger splicing dataset that the power analysis below asks for. `run.sh` builds the datasets, embeds,
and runs `layer_controls.py`, whose docstring describes the tables it writes.
It starts with a pilot: each model and one untrained copy on the smallest
dataset, through every step, so a problem shows after 20 minutes. What it has
embedded stays cached, so a second start continues where the first stopped.

## What it needs

This branch holds `main` with three pull requests that are still open:
`group_col` (#115), the random-weight controls (#131) and the two Vex-seq
datasets (#85, #87), whose dataset cards declare `"group_col": "exon"` here. The branch `layer-controls-mfass` adds `mfass_sdv`, proposed in its own pull request.

## Results

From one run of `run.sh` at commit `1e9b1f1` on 12 December 2026, on the
de.NBI VM (28 cores, no GPU): 2,048 probes, no failed step, and the last
layer's score equal to that of `shared.probe.probe()` on every dataset.
The figure is in the comment on #103.

### The test: the layer chosen on the validation split

The probe on the embedding alone. "Copies" is the mean over the untrained
copies, each scored at its own layer chosen on the validation split. The
interval of the difference resamples the test units and the copies together;
"copies ≥ trained" counts the copies that score at least the trained model, and
the rank p-value is (1 + that count) / (copies + 1).

| Dataset (metric, test units) | Model | Layer | Trained | Copies | Trained − copies [95%] | Copies ≥ trained | Rank p |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| vexseq_psi (Spearman, 60 exons) | RNA-FM | 3 | 0.298 | 0.102 | 0.196 [−0.005, 0.379] | 0 of 20 | 0.048 |
| vexseq_psi | structRFM (mean) | 5 | 0.077 | 0.082 | −0.005 [−0.211, 0.183] | 14 of 20 | 0.714 |
| planted_gc_matched (AUROC, 248 rows) | RNA-FM | 11 | 0.634 | 0.526 | 0.108 [0.017, 0.202] | 0 of 5 | 0.167 |
| planted_gc_matched | structRFM (mean) | 9 | 0.746 | 0.499 | 0.247 [0.165, 0.332] | 0 of 5 | 0.167 |
| planted_gc (AUROC, 500 rows) | RNA-FM | 6 | 0.857 | 0.829 | 0.027 [0.006, 0.050] | 0 of 5 | 0.167 |
| planted_gc | structRFM (mean) | 9 | 0.878 | 0.829 | 0.049 [0.027, 0.074] | 0 of 5 | 0.167 |
| vexseq_nmd (Spearman, 58 exons) | RNA-FM | 4 | 0.042 | 0.000 | 0.042 [−0.106, 0.190] | 0 of 5 | 0.167 |
| vexseq_nmd | structRFM (mean) | 3 | 0.114 | −0.042 | 0.155 [−0.005, 0.313] | 0 of 5 | 0.167 |

With 5 copies the smallest possible rank p-value is 0.167, so on the three
smaller datasets only the intervals can show a difference.

### What it shows

- **Training adds something on the planted motif, in the middle layers.** On
  `planted_gc_matched` both trained models beat every untrained copy, structRFM
  by 0.25 and RNA-FM by 0.11. The gain shows from layer 5 for RNA-FM (intervals
  above zero at layers 5–11, largest at layer 8) and only at layers 9–11 for
  structRFM; at the last layer it is smaller (RNA-FM 0.097 [−0.000, 0.197],
  structRFM 0.086 [−0.010, 0.181]). The k-mer baseline (0.873) still beats every
  layer of both models (best: structRFM layer 10, 0.754).
- **Layer 0 is the sanity check, and it holds.** At the input embeddings the
  trained model and its copies score the same on every dataset (differences
  between −0.015 and 0.035, every interval including zero).
- **On vexseq_psi, a hint for RNA-FM and nothing for structRFM.** RNA-FM at its
  validation-chosen layer beats all 20 copies (rank p = 0.048, the smallest
  that 20 copies allow), but the interval of the difference reaches −0.005, and
  with two models tested the Holm-corrected rank p-value is 0.095. structRFM's
  validation split chooses layer 5, where it scores as its copies do; its best
  test scores (layers 8–10, up to 0.353) were not chosen on validation and so
  test nothing.
- **Untrained copies already reach the QC baseline on vexseq_psi.** The mean of
  the copies is between 0.08 and 0.19 at every layer, against 0.204 for the QC
  features
  (length and composition). Much of what either model offers there is
  available without training.
- **vexseq_nmd: no signal.** Neither trained model's score at its
  validation-chosen layer has an interval above zero, and the QC and k-mer
  baselines score 0.019 and −0.000.
- **Between the models at the last layer, nothing on the Vex-seq datasets**:
  every exon-level interval includes zero, and no Holm-corrected p-value is
  below 0.5. On the planted datasets k-mer beats every model (Holm p = 0.010).

### What the test splits can detect

From the bootstrap standard error of each difference, at 80% power and 5%
two-sided (`power.tsv`):

| Dataset | Trained − copies, detectable from | Units for 0.10 | Units for 0.05 |
| --- | --- | ---: | ---: |
| vexseq_psi (60 exons) | 0.26 (RNA-FM), 0.28 (structRFM) | 417, 478 exons | 1,667, 1,909 exons |
| vexseq_nmd (58 exons) | 0.21, 0.23 | 244, 296 exons | 973, 1,184 exons |
| planted_gc_matched (248 rows) | 0.13, 0.12 | 432, 363 rows | 1,728, 1,451 rows |
| planted_gc (500 rows) | 0.032, 0.033 | 50, 55 rows | 199, 220 rows |

The Vex-seq test splits are seven to eight times too small to detect a
difference of 0.10 between a trained model and its copies.

### What it suggests for the benchmark

- Report untrained copies next to every model (`--random-seed`, #131), several
  seeds rather than one: on vexseq_psi the 20 copies of one model at one
  layer span 0.23 to 0.46 in Spearman ρ.
- Do not take the last layer as the default without checking: on the planted
  motif both models lose most of their advantage there.
- Report intervals over exons (`group_col`, #115) and the detectable
  difference next to every comparison on the Vex-seq datasets.
