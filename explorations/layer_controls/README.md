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

About 7 hours on 28 cores without a GPU. `run.sh` builds the datasets, embeds,
and runs `layer_controls.py`, whose docstring describes the tables it writes.
It starts with a pilot: each model and one untrained copy on the smallest
dataset, through every step, so a problem shows after 20 minutes. What it has
embedded stays cached, so a second start continues where the first stopped.

## What it needs

This branch holds `main` with three pull requests that are still open:
`group_col` (#115), the random-weight controls (#131) and the two Vex-seq
datasets (#85, #87), whose dataset cards declare `"group_col": "exon"` here.

## Results

To be added once the run has finished.
