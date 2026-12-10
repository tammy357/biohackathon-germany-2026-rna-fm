# WP3 contribution review guide

This contribution adds reusable diagnostics for frozen RNA representations.
It supports the project's native cache and an explicit compatibility route for
the separately downloaded workshop files. These routes retain distinct source
records; teaching embeddings are not presented as native adapter outputs.

## Suggested reading order

1. `features.py`, `common.py`, and `shared/probe.py`: feature definitions,
   alignment, selection protocol, numerical warnings and output records.
2. `residual.py`, `decodability.py`, `splits.py`, `suite.py`, `compare.py`:
   controls, paired differences and interpretation of property accessibility.
3. `visualize.py`, `stability.py`: training-fitted PCA, fixed sampled IDs,
   descriptive UMAP and layout sensitivity.
4. `groups.py`, `group_gains.py`, `tuning.py`: subgroup versus held-out-group
   experiments, group-disjoint validation and validation-only sensitivity.
5. `structure.py`, `maps.py`, `archive.py`, `structure_compare.py`:
   whole-RNA uncertainty, validation-selected maps and disclosed training caps.
6. `leakage_ids.py`, `leakage.py`, `debiasing.py`: verified positional mappings,
   paired subset sensitivity and comparisons between different populations.
7. `shared/cache.py`, `shared/nucleotide_labels.py`, `shared/grouped_probe.py`,
   `nucleotide.py`, `prepare_native_structure.py`, `native_demo.py`, and
   `models/local_window/`: explicit native nucleotide labels, RNA-level folds,
   stale-cache checks and a real local adapter demonstration.
8. Tests, CI, PROBE.md, DEMO.md, DATA_CONTEXT.md and VALIDATION.md.

## Decisions for the leads

- The residual baseline overlaps the separate work discussed in issue #91.
  Agree baseline definitions and output placement during review. This workflow
  currently records its baseline with each experiment so model/control runs are
  self-contained; comparison reports deduplicate equivalent scalar rows.
- The explicit per-sequence nucleotide-label arrays are a proposed convention,
  not a claim of prior WP1/WP2 approval. The PDB converter creates a local
  diagnostic collection, not an accepted WP1 recipe or public dataset release.
- Native sequence probes use the existing row-level protocol. Nucleotide probes
  and structural comparisons keep whole RNAs together for uncertainty estimates.
- Metadata decodability is exploratory. A high score is not evidence that the
  downstream predictor relies on that property, or that it learned a mechanism.
- Agree task-specific biological features separately. The standard baseline
  remains length plus mono-/dinucleotide frequencies, with no inferred MFE.

## Scope and limits

The implementation does not run foundation-model inference, infer absent
metadata, establish pretraining-overlap absence, or certify model rankings.
ArchiveII results use a recorded training cap. Full checksum auditing of all
downloaded arrays is separate from header inventory and row validation.

The CPU local-window adapter has no weights or training data. Its environment
is locked and isolated. Dataset/weight redistribution permissions are not
granted by this contribution. No downloaded data, weights, environments or
large generated results belong in the PR.

The contribution remains one branch/PR. The sections above organize review;
they do not require splitting the branch.
