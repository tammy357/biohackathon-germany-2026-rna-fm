# Dataset context for the demonstrations

"Full" in these commands means all rows of the **downloaded teaching subset**,
not necessarily the complete publication dataset. Workshop and source counts
must not be interchanged in slides or reports.

## BEACON mean ribosome loading

BEACON describes synthetic 5′UTRs for training/validation and a human 5′UTR
test set matched in length. This provides a domain-transfer context for our
observed GC shift; it does not prove which biological factor causes it. See
[the BEACON paper, Appendix A.2.9](https://papers.nips.cc/paper_files/paper/2024/file/a8ea503d91320fcfe12cba61c8a6d285-Paper-Datasets_and_Benchmarks_Track.pdf#page=21).

Our files contain 34,800 training, 7,600 validation and 7,600 test sequences,
25–100 nt long. Rows are individual reporter sequences; the target is the
stored MRL-associated label. Negative target values must not be presented as
negative ribosome counts. We have not established the exact upstream label
normalization formula from the inspected files, so retain the stored scale.

The upstream evaluation script's `r^2` is squared Pearson correlation. Our
`r2` is the squared-error coefficient from sklearn; the two are not numerically
equivalent. Frozen linear probes also differ from the upstream downstream
training setup. Do not compare their numbers as identical benchmark protocols.
See [the upstream evaluation code](https://github.com/terry-r123/RNABenchmark/blob/main/downstream/train_mean_ribosome_loading.py).

## BEACON Isoform

The APA task concerns proximal polyadenylation-site usage in reporter sequences.
BEACON describes read-count-aware preparation across experimental libraries,
not an ordinary random split of interchangeable contexts. Our library holdout
is an additional experiment, rather than a reproduction of that source split.
See [BEACON, Appendix A.2.6](https://papers.nips.cc/paper_files/paper/2024/file/a8ea503d91320fcfe12cba61c8a6d285-Paper-Datasets_and_Benchmarks_Track.pdf#page=20)
and [APARENT](https://apa.cs.washington.edu/).

Our subset contains 50,001 fixed-length 186-nt inputs and nine library labels.
The source target column is `proximal_isoform_proportion`, represented as `label`
in the teaching covariates. `library` is experimental provenance, not a Python
package or a target class. `library_index` is an encoding of that provenance;
its numerical order is not a biological quantity. Exact scaffold/randomization
definitions of each library name should be checked with a domain tutor before
giving mechanistic interpretations. Names alone are insufficient evidence.

The [curated collection card](https://huggingface.co/datasets/genomic-benchmarks/BEACON)
documents the larger source releases and permanent row identifiers. The demo's
SOURCES.md pins the particular release/checksums used by Lambert; current web
cards are context, not a replacement for pinned local provenance.

## Long-mRNA MRL

These are related reporter-assay inputs with a shared context and a short
variable region. Our inspected teaching inputs have a 25-nt common prefix and
a 780-nt common suffix, with 25–100 nt varying. Long input length alone does
not establish long-range biological reasoning. The generic baseline uses the
whole input; variable-region analyses would be separately declared comparisons.

## PDB and ArchiveII

Rows identify RNAs, and structural labels identify nucleotide positions/base
pairs. Unresolved PDB positions are excluded. Nucleotides from one RNA must stay
together in folds and bootstrap draws. ArchiveII `label` in the sequence-level
covariates names an RNA family; it is **not** the paired/unpaired nucleotide
target. The nucleotide target is constructed from gold base pairs.

PDB VL1 is used as probe training with whole-RNA CV; TS is evaluation. For map
selection, VL1 chooses the head and threshold. ArchiveII holds a family out of
both training and validation. Shared source provenance, possible pretraining
overlap and homology still need consideration; these workflows cannot infer
training-data contamination from embeddings alone.
