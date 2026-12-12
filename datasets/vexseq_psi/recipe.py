"""Recipe for vexseq_psi: percent spliced in (PSI) of a Vex-seq exon construct.

One row per construct of the Vex-seq library (Adamson, Zhan & Graveley 2018):
an alternative exon of 68-97 nt with its flanking intron, 161-166 nt of hg19
sequence in DNA letters, and the PSI measured for it in HepG2 cells (the
label) and in K562 cells (`psi_k562`). Both are the mean over three biological
replicates, as the authors' table gives them.

The construct table, `68_97_final_sequences_fixed.tsv`, has one row per
barcode: three barcodes per variant, four per control. The barcodes of one
construct share one `Sequence`, so they collapse to one row. `Final Sequence`,
which adds the reporter flanks and the barcode, is not used. The labels come
from `read_counts_PSI_values.tsv`, keyed by the construct ID
`<chromosome>_<hg19 position>_<ref>_<alt>`, where the controls are
`<chromosome>_<position>_Control_<Original|Consensus|Mutated>`.

Splits follow the CAGI5 Vex-seq challenge: chromosomes 1-8 train, 9-22 and X
test. Validation is chr6, held out of train: the training chromosome whose
constructs come closest to one seventh of the training set while holding more
than a handful of exons (9 exons, 160 constructs; chr2 would be 210 and chr1
361). It was chosen on these counts, before any model was run. Every construct
of an exon (its reference, its variants and its splice-site controls) sits in
one split, because they share about 160 nt and the exon's baseline inclusion.
Rows are sorted by chromosome, exon, construct type and construct ID.
"""

from pathlib import Path

import pandas as pd

SEQUENCES = "68_97_final_sequences_fixed.tsv"
COUNTS = "read_counts_PSI_values.tsv"

TEST_CHROMOSOMES = {f"chr{n}" for n in range(9, 23)} | {"chrX"}
VALIDATION_CHROMOSOME = "chr6"
TRAIN_CHROMOSOMES = {f"chr{n}" for n in range(1, 9)} - {VALIDATION_CHROMOSOME}

# The `class` column of the counts table, and the name and sort order used here.
CONSTRUCT_TYPES = {"Reference": "reference", "Variant": "variant",
                   "Consensus": "consensus", "Mutated": "mutated"}


def chromosome_number(chromosome):
    """chr1 ... chr22, chrX as 1 ... 23, for sorting."""
    return 23 if chromosome == "chrX" else int(chromosome.removeprefix("chr"))


def constructs(raw_dir):
    """One row per construct: its sequence, locus and PSI in both cell lines."""
    barcodes = pd.read_csv(raw_dir / SEQUENCES, sep="\t", dtype=str)
    barcodes["construct"] = (barcodes["chromosome"] + "_" + barcodes["position"] + "_"
                             + barcodes["reference"] + "_" + barcodes["alternative"])
    seqs = barcodes.drop_duplicates("construct")
    if (barcodes.groupby("construct")["Sequence"].nunique() != 1).any():
        raise ValueError(f"{SEQUENCES}: the barcodes of a construct differ in Sequence")
    if seqs["Sequence"].duplicated().any():
        raise ValueError(f"{SEQUENCES}: two constructs share one Sequence")

    counts = pd.read_csv(raw_dir / COUNTS, sep="\t")
    counts = counts.rename(columns={"variant": "construct"})
    if counts["construct"].duplicated().any():
        raise ValueError(f"{COUNTS}: a construct appears twice")
    missing = set(counts["construct"]) - set(seqs["construct"])
    if missing:
        raise ValueError(f"{COUNTS}: {len(missing)} constructs have no sequence")

    table = counts.merge(seqs, on="construct", how="inner")
    table = pd.DataFrame({
        "sequence": table["Sequence"],
        "label": table["mean_PSI_H"],
        "psi_k562": table["mean_PSI_K"],
        "reads_hepg2": table[["H1_in", "H1_out", "H2_in", "H2_out", "H3_in", "H3_out"]].sum(axis=1),
        "reads_k562": table[["K1_in", "K1_out", "K2_in", "K2_out", "K3_in", "K3_out"]].sum(axis=1),
        "construct": table["construct"],
        "construct_type": table["class"].map(CONSTRUCT_TYPES),
        "exon": table["chromosome"] + ":" + table["Exon up"] + "-" + table["Exon down"],
        "chromosome": table["chromosome"],
        "strand": table["strand"],
        "position": table["position"].astype(int),
    })
    if table["construct_type"].isna().any():
        raise ValueError(f"{COUNTS}: a class other than {', '.join(CONSTRUCT_TYPES)}")
    if table[["label", "psi_k562"]].isna().any().any():
        raise ValueError(f"{COUNTS}: a construct without a mean PSI")

    order = table["construct_type"].map({t: i for i, t in enumerate(CONSTRUCT_TYPES.values())})
    table = table.assign(_chromosome=table["chromosome"].map(chromosome_number),
                         _exon_start=table["exon"].str.split(":").str[1].str.split("-").str[0].astype(int),
                         _type=order)
    table = table.sort_values(["_chromosome", "_exon_start", "exon", "_type", "position", "construct"])
    return table.drop(columns=["_chromosome", "_exon_start", "_type", "position"]).reset_index(drop=True)


def split(table):
    """The CAGI5 chromosome split, with chr6 held out of train as validation."""
    where = table["chromosome"]
    parts = {"train": table[where.isin(TRAIN_CHROMOSOMES)],
             "val": table[where == VALIDATION_CHROMOSOME],
             "test": table[where.isin(TEST_CHROMOSOMES)]}
    if sum(len(part) for part in parts.values()) != len(table):
        raise ValueError("a construct is on a chromosome outside chr1-22, chrX")
    exons = [set(part["exon"]) for part in parts.values()]
    if exons[0] & exons[1] or exons[0] & exons[2] or exons[1] & exons[2]:
        raise ValueError("an exon is in two splits")
    return {name: part.reset_index(drop=True) for name, part in parts.items()}


def build(raw_dir: Path) -> dict[str, pd.DataFrame]:
    return split(constructs(Path(raw_dir)))
