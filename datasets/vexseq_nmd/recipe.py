"""Recipe for vexseq_nmd: change in exon inclusion when NMD is weakened.

One row per construct of the Vex-seq library (Adamson, Zhan & Graveley 2018)
that was assayed in K562 cells with a scrambled shRNA (control) and with an
shRNA against UPF1 (knockdown), three replicates each. The label is the
construct's PSI under UPF1 knockdown minus its PSI under control, each the
mean over the three replicates, in percentage points. The sequence is the
construct's 161-166 nt of hg19 sequence in DNA letters, as in vexseq_psi.

The six per-replicate tables come from GEO (GSM3098255-GSM3098260): one row
per construct with inclusion, exclusion and other read counts and PSI. Each
holds the same 2,163 constructs, with one construct repeated as an identical
row. A construct is kept only if it has a value in all six replicates; none is
dropped from these files. The sequence comes from the library table of the
authors' repository (one row per barcode; the barcodes of a construct share
one `Sequence`), keyed by the construct ID
`<chromosome>_<hg19 position>_<ref>_<alt>`, or
`<chromosome>_<position>_Control_Original` for a reference.

Splits are those of vexseq_psi (issue #82): the CAGI5 chromosome split, chr1-8 train
and chr9-22 and X test, with chr6 held out of train as validation, every
construct of an exon in one split. Rows are sorted by chromosome, exon,
construct type (reference first) and construct ID.
"""

from pathlib import Path

import pandas as pd

SEQUENCES = "68_97_final_sequences_fixed.tsv"
CONTROL = ["GSM3098255_K562_rep1_scrambled_KD_PSI.tsv.gz",
           "GSM3098256_K562_rep2_scrambled_KD_PSI.tsv.gz",
           "GSM3098257_K562_rep3_scrambled_KD_PSI.tsv.gz"]
KNOCKDOWN = ["GSM3098258_K562_rep1_UPF1_KD_PSI.tsv.gz",
             "GSM3098259_K562_rep2_UPF1_KD_PSI.tsv.gz",
             "GSM3098260_K562_rep3_UPF1_KD_PSI.tsv.gz"]

TEST_CHROMOSOMES = {f"chr{n}" for n in range(9, 23)} | {"chrX"}
VALIDATION_CHROMOSOME = "chr6"
TRAIN_CHROMOSOMES = {f"chr{n}" for n in range(1, 9)} - {VALIDATION_CHROMOSOME}

CONSTRUCT_TYPES = ["reference", "variant"]


def chromosome_number(chromosome):
    """chr1 ... chr22, chrX as 1 ... 23, for sorting."""
    return 23 if chromosome == "chrX" else int(chromosome.removeprefix("chr"))


def replicate(raw_dir, name):
    """One replicate's PSI and depth (inclusion plus exclusion reads) by construct."""
    table = pd.read_csv(raw_dir / name, sep="\t")
    repeated = table[table["variant"].duplicated(keep=False)]
    if repeated.drop_duplicates().shape[0] != repeated["variant"].nunique():
        raise ValueError(f"{name}: a construct appears twice with different values")
    table = table.drop_duplicates("variant").set_index("variant")
    if table["PSI"].isna().any():
        raise ValueError(f"{name}: a construct without PSI")
    return pd.DataFrame({"psi": table["PSI"],
                         "reads": table["inclusion_reads"] + table["exclusion_reads"]})


def condition(raw_dir, names):
    """The mean PSI and the summed depth over a condition's replicates, for the
    constructs that every replicate has."""
    tables = [replicate(raw_dir, name) for name in names]
    index, seen = tables[0].index, set(tables[0].index)
    for table in tables[1:]:
        index = index.intersection(table.index)
        seen |= set(table.index)
    psi = pd.concat([table.loc[index, "psi"] for table in tables], axis=1).mean(axis=1)
    reads = pd.concat([table.loc[index, "reads"] for table in tables], axis=1).sum(axis=1)
    return pd.DataFrame({"psi": psi, "reads": reads}), seen


def sequences(raw_dir):
    """The sequence and locus of each construct, from the barcode table."""
    barcodes = pd.read_csv(raw_dir / SEQUENCES, sep="\t", dtype=str)
    barcodes["construct"] = (barcodes["chromosome"] + "_" + barcodes["position"] + "_"
                             + barcodes["reference"] + "_" + barcodes["alternative"])
    if (barcodes.groupby("construct")["Sequence"].nunique() != 1).any():
        raise ValueError(f"{SEQUENCES}: the barcodes of a construct differ in Sequence")
    seqs = barcodes.drop_duplicates("construct").set_index("construct")
    if seqs["Sequence"].duplicated().any():
        raise ValueError(f"{SEQUENCES}: two constructs share one Sequence")
    return pd.DataFrame({
        "sequence": seqs["Sequence"],
        "construct_type": seqs["reference"].map(
            lambda ref: "reference" if ref == "Control" else "variant"),
        "control": seqs["alternative"].where(seqs["reference"] == "Control"),
        "exon": seqs["chromosome"] + ":" + seqs["Exon up"] + "-" + seqs["Exon down"],
        "chromosome": seqs["chromosome"],
        "strand": seqs["strand"],
        "position": seqs["position"].astype(int),
    })


def constructs(raw_dir):
    """One row per construct with a value in all six replicates."""
    control, seen_control = condition(raw_dir, CONTROL)
    knockdown, seen_knockdown = condition(raw_dir, KNOCKDOWN)
    index = control.index.intersection(knockdown.index)
    dropped = len(seen_control | seen_knockdown) - len(index)
    print(f"{len(index)} constructs with a value in all six replicates, {dropped} dropped")

    seqs = sequences(raw_dir)
    missing = set(index) - set(seqs.index)
    if missing:
        raise ValueError(f"{len(missing)} constructs have no sequence in {SEQUENCES}")
    seqs = seqs.loc[index]
    if (seqs["control"].dropna() != "Original").any():
        raise ValueError("a splice-site control (Consensus or Mutated) is in the knockdown data")

    table = pd.DataFrame({
        "sequence": seqs["sequence"],
        "label": knockdown.loc[index, "psi"] - control.loc[index, "psi"],
        "psi_control": control.loc[index, "psi"],
        "psi_upf1": knockdown.loc[index, "psi"],
        "reads_control": control.loc[index, "reads"],
        "reads_upf1": knockdown.loc[index, "reads"],
        "construct": index,
        "construct_type": seqs["construct_type"],
        "exon": seqs["exon"],
        "chromosome": seqs["chromosome"],
        "strand": seqs["strand"],
    })
    table = table.assign(_chromosome=table["chromosome"].map(chromosome_number),
                         _exon_start=table["exon"].str.split(":").str[1].str.split("-").str[0].astype(int),
                         _type=table["construct_type"].map(CONSTRUCT_TYPES.index),
                         _position=seqs["position"])
    table = table.sort_values(["_chromosome", "_exon_start", "exon", "_type", "_position", "construct"])
    return table.drop(columns=["_chromosome", "_exon_start", "_type", "_position"]).reset_index(drop=True)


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
