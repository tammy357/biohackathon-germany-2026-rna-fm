"""Recipe for mfass_sdv: does a single-nucleotide variant disrupt exon recognition?

One row per variant of the MFASS SNV library (Cheung, Insigne et al. 2019): an
exon of 18-99 nt with its flanking intron, 170 nt of human sequence in the
gene's own orientation, carrying one ExAC single-nucleotide variant. The label
is the authors' splice-disrupting variant (SDV) call: the exon's inclusion
index drops by 0.50 or more against the wild-type sequence of the same exon
(v2_dpsi <= -0.50), measured by Sort-seq in HEK293T cells.

The input is the authors' cleaned table, `snv_data_clean.txt`, which their
`scripts/snv/snv_data_clean.R` writes. That script already keeps only
constructs with at least 10 reads in both replicates, replicate inclusion
indices within 0.20 of each other, and a wild-type exon that is itself
included (natural inclusion index >= 0.50). This recipe keeps the rows of
category `mutant` that have a v2 measurement: 27,733 variants, of which 1,050
are SDVs, as in the paper. The wild-type sequences (`natural`) and the designed
splice-site breaking controls (`control`) are dropped; the wild-type sequence of
each variant's exon is kept as a column.

`original_seq` is the assayed sequence in sense orientation: in all 2,339
wild-type exons the 3' splice site AG sits just before the exon and the 5'
splice site GT (or GC) just after it. The table's `sequence` column is not used.
For minus-strand exons, `intron2_len` is the upstream (sense) intron.

Splits are by chromosome, so that every variant of an exon is in one split and
paralogous exons on one chromosome stay together: chromosomes 16-22 test, 13-15
validation, the rest (1-12, X, Y) train. The rule was chosen on exon counts
alone (about 70/8/22% of exons), before any model was run. Rows are sorted by
chromosome, exon and position.
"""

from pathlib import Path

import pandas as pd

TABLE = "snv_data_clean.txt"

TEST_CHROMOSOMES = {f"chr{n}" for n in range(16, 23)}
VALIDATION_CHROMOSOMES = {"chr13", "chr14", "chr15"}
SDV_THRESHOLD = -0.50

REGIONS = {"upstr_intron": "upstream_intron", "exon": "exon",
           "downstr_intron": "downstream_intron"}


def chromosome_number(chromosome):
    """chr1 ... chr22, chrX, chrY as 1 ... 24, for sorting."""
    name = chromosome.removeprefix("chr")
    return {"X": 23, "Y": 24}.get(name) or int(name)


def variants(raw_dir):
    """One row per measured variant: its sequence, SDV call and context."""
    table = pd.read_csv(raw_dir / TABLE, sep="\t", low_memory=False)
    table = table[(table["category"] == "mutant") & table["v2_dpsi"].notna()]
    if table["id"].duplicated().any():
        raise ValueError(f"{TABLE}: a variant appears twice")
    if not table["original_seq"].str.fullmatch("[ACGT]{170}").all():
        raise ValueError(f"{TABLE}: a sequence that is not 170 nt of A/C/G/T")

    sdv = table["v2_dpsi"] <= SDV_THRESHOLD
    upstream = table["intron1_len"].where(table["strand"] == "+", table["intron2_len"]).astype(int)
    exon_len = table["exon_len"].astype(int)
    position = [next(i for i, (a, b) in enumerate(zip(seq, wt)) if a != b)
                for seq, wt in zip(table["original_seq"], table["nat_seq"])]
    differences = [sum(a != b for a, b in zip(seq, wt))
                   for seq, wt in zip(table["original_seq"], table["nat_seq"])]
    if any(d != 1 for d in differences):
        raise ValueError(f"{TABLE}: a variant that differs from its wild type at more than one position")

    out = pd.DataFrame({
        "sequence": table["original_seq"].values,
        "label": sdv.astype(int).values,
        "dpsi": table["v2_dpsi"].round(6).values,
        "dpsi_r1": table["v2_dpsi_R1"].round(6).values,
        "dpsi_r2": table["v2_dpsi_R2"].round(6).values,
        "wild_type_index": table["nat_v2_index"].round(6).values,
        "wild_type_sequence": table["nat_seq"].values,
        "variant": table["id"].values,
        "exon": table["ensembl_id"].values,
        "region": table["label"].map(REGIONS).values,
        "variant_position": position,
        "exon_start": upstream.values,
        "exon_end": (upstream + exon_len).values,
        "ref": table["ref_allele"].values,
        "alt": table["alt_allele"].values,
        "chromosome": table["chr"].values,
        "strand": table["strand"].values,
        "hg19_position": table["snp_position"].astype(int).values,
    })
    if out["region"].isna().any():
        raise ValueError(f"{TABLE}: a variant outside the exon and its two introns")
    if (out["wild_type_sequence"] == out["sequence"]).any():
        raise ValueError(f"{TABLE}: a variant identical to its wild type")
    if out["label"].sum() != (table["strong_lof"].astype(str).str.upper() == "TRUE").sum():
        raise ValueError(f"{TABLE}: the SDV call differs from the authors' strong_lof")

    out = out.assign(_chromosome=out["chromosome"].map(chromosome_number))
    out = out.sort_values(["_chromosome", "exon", "variant_position", "alt", "variant"])
    return out.drop(columns="_chromosome").reset_index(drop=True)


def split(table):
    """Chromosomes 16-22 test, 13-15 validation, the rest train."""
    where = table["chromosome"]
    parts = {"train": table[~where.isin(TEST_CHROMOSOMES | VALIDATION_CHROMOSOMES)],
             "val": table[where.isin(VALIDATION_CHROMOSOMES)],
             "test": table[where.isin(TEST_CHROMOSOMES)]}
    exons = [set(part["exon"]) for part in parts.values()]
    if exons[0] & exons[1] or exons[0] & exons[2] or exons[1] & exons[2]:
        raise ValueError("an exon is in two splits")
    return {name: part.reset_index(drop=True) for name, part in parts.items()}


def build(raw_dir: Path) -> dict[str, pd.DataFrame]:
    return split(variants(Path(raw_dir)))
