"""The QC-feature baseline of diagnostics/README.md: the per-sequence features
that gb-qc compares between classes, as features for a probe, one row per row
of a split.

For a sequence column the features are, in this order: the length, as log10
of the length in nucleotides; the frequency of each base, as a fraction of the
length; and the frequency of each dinucleotide, as a fraction of the
sequence's overlapping pairs. GC content is the sum of two base frequencies,
so a linear probe has it. Sequences are read in upper case, as gb-qc reads
them. The bases are those of the train split, in code-point order, so every
split gets the same columns: a character that train lacks counts towards the
length, and towards no base or pair. Several sequence columns give their
features side by side, in seq_col order.

Not yet: MFE, which joins the features once gb-qc computes it.
"""

import numpy as np

# One vectorised pass reads a block of sequences rather than all of them, as
# gb-qc does: at most this many characters, and at most this many pair counts.
BLOCK_CHARACTERS = 4_000_000
BLOCK_CELLS = 4_000_000


def qc_features(tables, seq_cols):
    """The QC features of each split: {split: array}, one row per row of the
    split's table. tables is {split: DataFrame}, and must hold train. seq_cols
    is a list of columns, or one column name."""
    seq_cols = [seq_cols] if isinstance(seq_cols, str) else list(seq_cols)
    bases = {seq_col: alphabet(tables["train"][seq_col]) for seq_col in seq_cols}
    return {split: np.hstack([composition(rows[seq_col].tolist(), bases[seq_col])
                              for seq_col in seq_cols])
            for split, rows in tables.items()}


def feature_names(tables, seq_cols):
    """The names of the columns that qc_features gives, in its order, as
    <seq_col>:log10_length, <seq_col>:freq_<base> and <seq_col>:freq_<pair>."""
    seq_cols = [seq_cols] if isinstance(seq_cols, str) else list(seq_cols)
    names = []
    for seq_col in seq_cols:
        bases = alphabet(tables["train"][seq_col])
        names += ([f"{seq_col}:log10_length"] + [f"{seq_col}:freq_{b}" for b in bases]
                  + [f"{seq_col}:freq_{a}{b}" for a in bases for b in bases])
    return names


def alphabet(sequences):
    """The characters of the sequences, in upper case and code-point order."""
    found = set()
    for sequence in sequences:
        found.update(sequence.upper())
    return sorted(found)


def composition(sequences, bases):
    """The length, base and dinucleotide features of each sequence, with bases
    as the alphabet: an array of 1 + len(bases) + len(bases)² columns."""
    sequences = [sequence.upper() for sequence in sequences]
    count, k = len(sequences), len(bases)
    lengths = np.fromiter(map(len, sequences), dtype=np.int64, count=count)
    codes = np.array([ord(base) for base in bases], dtype=np.uint32)
    singles = np.zeros((count, k), dtype=np.int64)
    pairs = np.zeros((count, k * k), dtype=np.int64)
    for start, stop in blocks(lengths, k * k):
        n, block = stop - start, lengths[start:stop]
        text = "".join(sequences[start:stop])
        if not text or not k:
            continue
        # UTF-32 gives every character four bytes, so the array lines up with
        # the string, and searchsorted turns a character into its column.
        characters = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)
        column = np.minimum(np.searchsorted(codes, characters), k - 1)
        known = codes[column] == characters
        row = np.repeat(np.arange(n), block)
        position = np.arange(len(characters)) - np.repeat(np.cumsum(block) - block, block)
        singles[start:stop] = np.bincount(
            row[known] * k + column[known], minlength=n * k).reshape(n, k)
        # Overlapping pairs within a sequence: a pair whose second character
        # starts the next sequence is not one.
        pair = (position[1:] > 0) & known[:-1] & known[1:]
        pairs[start:stop] = np.bincount(
            row[1:][pair] * k * k + column[:-1][pair] * k + column[1:][pair],
            minlength=n * k * k).reshape(n, k * k)
    return np.hstack([np.log10(np.maximum(lengths, 1))[:, None],
                      fraction(singles, lengths), fraction(pairs, pairs.sum(axis=1))])


def blocks(lengths, cells_per_sequence):
    """(start, stop) ranges of the sequences, each small enough for one pass:
    at most BLOCK_CHARACTERS characters and BLOCK_CELLS pair counts, but never
    less than one sequence."""
    ends = np.cumsum(lengths)
    cap = max(1, BLOCK_CELLS // max(1, cells_per_sequence))
    start = 0
    while start < len(lengths):
        before = ends[start - 1] if start else 0
        stop = int(np.searchsorted(ends, before + BLOCK_CHARACTERS, side="right"))
        stop = min(max(stop, start + 1), start + cap, len(lengths))
        yield start, stop
        start = stop


def fraction(counts, totals):
    """Each row of counts divided by its total; a zero total gives zeros."""
    totals = np.asarray(totals, dtype=float)[:, None]
    return np.divide(counts, totals, out=np.zeros(counts.shape), where=totals > 0)
