# RNA-FM

## Source

- Paper: https://doi.org/10.1101/2022.08.06.503062
- Code: https://github.com/ml4bio/RNA-FM
- Weights: https://huggingface.co/cuhkaih/rnafm/tree/main (commit hash: 91d4a46d28d8054a7b429955e8fc0c253ba0afd6)

## Weight license

[Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0), as declared by the
Hugging Face weights repository [cuhkaih/rnafm](https://huggingface.co/cuhkaih/rnafm). It allows commercial use.

The upstream [GitHub README](https://github.com/ml4bio/RNA-FM) lists MIT for the
weights instead. This conflict is not resolved; both licenses allow commercial use.
The code (`rna-fm`, https://github.com/ml4bio/RNA-FM) is
[MIT](https://github.com/ml4bio/RNA-FM/blob/main/LICENSE).

## Input requirements

- Alphabet: A, C, G, U, the IUPAC ambiguity codes (R, Y, K, M, S, W, B, D, H, V, N) and `-`. The adapter uppercases sequences and converts T to U.
- Maximum length: 1022 nt (1024 positions, including `[CLS]` and `[EOS]`). The adapter stops with an error for longer sequences.
- Tokenization: single nucleotides. The authors' batch converter adds `[CLS]` at the start and `[EOS]` at the end; the adapter drops both from the output.
- Per-nucleotide output: yes. One token per nucleotide, so after dropping `[CLS]` (first token), `[EOS]` and padding, row i of the output is nucleotide i.

## Environment

Create the environment with `uv run --project models/rna_fm`.

Embedding 8 sequences of 1022 nt (the longest possible, at the default batch
size), including loading the model:

- On CPU: about 10 s and a peak of about 2.2 GB of RAM (measured with `/usr/bin/time -v` on a 28-core VM).
- On a T4 GPU (Colab): about 7 s and a peak of about 2.6 GB of GPU memory (measured with `nvidia-smi`, so it includes CUDA's own overhead).

`ADAPTER_BATCH_SIZE` (default 8 for RNA-FM) sets how many sequences run at once. On the T4, embedding 256 sequences of 1022 nt took about 28 s at batch size 8 (peak 2.6 GB) and 31 s at batch size 32 (peak 8.7 GB), so a larger batch does not speed up long sequences.


## Embeddings

- **default**: available at `sequence` and `nucleotide` level.
  - Layer: the last transformer layer (12 of 12), 640 dimensions, unless
    `ADAPTER_LAYERS` picks another. Layer 0 is the input embeddings (before any
    transformer block), layers 1 to 12 are the outputs of transformer blocks 1
    to 12, and negative numbers count from the end (-1 = 12, the default). The
    adapter takes one layer at a time and stops for a layer outside 0 to 12.
  - Special tokens: the authors' batch converter adds `[CLS]` at the start and
    `[EOS]` at the end, and pads shorter sequences in a batch. The adapter
    drops all three, keeping only the nucleotide positions.
  - Sequence level: the mean of the nucleotide vectors (float32). The authors
    also average RNA-FM embeddings over the sequence in the paper (RNA Atlas)
    and in their tutorials; unlike the tutorials, the mean here leaves out
    `[CLS]`, `[EOS]` and padding.
  - Nucleotide level: one vector per nucleotide (float16). Each nucleotide is
    one token, so row *i* is nucleotide *i*.
  - Long sequences: up to 1022 nt (1024 positions including `[CLS]` and `[EOS]`;
    checked: 1022 nt runs, 1023 nt fails). The adapter stops with an error for
    longer sequences; it neither truncates nor chunks.
- **Random-weight control** (`--random-seed N`, cached as `default@randomN`):
  the same class and arguments as the trained model, built by the authors'
  code without the checkpoint's weights and seeded with `N`. The checkpoint is
  read only for its arguments. Everything above is unchanged.
