"""Adapter for <model name>.

Everything specific to this model happens here and nowhere else: converting U/T
to the model's alphabet, handling sequences longer than its context window
(truncation or chunking), tokenization, and mapping tokens back to nucleotides.

The adapter runs in this folder's environment. It subclasses BaseAdapter from
adapter_base, which reads the sequences in ADAPTER_INPUT and writes
embeddings.npz to ADAPTER_OUT, as the contract in models/README.md says.
"""
import sys

from adapter_base import BaseAdapter

class <ModelName>(BaseAdapter):
    def __init__(self):
        super().__init__()  # reads the ADAPTER_* settings into self.variant, self.level, self.device, self.layers and self.adapter_batch_size

        # Stop for settings this model doesn't support.
        if self.level not in ["sequence", "nucleotide"]:
            sys.exit(f"Level {self.level} is not supported: Only sequence and nucleotide")

        if self.variant != "default":
            sys.exit(f"Unknown variant {self.variant}: only default")

        # Translate self.layers (e.g. [-1] = the last layer) to this model's layer
        # numbers, and stop for a layer that doesn't exist. The README says what
        # each number means.
        <check and translate self.layers>

    def process_data(self):
        # Convert self.df["sequence"] to the model's alphabet (e.g. uppercase,
        # T -> U) and stop for letters or lengths the model can't take.
        # Delete this method if the sequences need no conversion.
        <convert and check the sequences>

    def embed_data(self):
        # Load the pinned weights, embed self.df["sequence"] in batches of
        # self.adapter_batch_size (or the model's default), and set
        # self.embeddings to one array per sequence, in the order of self.df:
        # shape (dimensions,) at sequence level, (sequence length, dimensions)
        # at nucleotide level. Leave out special tokens and padding.
        <load the model and embed the sequences>


if __name__ == "__main__":
    <ModelName>().run()