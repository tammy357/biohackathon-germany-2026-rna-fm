"""One-command real-PDB native dataset -> adapter -> cache -> nucleotide probe."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from diagnostics.prepare_native_structure import COLLECTION, DATASET, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.demo_root, args.data_root)
    env = {**os.environ, "HACKATHON_DATA": str(args.data_root.resolve())}
    subprocess.run([sys.executable, "-m", "shared.embed", "local_window", COLLECTION, DATASET,
                    "--level", "nucleotide"], env=env, check=True)
    subprocess.run([sys.executable, "-m", "diagnostics.nucleotide", "local_window", COLLECTION, DATASET,
                    "--out", str(args.out.resolve())], env=env, check=True)


if __name__ == "__main__":
    main()
