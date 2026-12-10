"""Sequential PDB nucleotide/map examples for trained and control checkpoints."""

from pathlib import Path
import subprocess
import sys
import time
import tomllib

from diagnostics.common import arguments


def run_stage(command, description):
    started = time.perf_counter()
    print(f"Starting {description}", flush=True)
    subprocess.run(command, check=True)
    print(f"Finished {description} in {time.perf_counter()-started:.1f} seconds", flush=True)


def main():
    parser = arguments(__doc__)
    parser.add_argument("--with-untrained", action="store_true")
    parser.add_argument("--control", nargs=3, action="append", default=[],
                        metavar=("MODEL", "CHECKPOINT", "LAYER"))
    parser.add_argument("--skip-maps", action="store_true")
    args = parser.parse_args()
    if not args.demo_root or not args.checkpoint or not args.layer or not args.out:
        parser.error("requires teaching root, checkpoint, layer and output")
    if (args.collection, args.dataset) != ("wang2026", "pdb_ss") or args.max_rows:
        parser.error("supports full PDB structural inputs")
    choices = [(args.model, args.checkpoint, args.layer)]+[tuple(x) for x in args.control]
    if args.with_untrained:
        choices.append((args.model, "random-seed0", args.layer))
    choices = list(dict.fromkeys(choices))
    root = args.demo_root.resolve()
    with (root/"config.toml").open("rb") as f:
        config = tomllib.load(f)
    # Fail before any fitting when a requested control's actual files are absent.
    missing = []
    for model, checkpoint, _ in choices:
        for key in ["precomputed_nucleotide"]+([] if args.skip_maps else ["precomputed_maps"]):
            directory = Path(config["precomputed_results"][key])
            directory = directory if directory.is_absolute() else root/directory
            names = ["embeddings.npz", "run.json"] if key == "precomputed_nucleotide" else ["index.npz", "attention.npy", "run.json"]
            for split in ("vl1", "ts"):
                for name in names:
                    path = directory/model/checkpoint/"wang2026/pdb_ss/v1"/split/"sequence"/name
                    if not path.is_file():
                        missing.append(str(path))
    if missing:
        raise FileNotFoundError("missing requested structural inputs:\n"+"\n".join(missing))
    folders = []
    for index, (model, checkpoint, layer) in enumerate(choices):
        parent = args.out.resolve()/f"representation-{index:02d}"
        common = [model, args.collection, args.dataset, "--demo-root", str(root), "--checkpoint", checkpoint]
        out = parent/"nucleotide"
        run_stage([sys.executable, "-m", "diagnostics.structure", *common, "--layer", layer,
                   "--max-iter", str(args.max_iter), "--out", str(out)],
                  f"{model} / {checkpoint}: nucleotide probe ({layer})")
        folders.append(out)
        if not args.skip_maps:
            out = parent/"maps"
            run_stage([sys.executable, "-m", "diagnostics.maps", *common, "--select-head",
                       "--out", str(out)], f"{model} / {checkpoint}: validation-selected maps")
            folders.append(out)
    run_stage([sys.executable, "-m", "diagnostics.structure_compare", *map(str, folders),
               "--out", str(args.out.resolve()/"summary")], "paired structural summary")


if __name__ == "__main__":
    main()
