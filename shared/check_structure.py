"""Check that every dataset recipe and model adapter has what it needs.

CI runs this on every pull request. It can't build a dataset or run a model, so
it checks what it can without them:

- Each folder in datasets/ and models/ has the files of its _template/, and its
  README fills in every section of the template's README.
- No template placeholder (<...>) is left.
- dataset.json passes the schema, apart from split_metadata, which the build
  step computes. It records a licence, and dataset_name is the folder name.
  The README's License section states the dataset's own license.
- split_hashes.json gives a split_hash for each split in dataset.json.
- source.json passes schemas/source.schema.json.
- model.yaml passes schemas/model.schema.json, and the README's Embeddings
  section describes each of its variants.
- recipe.py and adapter.py are valid Python. recipe.py defines build(raw_dir),
  and adapter.py holds more than a docstring.
- adapter.py imports nothing from this repository and reads ADAPTER_INPUT and
  ADAPTER_OUT, or subclasses BaseAdapter from adapter_base, which reads them,
  as the contract in models/README.md says.
- No data files, weights or large files are committed, and there is no
  __init__.py in datasets/.

Run it from the repository root:

    uv run python -m shared.check_structure
"""

import ast
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]

MAX_FILE_SIZE = 1_000_000  # bytes
# Built datasets, upstream downloads and model weights are never committed.
DATA_SUFFIXES = {
    ".csv", ".tsv", ".parquet", ".fa", ".fasta", ".fna", ".fastq", ".bed",
    ".gz", ".zip", ".tar", ".npy", ".npz", ".h5", ".hdf5", ".pkl",
    ".pt", ".pth", ".ckpt", ".safetensors", ".bin", ".onnx",
}
# A template placeholder such as <DOI>, but not a Markdown link <https://...>.
PLACEHOLDER = re.compile(r"<(?!https?://\S+>)[A-Za-z][^<>]*>")
# The repository's own top-level folders, which an adapter must not import.
REPO_PACKAGES = {"shared", "diagnostics", "models", "explorations"}
MODEL_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
SPLIT_HASH = re.compile(r"^[a-fA-F0-9]{64}$")  # a SHA-256 hex digest


def repo_files():
    """The files git tracks or would track, relative to the repository root."""
    listing = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout
    return [Path(p) for p in listing.split("\0") if p and (ROOT / p).is_file()]


def contributions(top, files):
    """The folders in top (datasets or models) that hold a contribution."""
    names = {f.parts[1] for f in files if len(f.parts) > 2 and f.parts[0] == top}
    return sorted(n for n in names if not n.startswith("_"))


def sections(markdown):
    """The text under each '## ' heading."""
    found, current = {}, None
    for line in markdown.splitlines():
        if line.startswith("## "):
            current = line[3:].strip()
            found[current] = ""
        elif line.startswith("# "):
            current = None
        elif current is not None:
            found[current] += line + "\n"
    return found


def check_placeholders(path, errors):
    text = (ROOT / path).read_text()
    for match in PLACEHOLDER.finditer(text):
        number = text.count("\n", 0, match.start()) + 1
        placeholder = " ".join(match.group().split())
        errors.append((path, number, f"template placeholder left: {placeholder}"))


def parse_python(path, errors):
    """The module's syntax tree, or None if it doesn't parse."""
    try:
        return ast.parse((ROOT / path).read_text(), filename=str(path))
    except SyntaxError as error:
        errors.append((path, error.lineno, f"not valid Python: {error.msg}"))
        return None


def has_code(tree):
    body = tree.body[1:] if ast.get_docstring(tree) is not None else tree.body
    return bool(body)


def check_folder(folder, files, errors):
    """The checks dataset and model folders share. Returns the README's sections."""
    template = folder.parent / "_template"
    present = {f.name for f in files if f.parent == folder}
    for name in sorted({f.name for f in files if f.parent == template} - present):
        errors.append((folder, None, f"missing {name} (copy it from {template}/)"))
    if "README.md" not in present:
        return {}

    readme = folder / "README.md"
    have = sections((ROOT / readme).read_text())
    for heading in sections((ROOT / template / "README.md").read_text()):
        if heading not in have:
            errors.append((readme, None, f'missing section "## {heading}"'))
        elif not have[heading].strip():
            errors.append((readme, None, f'section "## {heading}" is empty'))
    for name in sorted(present & {"README.md", "dataset.json", "source.json", "model.yaml"}):
        check_placeholders(folder / name, errors)
    return have


def check_schema(path, document, schema_name, errors):
    """Reports where a document doesn't match schemas/<schema_name>."""
    schema = json.loads((ROOT / "schemas" / schema_name).read_text())
    for error in Draft202012Validator(schema).iter_errors(document):
        field = ".".join(str(part) for part in error.absolute_path) or "top level"
        errors.append((path, None, f"{field}: {error.message}"))


def check_files(files, errors):
    for path in files:
        if path.parts[0] == "datasets" and path.name == "__init__.py":
            errors.append((path, None, "no __init__.py in datasets/: it would shadow "
                           "the Hugging Face datasets library"))
        if path.parts[0] in ("datasets", "models") and path.suffix in DATA_SUFFIXES:
            errors.append((path, None, "data files and weights are not committed: "
                           "the recipe or the README says where to get them"))
        elif (ROOT / path).stat().st_size > MAX_FILE_SIZE:
            errors.append((path, None, f"larger than {MAX_FILE_SIZE:,} bytes"))


def check_dataset(name, files, errors):
    """Checks one dataset folder. Returns its dataset.json, or None."""
    folder = Path("datasets") / name
    readme = check_folder(folder, files, errors)
    if readme.get("License") and "This dataset:" not in readme["License"]:
        errors.append((folder / "README.md", None,
                       'section "## License" must state "This dataset:" and its license'))

    recipe = folder / "recipe.py"
    if (ROOT / recipe).is_file():
        tree = parse_python(recipe, errors)
        if tree is not None and not any(isinstance(node, ast.FunctionDef)
                                        and node.name == "build" for node in tree.body):
            errors.append((recipe, None, "must define build(raw_dir) (see "
                           "datasets/README.md)"))
    check_sources(folder, errors)

    path = folder / "dataset.json"
    if not (ROOT / path).is_file():
        return None
    try:
        entry = json.loads((ROOT / path).read_text())
    except json.JSONDecodeError as error:
        errors.append((path, error.lineno, f"not valid JSON: {error.msg}"))
        return None
    if not isinstance(entry, dict):
        errors.append((path, None, "must hold one JSON object"))
        return None
    if entry.get("dataset_name") != name:
        errors.append((path, None, f'dataset_name must be the folder name, "{name}"'))
    if "licence" not in entry:
        errors.append((path, None, "missing licence: record the upstream licence"))
    if "split_metadata" in entry:
        errors.append((path, None, "remove split_metadata: the build step computes it"))
    check_split_hashes(folder, entry.get("splits"), errors)
    return entry


def check_sources(folder, errors):
    """source.json lists the upstream files that the recipe reads."""
    path = folder / "source.json"
    if not (ROOT / path).is_file():
        return
    try:
        sources = json.loads((ROOT / path).read_text())
    except json.JSONDecodeError as error:
        errors.append((path, error.lineno, f"not valid JSON: {error.msg}"))
        return
    check_schema(path, sources, "source.schema.json", errors)


def check_split_hashes(folder, splits, errors):
    """split_hashes.json pins the split_hash of each split from the reviewed build."""
    path = folder / "split_hashes.json"
    if not (ROOT / path).is_file():
        errors.append((folder, None, "missing split_hashes.json: build the dataset, "
                       "and commit the file the build step writes"))
        return
    try:
        hashes = json.loads((ROOT / path).read_text())
    except json.JSONDecodeError as error:
        errors.append((path, error.lineno, f"not valid JSON: {error.msg}"))
        return
    if not isinstance(hashes, dict) or not all(
            isinstance(value, str) and SPLIT_HASH.match(value) for value in hashes.values()):
        errors.append((path, None, "must map each split to its split_hash"))
    elif isinstance(splits, list) and sorted(hashes) != sorted(splits):
        errors.append((path, None, "must have one split_hash per split in "
                       f"dataset.json: {', '.join(map(str, splits))}"))


def check_metadata(entries, errors):
    """Validates collection.json with the dataset.json files, as the build step
    will combine them, but without the split_metadata it computes."""
    schema_path = ROOT / "schemas" / "metadata.schema.json"
    collection_path = Path("datasets") / "collection.json"
    schema = json.loads(schema_path.read_text())
    collection = json.loads((ROOT / collection_path).read_text())
    paths = list(entries)
    document = {**collection, "datasets": [entries[p] for p in paths]}

    for error in Draft202012Validator(schema).iter_errors(document):
        where = list(error.absolute_path)
        if where[:1] == ["datasets"] and len(where) > 1:
            path, where = paths[where[1]], where[2:]
            if (not where and error.validator == "required"
                    and "'split_metadata'" in error.message):
                continue
        else:
            path = collection_path
        field = ".".join(str(part) for part in where) or "top level"
        errors.append((path, None, f"{field}: {error.message}"))


def check_model_card(folder, errors):
    """Checks model.yaml against its schema. Returns the names of its variants."""
    path = folder / "model.yaml"
    if not (ROOT / path).is_file():
        return set()
    try:
        card = yaml.safe_load((ROOT / path).read_text())
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        reason = getattr(error, "problem", None) or error
        errors.append((path, mark.line + 1 if mark else None, f"not valid YAML: {reason}"))
        return set()
    check_schema(path, card, "model.schema.json", errors)
    variants = card.get("variants") if isinstance(card, dict) else None
    return set(variants) if isinstance(variants, dict) else set()


def check_model(name, files, errors):
    folder = Path("models") / name
    if not MODEL_NAME.match(name):
        errors.append((folder, None, "the folder name must be lowercase, with underscores"))
    readme = check_folder(folder, files, errors)
    for variant in sorted({"default"} | check_model_card(folder, errors)):
        if readme.get("Embeddings") and variant not in readme["Embeddings"]:
            errors.append((folder / "README.md", None,
                           f'section "## Embeddings" must describe the `{variant}` variant'))

    pyproject = folder / "pyproject.toml"
    if (ROOT / pyproject).is_file():
        try:
            project = tomllib.loads((ROOT / pyproject).read_text()).get("project")
        except tomllib.TOMLDecodeError as error:
            errors.append((pyproject, None, f"not valid TOML: {error}"))
        else:
            if not isinstance(project, dict):
                errors.append((pyproject, None, "missing the [project] table"))
            elif project.get("name") == "adapter-template":
                errors.append((pyproject, None, "set project.name to the model's name"))

    adapter = folder / "adapter.py"
    if not (ROOT / adapter).is_file():
        return
    tree = parse_python(adapter, errors)
    if tree is None:
        return
    if not has_code(tree):
        errors.append((adapter, None, "holds only a docstring"))
        return
    imported = set() # NEW: BaseAdapter
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            modules = [node.module]
        else:
            continue
        for module in modules:
            imported.add(module.split(".")[0])   # NEW: BaseAdapter
            if module.split(".")[0] in REPO_PACKAGES:
                errors.append((adapter, node.lineno, f"imports {module}: an adapter "
                               "imports nothing from this repository"))
    strings = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)}
    # BaseAdapter (adapter_base) reads ADAPTER_INPUT and ADAPTER_OUT for its subclasses
    if "adapter_base" not in imported:                            
        for variable in ("ADAPTER_INPUT", "ADAPTER_OUT"):     
            if variable not in strings:
                errors.append((adapter, None, f"never reads {variable} (see the contract "
                               "in models/README.md)"))


def main():
    files = repo_files()
    errors = []
    check_files(files, errors)

    datasets = contributions("datasets", files)
    entries = {}
    for name in datasets:
        entry = check_dataset(name, files, errors)
        if entry is not None:
            entries[Path("datasets") / name / "dataset.json"] = entry
    check_metadata(entries, errors)

    models = contributions("models", files)
    for name in models:
        check_model(name, files, errors)

    # Sorted by file, and once each: one schema error can come from two rules.
    errors = sorted(set(errors), key=lambda e: (str(e[0]), e[1] or 0, e[2]))
    for path, line, message in errors:
        print(f"{path}{f':{line}' if line else ''}: {message}")
        if os.environ.get("GITHUB_ACTIONS") == "true":
            print(f"::error file={path}{f',line={line}' if line else ''}::{message}")
    if errors:
        sys.exit(f"{len(errors)} problem(s) found")
    print(f"Checked {len(datasets)} dataset(s) and {len(models)} model(s): no problems")


if __name__ == "__main__":
    main()
