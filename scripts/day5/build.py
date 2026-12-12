"""Materialize the two frozen Day 4 runtimes and apply their small Day 5 diffs."""
import argparse
import os
from hashlib import sha256
import json
from pathlib import Path
from shutil import copy2
import subprocess
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FINAL = ROOT / "artifacts/day4/final-cifar"


def build(dest):
    if dest.exists() and any(dest.iterdir()):
        raise ValueError(f"Build directory is not empty: {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    expected = json.loads((FINAL / "reproducibility/protocol.json").read_bytes())["source_sha256"]
    if sha256((FINAL / "reproducibility/source.zip").read_bytes()).hexdigest() != expected:
        raise ValueError("Frozen CIFAR source hash mismatch")
    with ZipFile(FINAL / "reproducibility/source.zip") as z:
        z.extractall(dest / "cifar")
    historical = FINAL / "har-retained/source/day3-hotfix"
    for source in historical.rglob("*.py"):
        target = dest / "har" / source.relative_to(historical)
        target.parent.mkdir(parents=True, exist_ok=True)
        copy2(source, target)
    copy2(FINAL / "har-retained/har_split.json", dest / "har_split.json")
    for name in ("har", "cifar"):
        subprocess.run(["git", "apply", str(HERE / f"{name}.patch")],
                       cwd=dest / name, check=True, env={**os.environ, "GIT_CEILING_DIRECTORIES": str(dest)})
        copy2(HERE / "prefix.py", dest / name / "clusflot/core/prefix.py")
    copy2(HERE / "matrix.py", dest / "matrix.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    build(parser.parse_args().destination.resolve())
