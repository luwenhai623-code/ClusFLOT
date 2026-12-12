"""Bundle reproducible Day 5 results, baseline source, raw Full logs and new worker code."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
from shutil import copyfile
from zipfile import ZipFile, ZIP_DEFLATED

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RESULT=ROOT/"artifacts/day5"
FINAL=ROOT/"artifacts/day4/final-cifar"


def package(out):
    audited=json.loads((RESULT/"integrity.json").read_bytes())
    if (audited["new_cells"],audited["full_reused"])!=(21,2):
        raise ValueError("Completed audit required")
    files=[ROOT/"scripts/day4_final_cifar_report.py", ROOT/"requirements-day4-cuda.txt",
           ROOT/"requirements-day1.txt", FINAL/"reproducibility/source.zip",
           FINAL/"reproducibility/protocol.json", FINAL/"har-retained/har_split.json"]
    for folder in [RESULT,HERE,FINAL/"har-retained/source/day3-hotfix",
                   ROOT/"artifacts/day4/har/drift/clusflot/seed-42", FINAL/"feature-drift/clusflot/seed-42"]:
        files.extend(f for f in folder.rglob("*") if f.is_file() and "__pycache__" not in f.parts)
    out.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(out,"w",ZIP_DEFLATED) as z:
        for f in sorted(set(files)):
            z.write(f,f.relative_to(ROOT))
    with ZipFile(out) as z:
        for f in files:
            if sha256(z.read(str(f.relative_to(ROOT).as_posix()))).digest()!=sha256(f.read_bytes()).digest():
                raise ValueError(f"ZIP mismatch for {f.name}")
    assets=[out]
    for figure in sorted((RESULT/"figures").glob("*.pdf")):
        target=out.with_name(figure.name)
        copyfile(figure,target)
        assets.append(target)
    out.with_name("SHA256SUMS").write_text("".join(
        f"{sha256(asset.read_bytes()).hexdigest()}  {asset.name}\n" for asset in assets))
    print(f"{out.name}: {len(files)} verified members, {out.stat().st_size} bytes")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    package(parser.parse_args().output)
