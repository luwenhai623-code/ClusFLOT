"""Run one Day 5 GPU cell at a time; keep per-cell stdout and raw outputs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

VARIANTS = ("no-clustering", "no-drift", "no-sar", "prefix")


def cells():
    for dataset in ("har", "cifar"):
        for v in VARIANTS:
            yield f"{dataset}-{v}", dataset, "clusflot", 30, 40, ["--ablation",v]
    for n in (20,50,100):
        for m in ("clusflot","subflot"):
            yield f"scale-{n}-{m}", "cifar", m, n, 20, []
    for p in (1,3,10,20):
        yield f"har-P{p}", "har", "clusflot", 30, 40, ["--cache-period",str(p)]
    for k in (1.5,2.5,3.0):
        yield f"har-k{k:g}", "har", "clusflot", 30, 40, ["--kappa",str(k)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--har", type=Path, required=True)
    parser.add_argument("--cifar", type=Path, required=True)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    raw = root / "results"
    raw.mkdir(exist_ok=True)
    failures = []
    for key, dataset, method, n, rounds, options in cells():
        if args.only and key not in args.only:
            continue
        output = raw / key
        scenario = "drift" if dataset=="har" else "feature-drift"
        destination = output / scenario / method / "seed-42"
        command = [sys.executable, "-u", f"run_{dataset}_bench.py", "--archive", str(getattr(args,dataset).resolve()),
                   "--output", str(output), "--scenario", scenario, "--method", method, "--seed", "42",
                   "--rounds", str(rounds), "--drift-after", str(rounds//2), "--device", "cuda", *options]
        if dataset == "har":
            command += ["--manifest",str(root / "har_split.json")]
        else:
            command += ["--clients",str(n),"--optimizer","sgd","--lr","0.01","--groupnorm","--sar-lambda","0.01"]
            if method=="clusflot":
                command += ["--alpha","0.7","--embedding-c","--active-conv1-direction","--cluster-mean-direction"]
        if not (destination / "summary.json").exists():
            if destination.exists():
                failures.append(key)
                continue
            with (raw / (key+".log")).open("w",encoding="utf-8") as log:
                print(json.dumps([str(v) for v in command[2:]]),file=log,flush=True)
                ret = subprocess.run(command,cwd=root/dataset,stdout=log,stderr=subprocess.STDOUT)
            if ret.returncode:
                failures.append(key)
                continue
        with ZipFile(raw / (key+".zip.tmp"),"w",ZIP_DEFLATED) as z:
            for path in destination.iterdir():
                z.write(path, key+"/"+path.name)
            z.write(raw/(key+".log"),key+"/run.log")
        (raw / (key+".zip.tmp")).replace(raw / (key+".zip"))
    (raw / "completion.json").write_text(json.dumps({"failed":failures,"only":args.only}))
    if failures:
        raise SystemExit(failures)


if __name__=="__main__":
    main()
