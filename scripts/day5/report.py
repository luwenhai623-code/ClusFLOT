"""Regenerate Day 5 tables from per-client logs and validate the experimental contrasts."""
import csv
from hashlib import sha256
import json
from itertools import permutations
from math import isclose
from pathlib import Path
from statistics import mean, pstdev
import sys

from matrix import cells, VARIANTS

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from day4_final_cifar_report import frozen_mapping, parse_csv_value, finite

OUT = ROOT / "artifacts/day5"
FINAL = ROOT / "artifacts/day4/final-cifar"
FULL = {"cifar": FINAL / "feature-drift/clusflot/seed-42",
        "har": ROOT / "artifacts/day4/har/drift/clusflot/seed-42"}
TAG = "day4-final-seed42"


def read(path):
    return json.loads(path.read_bytes())


def csv_out(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def summarize(path, dataset, method, n, rounds, name, options):
    config, summary = [read(path / f"{f}.json") for f in ("config", "summary")]
    baseline = read(FULL[dataset] / "config.json")
    setting = config["method_settings"]
    frozen = name == "Full"
    variant = options.get("--ablation", "full")
    grouped = setting["clusters"] == 3
    detector = method == "clusflot" and variant != "no-drift"
    shift = rounds // 2
    kappa = float(options.get("--kappa", 2))
    period = int(options.get("--cache-period", 5))
    samples = set(map(str,config["shifted_subjects"]))
    ids = set(config["pruning_rates"])
    scenario = "drift" if dataset == "har" else "feature-drift"
    require((config["seed"], config["method"],config["scenario"],config["rounds"],config["drift_after"]) ==
            (42,method,scenario,rounds,shift), f"{name}: protocol")
    require(len(ids) == n and len(samples) == round(.3*n), "client cohort")
    keys = ["archive_sha256","initial_model_sha256","optimizer","lr","batch_size","local_epochs","device_name","torch","cuda"]
    if n==30:
        keys += ["split_sha256","pruning_rates","initial_label_offsets","post_shift_label_offsets","shifted_subjects"]
    if dataset=="cifar":
        keys += ["architecture","optimizer_options","normalization","client_precision"]
    for key in keys:
        require(config[key]==baseline[key],f"{name}: unmatched {key}")
    if method=="clusflot":
        require((setting["kappa"],setting["cache_period"],setting["clusters"]) ==
                (kappa,period,1 if variant=="no-clustering" else 3), "server configuration")
        require(setting["sar_lambda"]==(0 if variant=="no-sar" else baseline["method_settings"]["sar_lambda"]), "SAR")
    with (path/"rounds.csv").open(newline="") as file:
        rows=[{k:parse_csv_value(v) for k,v in row.items()} for row in csv.DictReader(file)]
    logs=[json.loads(line) for line in (path/"clients.jsonl").read_bytes().splitlines()]
    require(len(rows)==len(logs)==summary["rounds_completed"]==rounds,"incomplete rounds")
    hist={i:[] for i in ids}
    static_fp=eligible=reported_solves=0
    for r,(row,log) in enumerate(zip(rows,logs,strict=True),1):
        finite(log)
        require(row["round"]==log["round"]==r and set(log["clients"])==ids,"round index or client set")
        clients=log["clients"]
        acc={i:p["post"]["correct"]/p["post"]["samples"] for i,p in clients.items()}
        for i,p in clients.items():
            require(p["in_shift_group"]==(i in samples) and p["shifted"]==(r>shift and i in samples),"drift schedule")
            offsets=config["post_shift_label_offsets" if r>shift else "initial_label_offsets"]
            require(offsets[i]==p["label_offset"] and p["rho"]==config["pruning_rates"][i], "domain/rho")
            if method=="clusflot":
                h=hist[i]
                threshold=(mean(h)+kappa*max(pstdev(h),.08*mean(h),1e-6) if detector and len(h)==5 else None)
                require((p["threshold"] is None if threshold is None else isclose(p["threshold"],threshold,abs_tol=1e-10)), "threshold")
                expected=threshold is not None and p["migration_age"]>=3 and p["cost"]>threshold
                require(bool(p["triggered"])==expected,"trigger mismatch")
                hist[i]=[] if expected or p["migrated"] else (h+[p["cost"]])[-5:]
                require(not p["migrated"] or (r>1 and expected and grouped), "unexpected migration")
                if variant=="no-drift" and r>1:
                    require(p["cluster"]==logs[0]["clients"][i]["cluster"],"clustering changed")
                if variant=="no-sar":
                    require(p["training"]["sar_weight"]==0 and p["training"]["sar_loss"]==0,"SAR active")
                if r<=shift:
                    static_fp+=expected
                    eligible+=threshold is not None and p["migration_age"]>=3
        require(isclose(row["macro_accuracy"],mean(acc.values()),abs_tol=1e-12) and
                isclose(row["shift_group_accuracy"],mean(acc[i] for i in samples),abs_tol=1e-12),"accuracy mismatch")
        require(row["download_bytes"]==sum(p["download_bytes"] for p in clients.values()),"downlink")
        require(isclose(row["server_s"],row["receive_s"]+row["dispatch_s"],abs_tol=1e-10),"server time")
        if variant=="prefix":
            require(row["emd_solves"]==0,"prefix ran EMD")
        if method=="subflot":
            require(row["emd_solves"]==8*n,"SubFLOT full OTP + OTA per participant")
        if method=="clusflot" and variant!="prefix":
            depth=2 if dataset=="har" else 4
            refresh=r==1 or (r-1)%period==0
            expected=sum((setting["clusters"] if p["triggered"] else int(refresh))*depth for p in clients.values())
            require(row["emd_solves"]==expected,"OT solve accounting")
        reported_solves+=row["emd_solves"]
    require(reported_solves==summary["total_emd_solves"],"total EMD")
    first_agreement=None
    if grouped and n==30:
        with (FULL[dataset]/"clients.jsonl").open() as original:
            full_r1=json.loads(original.readline())["clients"]
        first_agreement=max(sum(full_r1[i]["cluster"]==perm[logs[0]["clients"][i]["cluster"]]
                                for i in ids) for perm in permutations(range(3)))
    final=rows[-1]
    onset=logs[shift]["clients"]
    needed=reached=ambiguous=evictions=None
    if grouped:
        mapping=frozen_mapping(logs[shift-1]["clients"])
        needed=reached=ambiguous=evictions=0
        for i in samples:
            p=onset[i]
            domain=str(p["label_offset"])
            if mapping["target_ambiguous"][domain]:
                ambiguous+=1
                continue
            target=mapping["rotation_to_target_cluster"][domain]
            if p["source_cluster"]!=target:
                needed+=1
                reached+=int(p["cluster"]==target)
            else:
                evictions+=int(p["cluster"]!=target)
    last=logs[-1]["clients"]
    narrow_ids=[i for i,p in last.items() if p["rho"]==.75]
    # Exclude the R20→21 discontinuity. For scalability the cutoff is R10.
    narrow_step=mean(abs(logs[t]["clients"][i]["post"]["accuracy"]-
                         logs[t-1]["clients"][i]["post"]["accuracy"])
                     for t in range(shift+1,rounds) for i in narrow_ids)
    result=dict(cell=name,dataset=dataset,method=method,N=n,rounds=rounds,drift_round=shift+1,
                origin=("Day 4 "+TAG if frozen else "Day 5"),r1_cluster_agreement_with_full=first_agreement,pre=final["macro_accuracy_pre"],post=final["macro_accuracy"],
                shifted_post=final["shift_group_accuracy"],onset_post=rows[shift]["shift_group_accuracy"],
                detected=sum(onset[i]["triggered"] for i in samples) if detector else None,shifted_N=len(samples),
                target_reached=reached,needs_move=needed,ambiguous_targets=ambiguous,evicted=evictions,
                static_fp=static_fp if detector else None,static_client_rounds=n*shift,
                static_fpr=static_fp/(n*shift) if detector else None,static_eligible=eligible if detector else None,
                mean_server_s=mean(row["server_s"] for row in rows),total_emd=reported_solves,
                down_MB_per_round=mean(row["download_bytes"] for row in rows)/1e6,
                down_MB_per_client_round=mean(row["download_bytes"] for row in rows)/n/1e6,
                rho075_post=mean(last[i]["post"]["accuracy"] for i in narrow_ids),
                rho075_mean_abs_post_change_after_shift=narrow_step)
    return result, {f.name:sha256(f.read_bytes()).hexdigest() for f in sorted(path.iterdir()) if f.is_file()}


def main():
    records={}
    hashes={}
    for dataset,path in FULL.items():
        records[dataset+"-full"],hashes[dataset+"-full"]=summarize(path,dataset,"clusflot",30,40,"Full",{})
    for key,dataset,method,n,rounds,options in cells():
        records[key],hashes[key]=summarize(OUT/"raw"/key,dataset,method,n,rounds,key,dict(zip(options[::2],options[1::2])))
    for n in (20,50,100):
        a,b=[read(OUT/"raw"/f"scale-{n}-{method}"/"config.json") for method in ("clusflot","subflot")]
        for field in ("split_sha256","pruning_rates","initial_model_sha256","initial_label_offsets","shifted_subjects","post_shift_label_offsets"):
            require(a[field]==b[field],f"N={n}: {field} differs")
    ablations=[dict(**records[f"{d}-{v}"],variant=v) for d in ("har","cifar") for v in ("full",*VARIANTS)]
    scales=[records[f"scale-{n}-{m}"] for n in (20,50,100) for m in ("clusflot","subflot")]
    periods=[dict(P=p,**records["har-full" if p==5 else f"har-P{p}"]) for p in (1,3,5,10,20)]
    for row in periods:
        row["pareto_post_emd_time"]=not any(all([x["post"]>=row["post"],x["total_emd"]<=row["total_emd"],x["mean_server_s"]<=row["mean_server_s"]]) and
            (x["post"],x["total_emd"],x["mean_server_s"])!=(row["post"],row["total_emd"],row["mean_server_s"]) for x in periods)
    kappas=[dict(kappa=k,**records["har-full" if k==2 else f"har-k{k:g}"]) for k in (1.5,2.,2.5,3.)]
    for name,rows in [("ablation",ablations),("scalability",scales),("cache_period",periods),("threshold",kappas)]:
        csv_out(name+".csv",rows)
    (OUT/"summary.json").write_text(json.dumps(dict(ablation=ablations,scalability=scales,cache_period=periods,threshold=kappas),indent=2,allow_nan=False)+"\n")
    (OUT/"integrity.json").write_text(json.dumps(dict(new_cells=21,full_reused=2,new_rounds=720,sha256=hashes),indent=2)+"\n")


if __name__=="__main__":
    main()
