"""Audit the active-coordinate conv1 direction experiment against Step13."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy
import shutil
from statistics import mean
from zipfile import ZipFile

OLD = runpy.run_path(str(Path(__file__).with_name("clusflot_groupnorm_drift_head_audit.py")))
BASE = OLD["BASE"]
PREVIOUS = OLD["PREVIOUS"]
ROOT = Path("artifacts/day4/hotfix/step14/active-direction")
REFERENCE = Path("artifacts/day4/hotfix/step13/groupnorm-drift-head")
CHANGES = dict(active_conv1_direction=True, anchor_projection_layers=3,
    direction_layers=["features.0", "features.9", "classifier"],
    direction_layer_weighting="equal_mean_cosine",
    direction_coordinates="candidate_cache_selected_output_input_kernel_and_bias",
    direction_unobserved_coordinates="excluded_from_update_and_reference_norms",
    direction_update="same_cache_sparse_upload_minus_dispatch",
    direction_reference="candidate_cluster_minus_initial_model_on_same_selected_coordinates",
    direction_zero_vector_cosine=0.0)
DIAGNOSTICS = {"direction_diagnostic", "candidate_direction_diagnostics"}


def check_diagnostics(run):
    n_source = n_candidate = 0
    by_round = []
    for record in run[2]:
        grouped = {"drift": [], "control": []}
        for client_id, p in record["clients"].items():
            width = [int(n * (1-p["rho"])) for n in (32,64,128,256)]
            expected_dims = [width[0]*28, width[3]*(width[2]*9+1), 10*(width[3]+1)]
            stats = [(p["direction_diagnostic"], p["direction_cosine"], True)]
            candidates = p["candidate_direction_diagnostics"]
            assert set(candidates) == set(p["candidate_similarities"])
            stats += [(d, p["candidate_similarities"][key], False) for key,d in candidates.items()]
            for d, expected_cosine, source in stats:
                assert d["layers"] == CHANGES["direction_layers"]
                assert d["active_dimensions"] == expected_dims
                assert d["full_dimensions"] == [896,295168,2570]
                assert d["coordinate_rule"] == "cache_selected_output_input_kernel_and_bias"
                selections = d["selected_channels"]
                assert len(selections) == 4
                for selected, length, full in zip(selections, width, (32,64,128,256), strict=True):
                    assert len(selected) == len(set(selected)) == length
                    assert all(isinstance(i, int) and 0 <= i < full for i in selected)
                assert len(d["layer_cosines"]) == len(d["update_norms"]) == len(d["direction_norms"]) == 3
                assert all(math.isfinite(v) and -1.000001 <= v <= 1.000001 for v in d["layer_cosines"])
                assert all(math.isfinite(v) and v >= 0 for key in ("update_norms", "direction_norms") for v in d[key])
                assert math.isclose(expected_cosine, mean(d["layer_cosines"]), rel_tol=2e-6, abs_tol=1e-7)
                for c,a,b in zip(d["layer_cosines"],d["update_norms"],d["direction_norms"],strict=True):
                    if a == 0 or b == 0:
                        assert c == 0
                if record["round"] == 1:
                    assert d["direction_norms"] == d["layer_cosines"] == [0.0,0.0,0.0]
                n_source += source
                n_candidate += not source
            grouped["drift" if p["in_shift_group"] else "control"].append(p)
        for group, people in grouped.items():
            d = {"round": record["round"], "cohort": group, "clients": len(people)}
            for j, layer in enumerate(("conv1","conv4","classifier")):
                d[layer+"_mean_cosine"] = mean(p["direction_diagnostic"]["layer_cosines"][j] for p in people)
            d["mean_score"] = mean(p["cost"] for p in people)
            by_round.append(d)
    assert n_source == 1200
    return {"source_diagnostics_checked": n_source, "candidate_diagnostics_checked": n_candidate,
            "all_selected_channel_sets_injective_and_correct_width": True,
            "all_compact_dimensions_match_actual_client_parameters": True,
            "all_direction_cosines_equal_three_layer_mean": True}, by_round


def check_new_config(config, reference):
    expected = dict(reference, method_settings=dict(reference["method_settings"], **CHANGES))
    BASE["parity"](config, expected, config.keys() | expected.keys(), "Step14 only declared direction change")


def check_new(run, reference):
    check_new_config(run[0], reference[0])
    fn = OLD["check_cell"]
    original = fn.__globals__["check_config"]
    def config_validator(config, scenario, method):
        assert scenario == "feature-drift" and method == "clusflot"
        check_new_config(config, reference[0])
        original(reference[0], scenario, method)
    fn.__globals__["check_config"] = config_validator
    try:
        checked = fn(run, "feature-drift", "clusflot")
    finally:
        fn.__globals__["check_config"] = original
    checked["summary_last_round"] = OLD["verify_summary_last_round"](run)
    checked["budget_parity"] = OLD["exact_budget"](run, reference)
    a,b = run[2][0]["clients"],reference[2][0]["clients"]
    for i,p in a.items():
        assert {k:v for k,v in p.items() if k not in DIAGNOSTICS} == b[i], ("R1 changed", i)
    for key in set(run[1][0]) | set(reference[1][0]):
        if key not in BASE["TIMING"]:
            assert run[1][0][key] == reference[1][0][key], key
    checked["r1_matches_step13_except_new_diagnostics_and_timing"] = True
    checked["first20_exact_replay_required"] = False
    checked["first20_caveat"] = "New scores affect monitoring from R2; static pre-drift trajectories may differ."
    checked["direction_diagnostics"], by_round = check_diagnostics(run)
    return checked, by_round


def cohort_metrics(run):
    cfg=run[0]
    shifted=set(map(str,cfg["shifted_subjects"]))
    cohorts={"all":set(cfg["pruning_rates"]),"drift":shifted,"control":set(cfg["pruning_rates"])-shifted}
    result={}
    for name,ids in cohorts.items():
        checkpoints={str(r):OLD["group_at"](run,r,ids) for r in (20,21,22,25,40)}
        r20,r21,r40=(checkpoints[str(r)] for r in (20,21,40))
        series=[OLD["group_at"](run,r,ids) for r in range(21,41)]
        reached=[d["round"] for d in series if d["macro_post"]>=r20["macro_post"]]
        result[name]={"clients":sorted(ids,key=int),"checkpoints":checkpoints,
            "r20post_to_r21pre_drop_pp":100*(r20["macro_post"]-r21["macro_pre"]),
            "r40post_minus_r20post_pp":100*(r40["macro_post"]-r20["macro_post"]),
            "r21_local_gain_pp":100*(r21["macro_post"]-r21["macro_pre"]),
            "first_single_post_round_at_or_above_own_r20post":reached[0] if reached else None,
            "post_switch_mean_post":mean(d["macro_post"] for d in series),
            "series":series}
    return result


def source_integrity(root):
    p=root/"reproducibility"
    archive=p/"source.zip"
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    manifest=json.loads((p/"source-manifest.json").read_text())
    with ZipFile(archive) as z:
        assert len(z.namelist())==len(set(z.namelist()))==17
        assert {n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}==manifest
    assert (p/"source.sha256").read_text().split()[0]==digest
    provenance=json.loads((p/"source-provenance.json").read_text())
    assert provenance["runtime_archive_sha256"]==digest
    lines=(p/"run.log").read_text(errors="replace").splitlines()
    assert hashlib.sha256((p/"run.log").read_bytes()).hexdigest()==provenance["run_log_sha256"]
    observed={}
    for action,key in (("START","observed_start_source_sha256"),("DONE","observed_done_archive_sha256")):
        rows=[line.split() for line in lines if line.startswith(action+" active-direction ")]
        assert all(len(row)==4 for row in rows)
        assert len(rows)==len({row[2] for row in rows})==3
        observed[key]={row[2]:row[3] for row in rows}
        assert observed[key]==provenance[key]
        assert set(observed[key])=={"feature-r1","label-r1","drift-clusflot"}
    assert all(v==digest for v in observed["observed_start_source_sha256"].values())
    assert provenance["run_complete"]
    assert "Verified baseline and patched runtime source" in lines
    auxiliary=provenance["auxiliary_files_sha256"]
    for name,value in auxiliary.items():
        assert hashlib.sha256((p/name).read_bytes()).hexdigest()==value
        assert "VERIFIED capture "+value in lines
    return {"archive_sha256":digest,"all_17_runtime_files_match_manifest":True,
            "run_complete":True,"all_three_start_and_done_records_verified":True,
            "verified_auxiliary_files_sha256":auxiliary,**observed}


def archive_dependencies(root):
    dest=root/"reproducibility"
    dest.mkdir(parents=True,exist_ok=True)
    names=(Path(__file__).name,"clusflot_groupnorm_drift_head_audit.py",*OLD["DEPENDENCIES"])
    hashes={}
    for name in names:
        source=Path(__file__).with_name(name);target=dest/name
        if source.resolve()!=target.resolve():shutil.copyfile(source,target)
        hashes[name]=hashlib.sha256(target.read_bytes()).hexdigest()
    (dest/"audit-dependencies.sha256.json").write_text(OLD["json_text"](hashes))
    return hashes


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT)
    parser.add_argument("--reference",type=Path,default=REFERENCE)
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    runs={"active_conv1":BASE["read"](args.results,"feature-drift","clusflot"),
          "step13_clusflot":BASE["read"](args.reference,"feature-drift","clusflot"),
          "step13_heterofl":BASE["read"](args.reference,"feature-drift","heterofl")}
    checks={}
    for name,method in (("step13_clusflot","clusflot"),("step13_heterofl","heterofl")):
        checks[name]=OLD["check_cell"](runs[name],"feature-drift",method)
        checks[name]["summary_last_round"]=OLD["verify_summary_last_round"](runs[name])
    checks["active_conv1"],directions=check_new(runs["active_conv1"],runs["step13_clusflot"])
    metrics={name:PREVIOUS["final_metrics"](r,checks[name]) for name,r in runs.items()}
    cohorts={name:cohort_metrics(r) for name,r in runs.items()}
    migration={name:OLD["drift_detection_migration"](runs[name]) for name in ("active_conv1","step13_clusflot")}
    margins={}
    for reference in ("step13_clusflot","step13_heterofl"):
        margins[reference]={group:{str(r):{phase+"_pp":100*(cohorts["active_conv1"][group]["checkpoints"][str(r)]["macro_"+phase]-cohorts[reference][group]["checkpoints"][str(r)]["macro_"+phase]) for phase in ("pre","post")} for r in (20,21,22,25,40)} for group in ("all","drift","control")}
    comparison={"seed":42,"rounds":40,"methods":metrics,"fixed_cohorts":cohorts,
        "detection_and_migration":migration,"active_minus_reference":margins,
        "limits":["One new long run; a combined three-layer and active-coordinate direction ablation.",
                  "R1 embeddings unchanged; no claim that R1-R20 trajectories remain identical.",
                  "No matched same-weight static R21 counterfactual for the new run; cross-round drop includes dispatch changes.",
                  "Targets are independently frozen at each run's R20; denominators and ambiguities are reported.",
                  "R21 post precedes server migration; first influenced download is R22."]}
    raw={}
    for name in ("config.json","clients.jsonl","rounds.csv","summary.json"):
        file=args.results/"feature-drift/clusflot/seed-42"/name
        raw[str(file.relative_to(args.results))]=hashlib.sha256(file.read_bytes()).hexdigest()
    embedding=json.loads((args.results/"embedding/comparison.json").read_text())
    embedding_files={}
    for scenario,item in embedding["scenarios"].items():
        assert item["same_raw_input_hashes_vs_step12"]==item["same_all_client_json_fields_vs_step12"]==item["same_baseline_C_cluster_assignments"]==30
        assert item["same_all_non_timing_round_fields_vs_step12"]
        for name,digest in item["input_manifest_sha256"].items():
            p=args.results/"embedding"/scenario/"clusflot/seed-42"/name
            assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
            embedding_files[str(p.relative_to(args.results))]=digest
    assert set(embedding["scenarios"])=={"feature-static","label-static"}
    integrity={"verified_new_long_run_client_rows":1200,"verified_reference_client_rows":2400,
        "checks":checks,"source":source_integrity(args.results),"raw_log_sha256":raw,"all_passed":True}
    integrity["r1_capture_audit"]={"verified_client_rows":60,"all_recorded_raw_file_hashes_match":True,
        "verified_input_files_sha256":embedding_files,
        "comparison_sha256":hashlib.sha256((args.results/"embedding/comparison.json").read_bytes()).hexdigest()}
    if args.write:
        integrity["audit_dependency_sha256"]=archive_dependencies(args.results)
        rows=[]
        rho=[]
        for name,m in metrics.items():
            rows.append({"method":name,**m["r40_overall"],"emd_solves":m["emd_solves"],"mean_server_s":m["mean_server_s"]})
            for rate,item in m["r40_by_rho"].items():rho.append({"method":name,"rho":rate,**item})
        files={"comparison.json":OLD["json_text"](comparison),"integrity.json":OLD["json_text"](integrity),
            "summary.csv":OLD["csv_text"](rows),"rho.csv":OLD["csv_text"](rho),
            "direction-by-round.csv":OLD["csv_text"](directions),
            "migration-clients.csv":OLD["csv_text"]([{"method":name,**x} for name,m in migration.items() for x in m["per_drift_client"]]),
            "detection.csv":OLD["csv_text"]([{"method":name,**x} for name,m in migration.items() for x in m["cumulative_detection_and_arrival"]]),
            "raw-log-sha256.json":OLD["json_text"](raw)}
        for name,text in files.items():(args.results/name).write_text(text)
        print(OLD["json_text"]({"written":list(files),"migration":{k:v["summary"] for k,v in migration.items()},"r40":{k:v["r40_overall"] for k,v in metrics.items()}}))
    else:print(OLD["json_text"](comparison))


if __name__=="__main__":main()
