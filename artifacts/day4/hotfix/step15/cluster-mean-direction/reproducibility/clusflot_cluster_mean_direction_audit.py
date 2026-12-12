"""Audit a single equal-cluster-mean direction run against fixed earlier runs."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import shutil
from zipfile import ZipFile

STEP14 = runpy.run_path(str(Path(__file__).with_name("clusflot_active_direction_audit.py")))
OLD, BASE, PREVIOUS = STEP14["OLD"], STEP14["BASE"], STEP14["PREVIOUS"]
ROOT = Path("artifacts/day4/hotfix/step15/cluster-mean-direction")
REF14 = Path("artifacts/day4/hotfix/step14/active-direction")
REF13 = Path("artifacts/day4/hotfix/step13/groupnorm-drift-head")
CHANGES = dict(cluster_mean_direction=True,
    direction_reference="candidate_cluster_minus_current_equal_cluster_mean_on_same_selected_coordinates",
    direction_cluster_mean_weighting="equal_per_cluster",
    direction_cluster_mean_timing="frozen_at_round_start_before_aggregation",
    direction_single_cluster_reference="initial_model")
DIAGNOSTIC = "direction_reference_diagnostic"


def check_new_config(config, step14):
    expected = dict(step14, method_settings=dict(step14["method_settings"], **CHANGES))
    BASE["parity"](config, expected, config.keys() | expected.keys(), "Step15 only declared reference change")


def check_new(run, step14, step13):
    check_new_config(run[0], step14[0])
    fn = OLD["check_cell"]
    original = fn.__globals__["check_config"]
    def config_validator(config, scenario, method):
        assert scenario == "feature-drift" and method == "clusflot"
        check_new_config(config, step14[0])
        STEP14["check_new_config"](step14[0], step13[0])
        original(step13[0], scenario, method)
    fn.__globals__["check_config"] = config_validator
    try:
        checked = fn(run, "feature-drift", "clusflot")
    finally:
        fn.__globals__["check_config"] = original
    checked["summary_last_round"] = OLD["verify_summary_last_round"](run)
    checked["budget_parity_with_step14"] = OLD["exact_budget"](run, step14)
    for i,p in run[2][0]["clients"].items():
        assert {k:v for k,v in p.items() if k != DIAGNOSTIC} == step14[2][0]["clients"][i], ("R1 mismatch", i)
    for key in run[1][0].keys() | step14[1][0].keys():
        if key not in BASE["TIMING"]:
            assert run[1][0][key] == step14[1][0][key], key
    checked["r1_exact_replay_excluding_new_reference_metadata_and_timing"] = True
    checked["first20_exact_replay_required"] = False
    checked["first20_caveat"] = "The mean reference changes scoring from R2, so monitoring and training may diverge before R21."
    checked["direction_diagnostics"], directions = STEP14["check_diagnostics"](run)
    for n, record in enumerate(run[2], 1):
        count = 1 if n == 1 else len(BASE["read_json"](run[1][n-2]["cluster_sizes"]))
        expected = {"type": "cluster_mean" if count > 1 else "initial_model_fallback",
                    "cluster_count": count, "frozen_before_aggregation": True}
        assert all(p[DIAGNOSTIC] == expected for p in record["clients"].values()), n
    checked["reference_metadata_checked_clients"] = 1200
    checked["reference_implementation_evidence"] = "Recorded reference type/count and archived source with independent unit tests; raw parameter means are not logged."
    return checked, directions


def fixed_r1_identity_arrival(run):
    """Supplementary identity tracking; never relabel this as current R20 semantics."""
    mapping = OLD["frozen_mapping"](run[2][0]["clients"])
    mapping["mapping_source_round"] = 1
    mapping.pop("mapping_is_frozen_after_r20")
    mapping["mapping_is_frozen_after_r1"] = True
    per_client = []
    for i in sorted(map(str, run[0]["shifted_subjects"]), key=int):
        domain = run[0]["post_shift_label_offsets"][i]
        target = mapping["rotation_to_target_cluster"][str(domain)]
        ambiguous = mapping["target_ambiguous"][str(domain)]
        source = run[2][20]["clients"][i]["source_cluster"]
        final21 = run[2][20]["clients"][i]["cluster"]
        final40 = run[2][39]["clients"][i]["cluster"]
        per_client.append({"client": i, "new_rotation": domain, "target_cluster_frozen_r1": target,
            "target_ambiguous": ambiguous, "r21_source": source,
            "eligible_needs_cluster_change": not ambiguous and source != target,
            "already_present_before_switch": not ambiguous and source == target,
            "r21_target_reached": not ambiguous and final21 == target,
            "r21_departed_preexisting_correct_target": not ambiguous and source == target and final21 != target,
            "r40_target_reached": not ambiguous and final40 == target})
    eligible = [p for p in per_client if p["eligible_needs_cluster_change"]]
    return {"semantics": "supplementary tracking of R1 cluster identities, not the main current-domain migration criterion",
            "mapping": mapping, "per_client": per_client,
            "summary": {"eligible_needs_cluster_change": len(eligible),
                "r21_target_reached_eligible": sum(p["r21_target_reached"] for p in eligible),
                "r21_target_reached_all9": sum(p["r21_target_reached"] for p in per_client),
                "r21_departed_preexisting_correct_target": sum(p["r21_departed_preexisting_correct_target"] for p in per_client),
                "r40_target_reached_all9": sum(p["r40_target_reached"] for p in per_client)}}


def source_integrity(root):
    p = root / "reproducibility"
    archive = p / "source.zip"
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    manifest = json.loads((p / "source-manifest.json").read_text())
    with ZipFile(archive) as z:
        assert len(z.namelist()) == len(set(z.namelist())) == 17
        assert {n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()} == manifest
    assert (p / "source.sha256").read_text().split()[0] == digest
    provenance = json.loads((p / "source-provenance.json").read_text())
    assert provenance["runtime_archive_sha256"] == digest
    log = (p / "run.log").read_bytes()
    assert hashlib.sha256(log).hexdigest() == provenance["run_log_sha256"]
    lines = log.decode(errors="replace").splitlines()
    observed = {}
    for action,key in (("START","observed_start_source_sha256"),("DONE","observed_done_archive_sha256")):
        rows = [line.split() for line in lines if line.startswith(action + " cluster-mean-direction ")]
        assert len(rows) == 1 and len(rows[0]) == 4
        observed[key] = {row[2]:row[3] for row in rows}
        assert observed[key] == provenance[key]
        assert set(observed[key]) == {"drift-clusflot"}
    assert observed["observed_start_source_sha256"]["drift-clusflot"] == digest
    assert provenance["run_complete"]
    assert "Verified baseline and patched runtime source" in lines
    tests = json.loads((p / "tests-metadata.json").read_text())
    assert tests["result"] == "pass" and tests["runtime_archive_sha256"] == digest
    return {"archive_sha256":digest, "all_17_runtime_files_match_manifest":True,
        "run_complete":True, "one_start_one_done_verified":True, "tests":tests, **observed}


def raw_manifest(root, scenario, method):
    manifest = {}
    for name in ("config.json", "clients.jsonl", "rounds.csv", "summary.json"):
        path = root / scenario / method / "seed-42" / name
        manifest[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    saved = root / "raw-log-sha256.json"
    if saved.exists():
        expected = json.loads(saved.read_text())
        assert all(expected[k] == v for k,v in manifest.items())
    return manifest


def archive_dependencies(root):
    dest = root / "reproducibility"
    dest.mkdir(parents=True, exist_ok=True)
    names = (Path(__file__).name, "clusflot_active_direction_audit.py",
             "clusflot_groupnorm_drift_head_audit.py", *OLD["DEPENDENCIES"])
    hashes = {}
    for name in names:
        source, target = Path(__file__).with_name(name), dest / name
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)
        hashes[name] = hashlib.sha256(target.read_bytes()).hexdigest()
    (dest / "audit-dependencies.sha256.json").write_text(OLD["json_text"](hashes))
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT)
    parser.add_argument("--step14", type=Path, default=REF14)
    parser.add_argument("--step13", type=Path, default=REF13)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    runs = {"cluster_mean":BASE["read"](args.results,"feature-drift","clusflot"),
            "step14_active":BASE["read"](args.step14,"feature-drift","clusflot"),
            "step13_clusflot":BASE["read"](args.step13,"feature-drift","clusflot"),
            "step13_heterofl":BASE["read"](args.step13,"feature-drift","heterofl")}
    checks = {}
    for name,method in (("step13_clusflot","clusflot"),("step13_heterofl","heterofl")):
        checks[name] = OLD["check_cell"](runs[name],"feature-drift",method)
        checks[name]["summary_last_round"] = OLD["verify_summary_last_round"](runs[name])
    checks["step14_active"],_ = STEP14["check_new"](runs["step14_active"], runs["step13_clusflot"])
    checks["cluster_mean"],directions = check_new(runs["cluster_mean"],runs["step14_active"],runs["step13_clusflot"])
    metrics = {name:PREVIOUS["final_metrics"](run,checks[name]) for name,run in runs.items()}
    cohorts = {name:STEP14["cohort_metrics"](run) for name,run in runs.items()}
    clustered = ("cluster_mean","step14_active","step13_clusflot")
    migration = {name:OLD["drift_detection_migration"](runs[name]) for name in clustered}
    initial_tracking = {name:fixed_r1_identity_arrival(runs[name]) for name in clustered}
    margins = {ref:{group:{str(r):{phase+"_pp":100*(cohorts["cluster_mean"][group]["checkpoints"][str(r)]["macro_"+phase]-cohorts[ref][group]["checkpoints"][str(r)]["macro_"+phase])
                       for phase in ("pre","post")} for r in (20,21,22,25,40)} for group in ("all","drift","control")}
               for ref in ("step14_active","step13_clusflot","step13_heterofl")}
    comparison = {"seed":42, "rounds":40, "methods":metrics, "fixed_cohorts":cohorts,
        "detection_and_migration":migration, "cluster_mean_minus_reference":margins,
        "supplementary_frozen_r1_identity_tracking":initial_tracking,
        "limits":["One new seed=42 run; only the reference point changes from W0 to the equal current cluster mean.",
            "The claimed 80-90 percent common visual representation has not been measured in this experiment.",
            "R1 is exact; changed scores may alter training and false alarms from R2 onward.",
            "No same-weight static R21 counterfactual exists for the new run.",
            "Main targets are independently frozen using each run's R20 semantics; ambiguous targets are excluded and reported.",
            "Supplementary R1 identity tracking is explicitly distinct from the main R20 semantic target criterion.",
            "R21 post is measured before server migration, so same-round post gain cannot be attributed to migration."]}
    raw = raw_manifest(args.results,"feature-drift","clusflot")
    references = {"step14_active":raw_manifest(args.step14,"feature-drift","clusflot"),
                  "step13_clusflot":raw_manifest(args.step13,"feature-drift","clusflot"),
                  "step13_heterofl":raw_manifest(args.step13,"feature-drift","heterofl")}
    integrity = {"verified_new_client_rows":1200, "verified_reference_client_rows":3600,
        "checks":checks, "source":source_integrity(args.results), "raw_log_sha256":raw,
        "reference_raw_sha256":references,
        "reference_source_integrity":{"step14":STEP14["source_integrity"](args.step14),"step13":OLD["source_integrity"](args.step13)},
        "all_passed":True}
    if args.write:
        integrity["audit_dependency_sha256"] = archive_dependencies(args.results)
        summary = [{"method":name,**m["r40_overall"],"emd_solves":m["emd_solves"],"mean_server_s":m["mean_server_s"]}
                   for name,m in metrics.items()]
        rho = [{"method":name,"rho":rate,**item} for name,m in metrics.items() for rate,item in m["r40_by_rho"].items()]
        cohort_rows = [{"method":name,"cohort":group,**x} for name,c in cohorts.items() for group,v in c.items() for x in v["series"]]
        files = {"comparison.json":OLD["json_text"](comparison), "integrity.json":OLD["json_text"](integrity),
            "summary.csv":OLD["csv_text"](summary), "rho.csv":OLD["csv_text"](rho),
            "drift-cohorts.csv":OLD["csv_text"](cohort_rows), "direction-by-round.csv":OLD["csv_text"](directions),
            "migration-clients.csv":OLD["csv_text"]([{"method":name,**p} for name,m in migration.items() for p in m["per_drift_client"]]),
            "detection.csv":OLD["csv_text"]([{"method":name,**p} for name,m in migration.items() for p in m["cumulative_detection_and_arrival"]]),
            "raw-log-sha256.json":OLD["json_text"](raw)}
        for name,text in files.items():
            (args.results / name).write_text(text)
        print(OLD["json_text"]({"written":list(files),"migration":{k:v["summary"] for k,v in migration.items()},
                               "r40":{k:v["r40_overall"] for k,v in metrics.items()}}))
    else:
        print(OLD["json_text"](comparison))


if __name__ == "__main__":
    main()
