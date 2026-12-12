"""Independently audit the 15 frozen CIFAR cells and write paper-facing tables.

Standard library only. No training imports, nested historical audit dependencies,
network calls, or model execution. Fails closed before writing a success report.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import mean, pstdev
from zipfile import ZipFile

METHODS = ("heterofl", "fedrolex", "mscfl", "subflot", "clusflot")
SCENARIOS = ("feature-static", "feature-drift", "label-static")
RAW_FILES = ("config.json", "rounds.csv", "clients.jsonl", "summary.json")
RATES = (0.0, 0.25, 0.5, 0.75)
PARAMS = dict(zip(RATES, (390986, 220666, 98730, 25178)))
FLOPS = dict(zip(RATES, (88488960, 50441472, 23010816, 6196992)))
TIMING = {"dispatch_s", "receive_s", "server_s", "client_s"}
DETECTORS = {"mscfl", "clusflot"}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def close(actual, expected, message, tolerance=1e-9):
    if actual is None or expected is None:
        require(actual is expected, f"{message}: {actual} != {expected}")
    else:
        require(math.isclose(float(actual), float(expected), rel_tol=tolerance, abs_tol=tolerance),
                f"{message}: {actual} != {expected}")


def finite(value, path="root"):
    if isinstance(value, float):
        require(math.isfinite(value), f"Non-finite number at {path}")
    elif isinstance(value, dict):
        for key, item in value.items():
            finite(item, f"{path}.{key}")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            finite(item, f"{path}[{i}]")


def parse_csv_value(text):
    if text == "":
        return None
    if text in ("True", "False"):
        return text == "True"
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


@dataclass
class Cell:
    path: Path
    config: dict
    rounds: list[dict]
    clients: list[dict]
    summary: dict

    @property
    def method(self):
        return self.config["method"]

    @property
    def scenario(self):
        return self.config["scenario"]


def read_cell(path):
    cfg = json.loads((path / "config.json").read_text())
    with (path / "rounds.csv").open(newline="") as stream:
        rounds = [{key: parse_csv_value(value) for key, value in row.items()} for row in csv.DictReader(stream)]
    clients = [json.loads(line) for line in (path / "clients.jsonl").read_text().splitlines() if line.strip()]
    summary = json.loads((path / "summary.json").read_text())
    finite([cfg, rounds, clients, summary])
    return Cell(path, cfg, rounds, clients, summary)


def check_config(cell):
    cfg, method = cell.config, cell.method
    expected = {"dataset": "cifar10", "architecture": "CIFAR10CNN+GroupNorm", "groupnorm": True,
                "seed": 42, "protocol_seed": 42, "rounds": 40, "drift_after": 20,
                "local_epochs": 3, "batch_size": 128, "optimizer": "sgd", "lr": 0.01,
                "device": "cuda", "initial_model_params": PARAMS[0.0], "server_torch_threads": 1,
                "client_precision": "bf16_autocast_fp32_parameters",
                "client_batching": "device_indexed_channels_last",
                "optimizer_options": {"momentum": 0.9, "weight_decay": 0.0005},
                "normalization": {"type": "GroupNorm", "num_groups": 1, "affine": False,
                                  "eps": 1e-5, "placement": "after_each_conv_before_relu"}}
    for key, value in expected.items():
        require(cfg.get(key) == value, f"{cell.path}: config.{key}")
    require(method in METHODS and cell.scenario in SCENARIOS, "Unknown method/scenario")
    require(set(cfg["pruning_rates"]) == {str(i) for i in range(1, 31)}, "Client IDs must be 1..30")
    require(Counter(cfg["pruning_rates"].values()) == Counter(dict(zip(RATES, (8, 8, 7, 7)))), "Rho allocation")
    feature = cell.scenario.startswith("feature")
    require(cfg["dataset_protocol"] == ("class_stratified_iid" if feature else "shared_class_dirichlet"), "Dataset protocol")
    require(cfg["partition"]["beta"] == (None if feature else 0.3), "Dirichlet beta")
    require(len(cfg["shifted_subjects"]) == (9 if feature else 0), "Shift cohort size")
    settings = cfg["method_settings"]
    if method in ("subflot", "clusflot"):
        close(settings["sar_lambda"], 0.01, "SAR lambda")
        require(settings["ot_projection_dtype"] == "float32" and settings["emd_cost_dtype"] == "float64", "OT precision")
    if method == "subflot":
        require(settings["alpha"] == 0.5 and settings["clusters"] == 1, "SubFLOT alpha/global model")
        require(settings["transport"] == "independent_full_otp_and_ota", "SubFLOT full OT")
    elif method == "clusflot":
        values = {"clusters": 3, "alpha": 0.7, "alpha_reset": 0.9, "cache_period": 5,
                  "window": 5, "kappa": 2.0, "warmup_rounds": 1, "embedding_c": True,
                  "active_conv1_direction": True, "cluster_mean_direction": True,
                  "warmup_embedding": "round1_embedding_c", "warmup_linkage": "ward",
                  "uplink_projection": "sparse_scatter", "downlink_projection": "hard_injective",
                  "aggregation": "sample_weighted_matched_coordinates",
                  "direction_layers": ["features.0", "features.9", "classifier"],
                  "direction_reference": "candidate_cluster_minus_current_equal_cluster_mean_on_same_selected_coordinates",
                  "direction_cluster_mean_weighting": "equal_per_cluster",
                  "direction_cluster_mean_timing": "frozen_at_round_start_before_aggregation"}
        for key, value in values.items():
            require(settings.get(key) == value, f"ClusFLOT setting {key}")
    elif method == "mscfl":
        require(settings["pre_epochs"] == 1 and settings["post_epochs"] == 2, "MSCFL phase budget")
        require(settings["clusters"] == 3 and settings["hamming_threshold"] == 1.1, "MSCFL cluster/Hamming protocol")
    else:
        require(settings["rolling_stride"] == int(method == "fedrolex"), "Slice stride")


def check_detector(method, people, history, reset_round, prior_hamming, round_id):
    """Replay logged scalar detector state; do not infer unlogged model values."""
    expected_emd = 0
    for client, person in people.items():
        if method == "clusflot":
            age = 3 if reset_round[client] is None else round_id - reset_round[client]
            require(person["migration_age"] == age, "ClusFLOT migration age")
            close(person["dispatch_alpha"], 0.9 if age == 0 else 0.7, "Proxy reset alpha")
            values = history[client]
            threshold = mean(values) + 2 * max(pstdev(values), 0.08 * mean(values), 1e-6) if len(values) == 5 else None
            close(person["threshold"], threshold, "ClusFLOT threshold replay")
            close(person["cost"], 0.5 * (person["transport_cost"] + 1 - person["direction_cosine"]), "Combined score")
            flag = age >= 3 and threshold is not None and person["cost"] > threshold
            require(person["triggered"] == flag, "ClusFLOT trigger replay")
            candidates = person["candidate_similarities"]
            if flag:
                require(set(candidates) == {"0", "1", "2"}, "All candidate clusters scored")
                source = str(person["source_cluster"])
                order = [source] + [str(i) for i in range(3) if str(i) != source]
                target = max(order, key=candidates.__getitem__)
                require(person["cluster"] == int(target), "Candidate maximum/source-first tie")
            else:
                require(not candidates, "Unflagged client has candidates")
                require(round_id == 1 or person["cluster"] == person["source_cluster"], "Unflagged migration")
            reset = flag or person["migrated"]
            history[client] = [] if reset else (values + [person["cost"]])[-5:]
            if reset:
                reset_round[client] = round_id + 1
            expected_emd += 12 if flag else 4 if round_id == 1 or (round_id - 1) % 5 == 0 else 0
            ref = person["direction_reference_diagnostic"]
            require(ref == {"type": "initial_model_fallback" if round_id == 1 else "cluster_mean",
                            "cluster_count": 1 if round_id == 1 else 3, "frozen_before_aggregation": True}, "Direction reference metadata")
            diag = person["direction_diagnostic"]
            close(person["direction_cosine"], mean(diag["layer_cosines"]), "Layer cosine mean", 2e-7)
        elif method == "mscfl":
            distance = person["hamming_distance"]
            expected = None if prior_hamming[client] is None else 1.1 * prior_hamming[client]
            close(person["threshold"], expected, "MSCFL previous-Hamming threshold")
            require(person["triggered"] == (distance is not None and expected is not None and distance > expected), "MSCFL trigger replay")
            require(distance is None if round_id == 1 else isinstance(distance, int) and 0 <= distance <= 480, "Hamming range")
            require(person["mask_bits"] == 480, "MSCFL mask bits")
            if person["rho"] == 0 and distance is not None:
                require(distance == 0, "Unpruned mask must stay fixed")
            prior_hamming[client] = distance
        else:
            require(not person["triggered"] and not person["migrated"], "Method has no detector/migration")
            require(person["cluster"] == person["source_cluster"] == 0, "Single global cluster")
    return 240 if method == "subflot" else expected_emd


def audit_cell(cell):
    check_config(cell)
    cfg, method = cell.config, cell.method
    require(len(cell.rounds) == len(cell.clients) == 40, f"Incomplete cell: {cell.path}")
    ids = set(cfg["pruning_rates"])
    shift = set(map(str, cfg["shifted_subjects"]))
    history, resets, hamming = ({i: [] for i in ids}, dict.fromkeys(ids), dict.fromkeys(ids))
    prior_clusters = dict.fromkeys(ids, 0)
    budget = []
    for number, (row, packet) in enumerate(zip(cell.rounds, cell.clients), 1):
        require(row["round"] == packet["round"] == number, "Round sequence")
        people = packet["clients"]
        require(set(people) == ids and row["clients"] == 30, "Client completeness")
        after = cell.scenario == "feature-drift" and number > 20
        require(row["after_shift"] == after, "Drift boundary")
        for client, person in people.items():
            rho = cfg["pruning_rates"][client]
            require(person["rho"] == rho, "Fixed rho")
            n = sum(cfg["partition"]["class_counts_by_client"]["train"][client])
            nt = sum(cfg["partition"]["class_counts_by_client"]["test"][client])
            train = person["training"]
            require(train["samples"] == n and train["examples_seen"] == 3 * n and train["steps"] == 3 * math.ceil(n / 128), "Training sample/step budget")
            require(person["in_shift_group"] == (client in shift), "Fixed shift cohort")
            require(person["shifted"] == (after and client in shift), "Shifted flag")
            offset = cfg["post_shift_label_offsets" if after else "initial_label_offsets"][client]
            require(person["label_offset"] == offset, "Rotation protocol")
            for phase in ("pre", "post"):
                evaluation = person[phase]
                require(evaluation["samples"] == nt and 0 <= evaluation["correct"] <= nt, "Test count")
                close(evaluation["accuracy"], evaluation["correct"] / nt, "Accuracy from counts")
            close(train["loss"], train["ce_loss"] + train["sar_loss"], "CE plus SAR", 2e-6)
            age = person.get("migration_age", 3)
            gamma = min(1, age / 3)
            weight = 0.01 * gamma * rho if method in ("clusflot", "subflot") else 0
            close(train["sar_weight"], weight, "SAR coefficient")
            expected_download = 4 * PARAMS[0 if method == "mscfl" else rho]
            expected_upload = 4 * PARAMS[rho] + (60 if method == "mscfl" else 0)
            require(person["download_bytes"] == expected_download and person["upload_bytes"] == expected_upload, "Payload formula")
            require(person["upload_mask_bytes"] == (60 if method == "mscfl" else 0), "Mask payload")
            expected_flops = n * (FLOPS[0] + 2 * FLOPS[rho]) if method == "mscfl" else n * 3 * FLOPS[rho]
            require(person["train_conv_linear_flops"] == expected_flops, "Training FLOPs formula")
            require(person["peak_model_params"] == PARAMS[0 if method == "mscfl" else rho], "Peak model parameter formula")
            require(person["source_cluster"] == prior_clusters[client], "Source cluster continuity")
            require(person["migrated"] == (number > 1 and person["cluster"] != person["source_cluster"]), "Migration definition")
            if method == "mscfl":
                require(train["phase_examples"] == {"full": n, "pruned": 2 * n}, "MSCFL two phases")
            budget.append((number, client, n, nt, rho, train["steps"]))
        expected_emd = check_detector(method, people, history, resets, hamming, number)
        require(row["emd_solves"] == expected_emd, f"EMD accounting round {number}: {row['emd_solves']} != {expected_emd}")
        expected_recluster = method == "mscfl" and number > 1 and any(p["triggered"] for p in people.values())
        require(row["reclustered"] == expected_recluster, "Recluster flag")
        prior_clusters = {i: p["cluster"] for i, p in people.items()}
        sizes = Counter(prior_clusters.values())
        require(all(row["cluster_sizes"].get(str(k), 0) == sizes.get(k, 0) for k in range(3)), "Cluster sizes")
        for key in ("download_bytes", "upload_bytes", "train_conv_linear_flops"):
            require(row[key] == sum(p[key] for p in people.values()), f"Exact integer round sum {key}")
        close(row["peak_model_params"], max(p["peak_model_params"] for p in people.values()), "Peak maximum")
        close(row["peak_model_params_mean"], mean(p["peak_model_params"] for p in people.values()), "Peak mean")
        for key, group, phase in (("macro_accuracy_pre", ids, "pre"), ("macro_accuracy", ids, "post"),
                                   ("shift_group_accuracy_pre", shift, "pre"), ("shift_group_accuracy", shift, "post"),
                                   ("control_accuracy", ids - shift, "post")):
            close(row[key], mean(people[i][phase]["accuracy"] for i in group) if group else None, key)
        for key in ("triggered", "migrated"):
            require(row[key] == sum(p[key] for p in people.values()), "Event counts")
            require(row["shift_group_" + key] == sum(people[i][key] for i in shift), "Shift event counts")
        close(row["server_s"], row["dispatch_s"] + row["receive_s"], "Server time sum")
        require(all(row[k] >= 0 for k in TIMING), "Negative timing")
    expected_last = dict(cell.summary["last_round"])
    expected_last["cluster_sizes"] = json.loads(expected_last["cluster_sizes"])
    require(expected_last == cell.rounds[-1], "Summary last round exact match")
    require(cell.summary["rounds_completed"] == 40, "Summary rounds")
    require(cell.summary["total_emd_solves"] == sum(r["emd_solves"] for r in cell.rounds), "Summary EMD")
    return {"verified_rounds": 40, "verified_client_rounds": 1200,
            "config_and_budget_verified": True, "round_metrics_recomputed": True,
            "detector_scalar_state_replayed": method in DETECTORS,
            "emd_formula_verified": True,
            "budget_sha256": hashlib.sha256(json.dumps(budget, sort_keys=True).encode()).hexdigest()}


def eligible(method, person):
    return person.get("threshold") is not None and (method != "clusflot" or person["migration_age"] >= 3)


def event_metrics(cell, clients, start, stop):
    selected = [p for record in cell.clients[start-1:stop] for i, p in record["clients"].items() if i in clients]
    if cell.method not in DETECTORS:
        return {"status": "not_applicable_no_detector", "client_rounds": len(selected),
                "trigger_events": None, "migration_events": None, "eligible_opportunities": None,
                "event_rate_all_client_rounds": None, "event_rate_eligible_opportunities": None}
    flags = sum(p["triggered"] for p in selected)
    opportunities = sum(eligible(cell.method, p) for p in selected)
    return {"status": "measured", "client_rounds": len(selected), "trigger_events": flags,
            "migration_events": sum(p["migrated"] for p in selected), "eligible_opportunities": opportunities,
            "event_rate_all_client_rounds": flags / len(selected) if selected else None,
            "event_rate_eligible_opportunities": flags / opportunities if opportunities else None}


def frozen_mapping(people):
    table = [[sum(p["cluster"] == c and p["label_offset"] == d for p in people.values()) for d in range(3)] for c in range(3)]
    scores = [(sum(table[c][mapping[c]] for c in range(3)), mapping) for mapping in itertools.permutations(range(3))]
    best = max(n for n, _ in scores)
    optimal = [mapping for n, mapping in scores if n == best]
    chosen = optimal[0]
    candidates = {str(d): sorted({m.index(d) for m in optimal}) for d in range(3)}
    target = {str(d): chosen.index(d) for d in range(3)}
    ambiguous = {}
    for d in range(3):
        row = table[target[str(d)]]
        modes = [j for j, n in enumerate(row) if n == max(row)]
        ambiguous[str(d)] = len(candidates[str(d)]) > 1 or modes != [d] or max(row) == 0
    return {"mapping_source_round": 20, "cluster_by_rotation_counts": table,
            "hungarian_matched_clients": best, "number_of_optimal_assignments": len(optimal),
            "rotation_to_target_cluster": target, "target_candidates": candidates,
            "target_ambiguous": ambiguous, "mapping_frozen_before_drift": True,
            "algorithm": "Exhaustive 3! maximum assignment, lexicographic tie choice; tied or nonmodal targets excluded"}


def migration_metrics(cell):
    if cell.method != "clusflot" or cell.scenario != "feature-drift":
        return None
    cfg = cell.config
    mapping = frozen_mapping(cell.clients[19]["clients"])
    rows = []
    for i in sorted(map(str, cfg["shifted_subjects"]), key=int):
        p = cell.clients[20]["clients"][i]
        target = mapping["rotation_to_target_cluster"][str(cfg["post_shift_label_offsets"][i])]
        ambiguous = mapping["target_ambiguous"][str(cfg["post_shift_label_offsets"][i])]
        needs = not ambiguous and p["source_cluster"] != target
        rows.append({"client": i, "rho": p["rho"], "target_cluster_frozen_r20": target,
                     "target_ambiguous": ambiguous, "source_cluster": p["source_cluster"], "r21_cluster": p["cluster"],
                     "needs_cluster_change": needs, "r21_triggered": p["triggered"], "r21_migrated": p["migrated"],
                     "r21_target_reached": not ambiguous and p["cluster"] == target,
                     "r21_departed_preexisting_correct_target": not ambiguous and p["source_cluster"] == target and p["cluster"] != target,
                     "r40_target_reached": not ambiguous and cell.clients[39]["clients"][i]["cluster"] == target})
    need = [p for p in rows if p["needs_cluster_change"]]
    return {"fixed_r20_mapping": mapping, "clients": rows, "summary": {
        "drift_clients": 9, "ambiguous_targets": sum(p["target_ambiguous"] for p in rows),
        "needs_cluster_change": len(need), "r21_detected_all9": sum(p["r21_triggered"] for p in rows),
        "r21_detected_among_needs_change": sum(p["r21_triggered"] for p in need),
        "r21_reached_target_among_needs_change": sum(p["r21_target_reached"] for p in need),
        "r21_departed_preexisting_correct_target": sum(p["r21_departed_preexisting_correct_target"] for p in rows),
        "r40_reached_target_among_needs_change": sum(p["r40_target_reached"] for p in need)},
        "limitation": "Frozen R20 cluster labels may change semantics after drift; this is identity tracking, not causal proof of recovery."}


def summarize(cell):
    cfg, rounds = cell.config, cell.rounds
    all_ids = set(cfg["pruning_rates"])
    shifted = set(map(str, cfg["shifted_subjects"]))
    r40 = cell.clients[-1]["clients"]
    drift = cell.scenario == "feature-drift"
    static = event_metrics(cell, all_ids, 1, 20 if drift else 40)
    control = event_metrics(cell, all_ids - shifted, 21, 40) if drift else None
    r21 = event_metrics(cell, shifted, 21, 21) if drift else None
    migration = migration_metrics(cell)
    flat = {"scenario": cell.scenario, "method": cell.method, "seed": 42,
            "r40_pre": rounds[-1]["macro_accuracy_pre"], "r40_post": rounds[-1]["macro_accuracy"],
            "r40_drift_group_post": rounds[-1]["shift_group_accuracy"] if drift else None,
            "r20_post": rounds[19]["macro_accuracy"], "r21_pre": rounds[20]["macro_accuracy_pre"],
            "r21_post": rounds[20]["macro_accuracy"],
            "r21_all_triggered": rounds[20]["triggered"] if drift and cell.method in DETECTORS else None,
            "r21_all_migrated": rounds[20]["migrated"] if drift and cell.method in DETECTORS else None,
            "r21_shifted_triggered": r21["trigger_events"] if r21 else None,
            "r21_shifted_migrated": r21["migration_events"] if r21 else None,
            "r21_control_triggered": rounds[20]["triggered"] - rounds[20]["shift_group_triggered"] if drift and cell.method in DETECTORS else None,
            "r21_control_migrated": rounds[20]["migrated"] - rounds[20]["shift_group_migrated"] if drift and cell.method in DETECTORS else None,
            "static_trigger_events": static["trigger_events"], "static_client_rounds": static["client_rounds"],
            "static_eligible_opportunities": static["eligible_opportunities"],
            "static_fpr_all_client_rounds": static["event_rate_all_client_rounds"],
            "static_fpr_eligible_opportunities": static["event_rate_eligible_opportunities"],
            "post_drift_control_flags": control["trigger_events"] if control else None,
            "post_drift_control_client_rounds": control["client_rounds"] if control else None,
            "post_drift_control_fpr": control["event_rate_all_client_rounds"] if control else None,
            "download_mb_per_client_round": mean(r["download_bytes"] for r in rounds) / 30e6,
            "upload_mb_per_client_round": mean(r["upload_bytes"] for r in rounds) / 30e6,
            "mean_client_peak_model_params": mean(r["peak_model_params_mean"] for r in rounds),
            "max_client_peak_model_params": max(r["peak_model_params"] for r in rounds),
            "conv_linear_train_mflops_per_client_round": mean(r["train_conv_linear_flops"] for r in rounds) / 30e6,
            "mean_dispatch_s": mean(r["dispatch_s"] for r in rounds),
            "mean_receive_s": mean(r["receive_s"] for r in rounds),
            "mean_server_s": mean(r["server_s"] for r in rounds),
            "total_emd_solves": sum(r["emd_solves"] for r in rounds),
            "total_migration_events": sum(r["migrated"] for r in rounds)}
    for key in ("needs_cluster_change", "r21_reached_target_among_needs_change", "r21_departed_preexisting_correct_target"):
        flat[key] = migration["summary"][key] if migration else None
    rho_rows = []
    for rho in RATES:
        people = [p for p in r40.values() if p["rho"] == rho]
        pre, post = (mean(p[phase]["accuracy"] for p in people) for phase in ("pre", "post"))
        rho_rows.append({"scenario": cell.scenario, "method": cell.method, "rho": rho, "clients": len(people),
                         "r40_pre": pre, "r40_post": post, "r40_local_gain_pp": 100 * (post - pre),
                         "r40_ce_loss": mean(p["training"]["ce_loss"] for p in people),
                         "r40_sar_loss": mean(p["training"]["sar_loss"] for p in people)})
    checkpoints = [{"round": n, "all_pre": rounds[n-1]["macro_accuracy_pre"], "all_post": rounds[n-1]["macro_accuracy"],
                    "shift_pre": rounds[n-1]["shift_group_accuracy_pre"] if drift else None,
                    "shift_post": rounds[n-1]["shift_group_accuracy"] if drift else None} for n in (20, 21, 22, 25, 30, 40)]
    return {"flat": flat, "r40_by_rho": rho_rows, "static_events": static,
            "post_drift_control_events": control, "r21_shifted_events": r21,
            "migration": migration, "checkpoints": checkpoints}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def check_reference_fixture(cell, fixture):
    """Compact reference is optional; main integrity does not need old archives."""
    expected = json.loads(fixture.read_text())
    actual_clients = canonical_digest(cell.clients)
    actual_rounds = canonical_digest([{k: v for k, v in row.items() if k not in TIMING} for row in cell.rounds])
    require(actual_clients == expected["canonical_clients_sha256"], "Step15 fixture client replay")
    require(actual_rounds == expected["canonical_non_timing_rounds_sha256"], "Step15 fixture round replay")
    return {"fixture_sha256": hashlib.sha256(fixture.read_bytes()).hexdigest(),
            "all_1200_clients_exact": True, "all_40_nontiming_rounds_exact": True,
            "reference": expected}


def audit_provenance(runs, raw):
    repro = runs / "reproducibility"
    read = lambda name: json.loads((repro / name).read_text())
    protocol, provenance, binding = read("protocol.json"), read("source-provenance.json"), read("commit-verification.json")
    manifest = read("source-manifest.json")
    source = repro / "source.zip"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    require(digest == protocol["source_sha256"] == provenance["runtime_archive_sha256"], "Runtime source ZIP digest")
    require((repro / "source.sha256").read_text().split()[0] == digest, "Runtime source digest file")
    with ZipFile(source) as zipped:
        names = zipped.namelist()
        require(len(names) == len(set(names)) == 17, "Source archive member set")
        require({name: hashlib.sha256(zipped.read(name)).hexdigest() for name in names} == manifest, "Source archive manifest")
    require(manifest == protocol["source_manifest"] == binding["manifest"], "Commit-bound runtime manifest")
    require(binding["all_17_runtime_files_equal_git_commit"] and provenance["all_17_runtime_files_equal_git_commit"], "Commit binding status")
    require(protocol["source_commit"] == binding["commit"] == provenance["source_commit"], "Single source commit")
    trials = protocol["trials"]
    require(len(trials) == 10 and provenance["run_complete"] and provenance["runtime_worker_verified_source"], "Runtime completion/source verification")
    require(len(provenance["observed_start_source_sha256"]) == len(provenance["observed_done_archive_sha256"]) == 10, "Ten START/DONE records")
    run_log = (repro / "run.log").read_bytes()
    require(hashlib.sha256(run_log).hexdigest() == provenance["run_log_sha256"], "Run log hash")
    lines = run_log.decode().splitlines()
    require(f"VERIFIED runtime {digest} commit {protocol['source_commit']}" in lines, "Worker verified-runtime log evidence")
    for action, field in (("START", "observed_start_source_sha256"), ("DONE", "observed_done_archive_sha256")):
        observed = [line.split() for line in lines if line.startswith(f"{action} day4-final-cifar ")]
        require(len(observed) == 10 and all(len(row) == 4 for row in observed), f"Exactly ten {action} markers")
        require(len({row[2] for row in observed}) == 10, f"Unique {action} trials")
        require({row[2]: row[3] for row in observed} == provenance[field], f"{action} manifest matches raw log")
    observed_raw, physical, logical = {}, 0, 0
    executions = {}
    for trial in trials:
        name = trial["name"]
        marker = read(f"collected/{name}.json")
        execution = marker["execution"]
        expected = {"trial": name, "method": trial["method"], "invocation_scenario": trial["scenario"],
                    "outputs": trial["outputs"], "source_sha256": digest, "source_commit": protocol["source_commit"],
                    "source_repository": protocol["repository"], "args_template": trial["args"],
                    "physical_training_rounds": 60 if len(trial["outputs"]) == 2 else 40,
                    "logical_result_rounds": 40 * len(trial["outputs"]),
                    "shared_prefix_rounds": 20 if len(trial["outputs"]) == 2 else 0}
        require(all(execution.get(k) == v for k, v in expected.items()), f"{name} execution provenance")
        require(execution["process_exit_code"] == 0 or (execution["process_exit_code"] is None and execution["supervisor_recovered_existing_cell"]), "Worker completion")
        require(provenance["observed_start_source_sha256"][name] == digest, "Worker START source")
        require(provenance["observed_done_archive_sha256"][name] == marker["archive_sha256"], "Worker DONE ZIP")
        for scenario in trial["outputs"]:
            for filename in RAW_FILES:
                key = f"{scenario}/{trial['method']}/seed-42/{filename}"
                observed_raw[key] = marker["files_sha256"][key]
        physical += execution["physical_training_rounds"]
        logical += execution["logical_result_rounds"]
        executions[name] = execution
    require(observed_raw == raw and physical == 500 and logical == 600, "Collected raw file hashes and physical/logical counts")
    tests = read("tests-metadata.json")
    require(tests["result"] == "pass" and tests["runtime_archive_sha256"] == digest, "Archived source tests")
    return {"source_commit": protocol["source_commit"], "source_archive_sha256": digest,
            "dataset_archive_sha256": protocol["dataset_archive_sha256"],
            "runtime_file_count": 17, "all_runtime_files_match_bound_manifest": True,
            "all_60_raw_files_match_collection_manifests": True,
            "all_10_worker_executions_verified": True, "source_tests": tests,
            "executions": executions, "binding_evidence": "Archived commit verification manifest, independently matched to the runtime ZIP; no network/Git fetch performed by this audit."}


def pct(value):
    return "N/A" if value is None else f"{100 * value:.2f}"


def markdown(results, savings):
    lines = ["# Day 4 CIFAR-10：冻结配置完整对照", "",
             "所有数值来自 seed=42、统一 GroupNorm 主干、SGD 0.01、3 个本地 epoch、40 轮的 15 个 cell。单种子诊断比较，不表示统计显著性。", "",
             "## 准确率（%）", "", "| 场景 | 方法 | R40 Pre | R40 Post | 漂移组 R40 Post |", "| --- | --- | ---: | ---: | ---: |"]
    for r in results:
        f = r["flat"]
        lines.append(f"| {f['scenario']} | {f['method']} | {pct(f['r40_pre'])} | {pct(f['r40_post'])} | {pct(f['r40_drift_group_post'])} |")
    lines += ["", "Pre 是本轮下发后、本地训练前；Post 是本地训练后、服务器收取前。MSCFL 的 Pre 为完整模型，Post 为剪后模型。R21 迁移只影响 R22 及后续下发。", "",
              "## 系统开销", "", "| 场景 | 方法 | 下行 MB/客户端轮 | 上行 MB/客户端轮 | 平均客户端峰值参数 | Conv/Linear 训练 MFLOPs/客户端轮 | 服务端 s/轮 | EMD 总数 |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in results:
        f = r["flat"]
        lines.append(f"| {f['scenario']} | {f['method']} | {f['download_mb_per_client_round']:.4f} | {f['upload_mb_per_client_round']:.4f} | {f['mean_client_peak_model_params']:.1f} | {f['conv_linear_train_mflops_per_client_round']:.1f} | {f['mean_server_s']:.4f} | {f['total_emd_solves']} |")
    lines += ["", "MB 使用 10^6 字节。通信为逻辑张量载荷（MSCFL 上传含 60 B mask），不含传输协议开销。峰值参数不是实测显存；所有方法的全客户端最大模型参数均为 390,986。FLOPs 仅计 Conv/Linear，排除 GroupNorm、损失、SAR、优化器和评估。服务端秒数为 dispatch+receive。", "",
              "## 漂移与稳定性", "", "| 场景 | 方法 | 静态 flags/客户端轮 | 静态 flags/可检测机会 | R21 漂移组检出/9 | R21 漂移组迁移 | 漂移后对照 flags/420 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in results:
        f = r["flat"]
        detected = f["static_trigger_events"] is not None
        stat = f"{f['static_trigger_events']}/{f['static_client_rounds']}" if detected else "N/A"
        eligible_rate = f"{f['static_trigger_events']}/{f['static_eligible_opportunities']}" if detected else "N/A"
        r21 = f"{f['r21_shifted_triggered']}/9" if f["r21_shifted_triggered"] is not None else "N/A"
        moves = str(f["r21_shifted_migrated"]) if f["r21_shifted_migrated"] is not None else "N/A"
        controls = f"{f['post_drift_control_flags']}/420" if f["post_drift_control_flags"] is not None else "N/A"
        lines.append(f"| {f['scenario']} | {f['method']} | {stat} | {eligible_rate} | {r21} | {moves} | {controls} |")
    m = next(r["migration"] for r in results if r["migration"] is not None)["summary"]
    lines += ["", f"ClusFLOT 的 R20 固定簇↔旋转域映射下，R21 需换簇者精准到达 {m['r21_reached_target_among_needs_change']}/{m['needs_cluster_change']}；误移出原本正确目标簇 {m['r21_departed_preexisting_correct_target']} 人；模糊目标 {m['ambiguous_targets']} 人（排除于精准迁移分母）。个体记录及映射列联表见 summary.json。", "",
              "ClusFLOT 使用滑窗/相对噪声地板与冷却；MSCFL 使用前轮 Hamming 距离的 1.1 倍门限并全网重聚类。无检测器的 HeteroFL、FedRolex、SubFLOT 记 N/A，不能当作零误报检测器。", "", "## 相对系统收益", ""]
    for s in savings:
        lines.append(f"- {s['scenario']}：ClusFLOT 对 MSCFL 下行减少 {100*s['download_saving_vs_mscfl']:.2f}%，平均峰值模型参数减少 {100*s['mean_peak_params_saving_vs_mscfl']:.2f}%，Conv/Linear 训练量减少 {100*s['conv_linear_flops_saving_vs_mscfl']:.2f}%；对 SubFLOT 服务端墙钟 {s['server_speedup_vs_subflot']:.3f}×，EMD 减少 {100*s['emd_saving_vs_subflot']:.2f}%。")
    lines += ["", "完整逻辑归档：600 轮、18,000 客户端轮次。feature-pair 复用 R1–20 后实际执行 500 轮、15,000 客户端轮次。共享前缀时间来自同一次测量；不得相加为两次物理执行或独立观测。15 组最终结果没有复用历史长实验。", "",
              "详细 R40 四档 rho 表见 r40_by_rho.csv；逐项校验见 integrity.json；冻结协议和基线适配声明见 protocol-review.md。此前 HAR 归档是独立历史结果，保留其原始源码与提交来源。", ""]
    return "\n".join(lines)


def build_report(runs, output, step15=None, reference_fixture=None):
    cells = {(s, m): read_cell(runs / s / m / "seed-42") for s in SCENARIOS for m in METHODS}
    checks = {}
    for (scenario, method), cell in cells.items():
        try:
            checks[f"{scenario}/{method}"] = audit_cell(cell)
        except (AssertionError, KeyError, TypeError) as error:
            raise AssertionError(f"{scenario}/{method}: {error}") from error
    common = ("archive_sha256", "initial_model_sha256", "pruning_rates", "normalization", "optimizer_options",
              "device_name", "torch", "cuda", "client_precision", "client_batching")
    reference = next(iter(cells.values())).config
    for cell in cells.values():
        for key in common:
            require(cell.config[key] == reference[key], f"Cross-cell common config {key}")
    for scenario in SCENARIOS:
        first = cells[scenario, METHODS[0]]
        for method in METHODS:
            cell = cells[scenario, method]
            for key in ("partition", "split_sha256", "manifest_sha256", "initial_label_offsets", "post_shift_label_offsets", "shifted_subjects"):
                require(cell.config[key] == first.config[key], f"Cross-method {scenario}/{key}")
            require(checks[f"{scenario}/{method}"]["budget_sha256"] == checks[f"{scenario}/{METHODS[0]}"]["budget_sha256"], "Cross-method example/step budget")
    for method in METHODS:
        static, drift = cells["feature-static", method], cells["feature-drift", method]
        require({k: v for k, v in static.config.items() if k != "scenario"} ==
                {k: v for k, v in drift.config.items() if k != "scenario"}, "Feature pair configuration parity")
        require(static.rounds[:20] == drift.rounds[:20] and static.clients[:20] == drift.clients[:20], "Feature pair shared prefix exact equality")
        require(static.config["paired_feature_prefix_rounds"] == drift.config["paired_feature_prefix_rounds"] == 20, "Feature pair metadata")
        require(cells["label-static", method].config["paired_feature_prefix_rounds"] == 0, "Label not paired")
    replay = None
    if step15 is not None:
        historical = read_cell(step15 / "feature-drift" / "clusflot" / "seed-42")
        final = cells["feature-drift", "clusflot"]
        require(final.clients == historical.clients, "Frozen Step15 exact client replay")
        for new, old in zip(final.rounds, historical.rounds, strict=True):
            require({k: v for k, v in new.items() if k not in TIMING} == {k: v for k, v in old.items() if k not in TIMING}, "Frozen Step15 non-timing round replay")
        replay = {"path": str(step15), "all_1200_clients_exact": True, "all_40_nontiming_rounds_exact": True}
    if reference_fixture is not None:
        replay = check_reference_fixture(cells["feature-drift", "clusflot"], reference_fixture)
    results = [summarize(c) for c in cells.values()]
    by_key = {(r["flat"]["scenario"], r["flat"]["method"]): r["flat"] for r in results}
    savings = []
    for scenario in SCENARIOS:
        c, m, s = (by_key[scenario, name] for name in ("clusflot", "mscfl", "subflot"))
        savings.append({"scenario": scenario,
                        "download_saving_vs_mscfl": 1 - c["download_mb_per_client_round"] / m["download_mb_per_client_round"],
                        "mean_peak_params_saving_vs_mscfl": 1 - c["mean_client_peak_model_params"] / m["mean_client_peak_model_params"],
                        "conv_linear_flops_saving_vs_mscfl": 1 - c["conv_linear_train_mflops_per_client_round"] / m["conv_linear_train_mflops_per_client_round"],
                        "server_speedup_vs_subflot": s["mean_server_s"] / c["mean_server_s"],
                        "emd_saving_vs_subflot": 1 - c["total_emd_solves"] / s["total_emd_solves"]})
    raw = {str((c.path / name).relative_to(runs)): hashlib.sha256((c.path / name).read_bytes()).hexdigest() for c in cells.values() for name in RAW_FILES}
    provenance = audit_provenance(runs, raw)
    require(reference["archive_sha256"] == provenance["dataset_archive_sha256"], "All cell datasets match frozen execution protocol")
    integrity = {"all_passed": True, "verified_cells": 15, "verified_rounds": 600, "verified_client_rounds": 18000,
                 "checks": checks, "same_common_configuration": True, "same_scenario_partition_and_budget": True,
                 "all_feature_prefixes_exact": True, "frozen_step15_replay": replay, "raw_sha256": raw,
                 "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 "source_provenance": provenance,
                 "physical_execution": {"executed_rounds": 500, "logical_rounds": 600, "executed_client_rounds": 15000,
                                        "logical_client_rounds": 18000, "shared_prefix_per_method": 20}}
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "integrity.json", integrity)
    write_json(output / "summary.json", {"results": results, "savings": savings,
               "units": {"accuracy": "fraction", "communication_mb": "decimal MB per client per round",
                         "flops": "analytical Conv/Linear only, excludes GroupNorm/loss/SAR/optimizer/evaluation",
                         "server_seconds": "dispatch plus receive, per round", "peak_model_params": "model size, not measured memory"}})
    write_csv(output / "summary.csv", [r["flat"] for r in results])
    write_csv(output / "r40_by_rho.csv", [p for r in results for p in r["r40_by_rho"]])
    write_csv(output / "system_savings.csv", savings)
    (output / "report.md").write_text(markdown(results, savings))
    return integrity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="Parent of feature-static, feature-drift and label-static")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--step15", type=Path, help="Optional exact replay check against archived Step15 feature-drift ClusFLOT")
    parser.add_argument("--reference-fixture", type=Path, help="Optional compact Step15 digest fixture; avoids all historical log dependencies")
    args = parser.parse_args()
    integrity = build_report(args.runs, args.output, args.step15, args.reference_fixture)
    print(json.dumps({k: integrity[k] for k in ("all_passed", "verified_cells", "verified_rounds", "verified_client_rounds")}))


if __name__ == "__main__":
    main()
