"""Evaluate three declared Ward branch weights on identical captured R1 inputs."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from io import StringIO
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from sklearn.metrics import adjusted_rand_score
import torch
from torch.nn.functional import normalize

ROOT = Path("artifacts/day4/hotfix/step14/active-direction/embedding")
REFERENCE = Path("artifacts/day4/hotfix/step12/groupnorm-r1-40")
SCENARIOS = ("feature-static", "label-static")
RATES = (0.0, 0.25, 0.5, 0.75)
WEIGHTS = ((0.5, 0.5), (0.35, 0.65), (0.4, 0.6))
TIMING = {"dispatch_s", "receive_s", "server_s", "client_s"}


def digest(conv, head):
    state = sha256()
    for array in (conv, head):
        state.update(array.size.to_bytes(8, "little"))
        state.update(array.tobytes(order="C"))
    return state.hexdigest()


def conditional_label_association(config, ids, labels, rhos):
    counts = np.asarray([config["partition"]["class_counts_by_client"]["train"][i] for i in ids], dtype=float)
    roots = np.sqrt(counts / counts.sum(axis=1, keepdims=True))
    i, j = np.triu_indices(len(ids), 1)
    distances = 0.5 * np.square(roots[i] - roots[j]).sum(axis=1)

    def statistic(assigned):
        same = assigned[i] == assigned[j]
        return float(distances[~same].mean() - distances[same].mean())

    observed = statistic(labels)
    strata = [np.flatnonzero(rhos == r) for r in RATES]
    rng = np.random.default_rng(42)
    null = []
    for _ in range(9999):
        shuffled = labels.copy()
        for stratum in strata:
            shuffled[stratum] = rng.permutation(labels[stratum])
        null.append(statistic(shuffled))
    exceed = sum(value >= observed - 1e-12 for value in null)
    return {"distance": "squared Hellinger on normalized training label frequencies",
            "between_minus_within": observed, "null_mean": float(np.mean(null)),
            "conditional_one_sided_p": (1 + exceed) / 10000,
            "permutations": 9999, "permutation_seed": 42, "exceedances": exceed,
            "null": "shuffle cluster labels within pruning-rate groups; preserve cluster-by-rho counts",
            "scope": "post-hoc clustering-association diagnostic, not an accuracy significance test"}


def clustering_metrics(config, ids, labels, rhos, scenario):
    cluster_rho = [[int(np.sum((labels == k) & (rhos == r))) for r in RATES] for k in range(3)]
    metrics = {"cluster_ids": [0, 1, 2], "cluster_sizes": np.bincount(labels, minlength=3).tolist(),
               "rho_order": list(RATES), "cluster_by_rho_counts": cluster_rho,
               "rho_coverage_by_cluster": [sum(value > 0 for value in row) for row in cluster_rho],
               "all_clusters_have_four_rho": all(all(value > 0 for value in row) for row in cluster_rho),
               "cluster_assignment": dict(zip(ids, labels.tolist(), strict=True))}
    if scenario == "feature-static":
        domains = np.array([config["initial_label_offsets"][i] for i in ids])
        table = [[int(np.sum((labels == k) & (domains == d))) for d in range(3)] for k in range(3)]
        best = max(sum(table[k][permutation[k]] for k in range(3))
                   for permutation in itertools.permutations(range(3)))
        ari = float(adjusted_rand_score(domains, labels))
        metrics.update(rotation_order_degrees=[0, 90, 180], cluster_by_rotation_counts=table,
                       matched_clients=best, matched_accuracy=best / len(ids), adjusted_rand_index=ari,
                       feature_gate=best >= 25 and ari > 0.55)
    else:
        association = conditional_label_association(config, ids, labels, rhos)
        metrics.update(label_association=association, label_gate=association["conditional_one_sided_p"] < 0.001)
    return metrics


def load_and_audit(root, reference_root, scenario):
    directory = root / scenario / "clusflot" / "seed-42"
    reference = reference_root / scenario / "clusflot" / "seed-42"
    config = json.loads((directory / "config.json").read_text())
    old_config = json.loads((reference / "config.json").read_text())
    expected = {**old_config, "rounds": 1}
    assert config == expected, {k: [expected.get(k), config.get(k)] for k in config.keys() | expected.keys()
                               if expected.get(k) != config.get(k)}
    rows = [json.loads(x) for x in (directory / "clients.jsonl").read_text().splitlines()]
    old = json.loads((reference / "clients.jsonl").read_text().splitlines()[0])
    assert len(rows) == 1 and rows[0] == old, "All R1 client records must exactly reproduce Step12"
    with (directory / "rounds.csv").open(newline="") as stream:
        round_rows = list(csv.DictReader(stream))
    with (reference / "rounds.csv").open(newline="") as stream:
        reference_round = next(csv.DictReader(stream))
    assert len(round_rows) == 1
    assert {k: v for k, v in round_rows[0].items() if k not in TIMING} == {
        k: v for k, v in reference_round.items() if k not in TIMING}, "R1 non-timing CSV mismatch"
    capture = directory / "embedding-r1.npz"
    meta = json.loads(capture.with_suffix(".json").read_text())
    assert sha256(capture.read_bytes()).hexdigest() == meta["npz_sha256"]
    with np.load(capture, allow_pickle=False) as arrays:
        assert set(arrays.files) == {"conv_raw", "head_raw", "client_ids", "rhos"}
        conv, head, ids, rhos = (arrays[k].copy() for k in ("conv_raw", "head_raw", "client_ids", "rhos"))
    ids = ids.tolist()
    assert ids == sorted(config["pruning_rates"], key=int) == meta["client_order"]
    assert conv.shape == (30, 224) and head.shape == (30, 2570)
    assert conv.dtype == head.dtype == np.float64 and np.isfinite(conv).all() and np.isfinite(head).all()
    assert rhos.tolist() == [config["pruning_rates"][i] for i in ids]
    for n, i in enumerate(ids):
        assert digest(conv[n], head[n]) == meta["input_sha256"][i] == old["clients"][i]["embedding_diagnostic"]["input_sha256"]
    conv_tensor, head_tensor = torch.from_numpy(conv), torch.from_numpy(head)
    centered_conv = conv_tensor.clone()
    for rho in RATES:
        indices = np.flatnonzero(rhos == rho).tolist()
        centered_conv[indices] -= conv_tensor[indices].mean(dim=0)
    centered_head = head_tensor - head_tensor.mean(dim=0)
    unit_conv, unit_head = normalize(centered_conv, dim=1), normalize(centered_head, dim=1)
    for n, i in enumerate(ids):
        stats = old["clients"][i]["embedding_diagnostic"]
        assert np.allclose([float(conv_tensor[n].norm()), float(head_tensor[n].norm())], stats["raw_l2"], rtol=1e-12, atol=1e-15)
        assert np.allclose([float(centered_conv[n].norm()), float(centered_head[n].norm())], stats["centered_l2"], rtol=1e-12, atol=1e-15)
        assert np.allclose([float(unit_conv[n].norm()), float(unit_head[n].norm())], stats["c_unit_l2"], rtol=1e-12, atol=1e-15)
    outputs = {}
    for conv_weight, head_weight in WEIGHTS:
        vectors = torch.cat((unit_conv * np.sqrt(conv_weight), unit_head * np.sqrt(head_weight)), dim=1).numpy()
        labels = cut_tree(linkage(vectors, method="ward"), n_clusters=3).ravel()
        key = f"{conv_weight:.2f}:{head_weight:.2f}"
        outputs[key] = clustering_metrics(config, ids, labels, rhos, scenario)
        outputs[key]["squared_distance_weights"] = [conv_weight, head_weight]
        outputs[key]["concatenation_multipliers"] = [float(np.sqrt(conv_weight)), float(np.sqrt(head_weight))]
        if conv_weight == 0.5:
            assert labels.tolist() == [old["clients"][i]["cluster"] for i in ids]
            if scenario == "feature-static":
                assert outputs[key]["matched_clients"] == 26
                assert abs(outputs[key]["adjusted_rand_index"] - 0.6240642687602702) < 1e-10
            else:
                assert outputs[key]["label_association"]["conditional_one_sided_p"] == 0.0719
    manifest = {name: sha256((directory / name).read_bytes()).hexdigest()
                for name in ("config.json", "clients.jsonl", "rounds.csv", "summary.json", "embedding-r1.npz", "embedding-r1.json")}
    return {"scenario": scenario, "input_manifest_sha256": manifest,
            "same_raw_input_hashes_vs_step12": 30, "same_all_client_json_fields_vs_step12": 30,
            "same_all_non_timing_round_fields_vs_step12": True,
            "same_baseline_C_cluster_assignments": 30,
            "offline_weights_require_extra_training": False,
            "branch_dimensions": [224, 2570], "variants": outputs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    args = parser.parse_args()
    results = {scenario: load_and_audit(args.results, args.reference, scenario) for scenario in SCENARIOS}
    both = {key: bool(results["feature-static"]["variants"][key]["feature_gate"]
                      and results["label-static"]["variants"][key]["label_gate"])
            for key in results["feature-static"]["variants"]}
    output = {"definition": "sqrt(w_conv)*unit(rho-centered conv prefix), sqrt(w_head)*unit(global-centered full OT head)",
              "weight_semantics": "contribution to squared Euclidean distance used by Ward; not raw concatenation coefficients",
              "branch_weights_tested": [list(w) for w in WEIGHTS],
              "extra_training": "two unchanged one-round replays, because previous logs stored only hashes/norms and no recoverable raw branch vectors",
              "evaluation_labels_used_only_after_clustering": True, "scenarios": results,
              "simultaneous_feature_and_label_gate": both,
              "feature_gate": "matched >=25/30 and ARI >0.55", "label_gate": "conditional p <0.001",
              "limitations": "exploratory same-seed clustering diagnostic; passing gates is not evidence of 40-round accuracy or drift gains"}
    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / "comparison.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    summary = []
    for key in both:
        f = results["feature-static"]["variants"][key]
        l = results["label-static"]["variants"][key]
        summary.append({"conv_head_distance_weights": key, "feature_matched": f["matched_clients"],
                        "feature_ari": f["adjusted_rand_index"],
                        "feature_rho_coverage": "/".join(map(str, f["rho_coverage_by_cluster"])),
                        "label_p": l["label_association"]["conditional_one_sided_p"],
                        "label_rho_coverage": "/".join(map(str, l["rho_coverage_by_cluster"])),
                        "both_gates": both[key]})
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
    writer.writeheader(); writer.writerows(summary)
    (args.results / "summary.csv").write_text(stream.getvalue())
    lines = ["# Step14 R1 嵌入权重诊断", "两场景分别精确重放1轮以补存原始向量，之后三种权重均在同一快照离线计算；未新增长训练。",
             "权重表示Ward平方欧氏距离贡献，拼接乘数为√w；直接乘0.35/0.65会产生不同的平方距离权重，未混用两种定义。",
             "| conv1:head 距离权重 | Feature 匹配 | ARI | Feature ρ覆盖 | Label条件p | Label ρ覆盖 | 双门槛 |",
             "|---|---:|---:|---|---:|---|---|"]
    for row in summary:
        lines.append(f"| {row['conv_head_distance_weights']} | {row['feature_matched']}/30 | {row['feature_ari']:.4f} | {row['feature_rho_coverage']} | {row['label_p']:.4f} | {row['label_rho_coverage']} | {row['both_gates']} |")
    lines += ["每场景30个原始更新hash、全部客户端R1日志和基准C聚类均与Step12一致。完整3×3域列联表、3×4剪枝率列联表、条件置换统计量与文件SHA见comparison.json。",
              "条件p采用剪枝率组内9999次置换，seed=42；标签直方图和域标签仅用于事后评估，不输入训练或聚类。该诊断属于同种子探索，不能代替40轮准确率或漂移验证。"]
    (args.results / "diagnostic.md").write_text("\n\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
