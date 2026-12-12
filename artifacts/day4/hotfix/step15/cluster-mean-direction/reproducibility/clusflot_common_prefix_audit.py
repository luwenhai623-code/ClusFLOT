"""Audit the two one-round Common-Prefix Dual-End CIFAR-10 diagnostics."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import runpy
from collections import Counter
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np


SHARED = runpy.run_path(str(Path(__file__).with_name("clusflot_sparse_validation_audit.py")))
ROOT = Path("artifacts/day4/hotfix/step7/common-prefix")
BASE = Path("artifacts/day4/hotfix/step6/sparse-validation")
SCENARIOS = ("feature-static", "label-static")
SETTINGS = {
    "warmup_embedding": "normalized_raw_common_prefix_conv1_classifier",
    "warmup_initialization": "prefix_slice",
}
N_PERMUTATIONS = 9999
P_GATE = 0.001


def verify(new, old, scenario):
    cfg = new[0]
    earlier = old[0]
    stored = dict(earlier["method_settings"])
    expected_warmup = dict(stored, **SETTINGS)
    reference = dict(earlier, rounds=1, method_settings=expected_warmup)
    assert cfg == reference, (
        scenario, {k: (reference.get(k), cfg.get(k)) for k in cfg.keys() | reference.keys()
                   if cfg.get(k) != reference.get(k)},
    )
    assert stored["warmup_embedding"] == "normalized_aligned_classifier"
    assert cfg["method_settings"]["warmup_linkage"] == "ward"
    assert earlier["method_settings"].get("warmup_initialization") is None
    assert len(new[1]) == len(new[2]) == 1 and len(new[2][0]["clients"]) == 30
    # The shared integrity verifier checks unchanged math and mask accounting;
    # the exact new warm-up configuration was checked independently above.
    base_integrity_config = dict(cfg, method_settings=stored)
    events = SHARED["examine"]((base_integrity_config, *new[1:]), scenario, "clusflot", 1)
    assert events["all_client_rounds"] == 30 and events["threshold_available_opportunities"] == 0
    return events


def pruning_report(people):
    result = SHARED["cluster_mix"](people)
    sizes = result["sizes"]
    counts = result["rho_counts"]
    result["every_r1_cluster_represents_all_four_rho"] = len(sizes) == 3 and all(
        all(n > 0 for n in row) for row in counts
    )
    # Compare two partitions on the same clients with different numbers of categories.
    pair_total = math.comb(sum(sizes), 2)
    cluster_pairs = sum(math.comb(n, 2) for n in sizes)
    rho_pairs = sum(math.comb(sum(col), 2) for col in zip(*counts))
    coincident_pairs = sum(math.comb(n, 2) for row in counts for n in row)
    chance = cluster_pairs * rho_pairs / pair_total
    bound = (cluster_pairs + rho_pairs) / 2
    result["adjusted_rand_index_cluster_vs_rho"] = (coincident_pairs - chance) / (bound - chance) if bound != chance else 1.0
    return result


def label_association(cfg, people):
    ids = sorted(people, key=int)
    cluster = np.array([people[i]["cluster"] for i in ids])
    rho = np.array([people[i]["rho"] for i in ids])
    counts = np.array([cfg["partition"]["class_counts_by_client"]["train"][i] for i in ids], dtype=float)
    normalized = counts / counts.sum(axis=1, keepdims=True)
    roots = np.sqrt(normalized)
    i, j = np.triu_indices(len(ids), 1)
    distances = 0.5 * ((roots[i] - roots[j]) ** 2).sum(axis=1)

    def split_means(assigned):
        shared = assigned[i] == assigned[j]
        assert shared.any() and (~shared).any()
        return float(distances[shared].mean()), float(distances[~shared].mean())

    inside, outside = split_means(cluster)
    observed = outside - inside
    rng = np.random.default_rng(42)
    strata = [np.flatnonzero(rho == r) for r in SHARED["RATES"]]
    unique_assignments = 1
    for stratum in strata:
        remaining = len(stratum)
        for n in Counter(cluster[stratum]).values():
            unique_assignments *= math.comb(remaining, n)
            remaining -= n
    exceedances = 0
    null = []
    for _ in range(N_PERMUTATIONS):
        permuted = cluster.copy()
        for stratum in strata:
            permuted[stratum] = rng.permutation(cluster[stratum])
        same, other = split_means(permuted)
        separation = other - same
        null.append(separation)
        exceedances += separation >= observed - 1e-12
    p_value = (1 + exceedances) / (N_PERMUTATIONS + 1)
    n_within = sum(math.comb(n, 2) for n in Counter(cluster).values())
    return {
        "distance": "squared Hellinger on per-client normalized training label frequencies",
        "within_cluster_mean": inside, "between_cluster_mean": outside,
        "between_minus_within": observed,
        "within_cluster_pairs": n_within, "between_cluster_pairs": len(distances) - n_within,
        "conditional_null_mean": mean(null), "above_conditional_null": observed - mean(null),
        "conditional_permutations": N_PERMUTATIONS, "null_as_or_more_extreme": exceedances,
        "conditional_one_sided_p": p_value, "permutation_seed": 42,
        "conditional_permutation_space": unique_assignments,
        "null": "permute cluster labels within pruning-rate strata, preserving cluster-by-rho contingency",
    }


def describe_feature(new, earlier):
    result = SHARED["feature_r1"](new)
    reference = SHARED["feature_r1"](earlier)
    table = result["cluster_by_rotation_counts"]
    modes = [[90 * j for j, count in enumerate(row) if count == max(row)] for row in table]
    result.update({
        "pruning_contingency": pruning_report(new[2][0]["clients"]),
        "modal_rotations_by_cluster": {str(k): v for k, v in zip(result["cluster_ids"], modes, strict=True)},
        "three_distinct_unique_modal_rotations": len(modes) == 3 and all(len(x) == 1 for x in modes)
        and len({x[0] for x in modes}) == 3,
        "step6_heading_alignment_reference": reference,
        "matched_client_change_vs_step6": result["hungarian_matched_clients"] - reference["hungarian_matched_clients"],
        "rotation_ari_change_vs_step6": result["adjusted_rand_index"] - reference["adjusted_rand_index"],
        "gates": {"every_r1_cluster_represents_all_four_rho": pruning_report(new[2][0]["clients"])["every_r1_cluster_represents_all_four_rho"],
                  "rotation_numeric_threshold_was_specified": False},
    })
    return result


def describe_label(new, earlier):
    people = new[2][0]["clients"]
    current = label_association(new[0], people)
    pruning = pruning_report(people)
    old_pruning = pruning_report(earlier[2][0]["clients"])
    old_association = label_association(earlier[0], earlier[2][0]["clients"])
    gate_rho = pruning["every_r1_cluster_represents_all_four_rho"]
    gate_p = current["conditional_one_sided_p"] < P_GATE
    return {
        "pruning_contingency": pruning, "label_association": current, "p_threshold_strict": P_GATE,
        "step6_classifier_only_reference": {"pruning_contingency": old_pruning, "label_association": old_association},
        "gates": {"every_r1_cluster_represents_all_four_rho": gate_rho, "conditional_p_below_0_001": gate_p,
                  "both_label_gates_pass": gate_rho and gate_p},
    }


def markdown(data):
    feature = data["feature_static"]
    label = data["label_static"]
    lprune = label["pruning_contingency"]
    fprune = feature["pruning_contingency"]
    lh = label["label_association"]
    def sizes(obj):
        return "/".join(map(str, obj["sizes"]))
    def status(check):
        return "通过" if check else "未通过"
    def table(rows, ids, headers):
        lines = ["| 簇 | " + " | ".join(headers) + " |", "| ---: | " + " | ".join(["---:"] * len(headers)) + " |"]
        lines.extend(f"| {label_id} | " + " | ".join(map(str, row)) + " |" for label_id, row in zip(ids, rows, strict=True))
        return "\n".join(lines)
    rotation_table = table(feature["cluster_by_rotation_counts"], feature["cluster_ids"], ["0°", "90°", "180°"])
    feature_rho_table = table(fprune["rho_counts"], fprune["cluster_ids"], ["0", "0.25", "0.50", "0.75"])
    label_rho_table = table(lprune["rho_counts"], lprune["cluster_ids"], ["0", "0.25", "0.50", "0.75"])
    return f"""# Common-Prefix Dual-End 首轮聚类核验

在 CIFAR-10 的 feature-static 和 label-static 场景各执行 1 轮，分别核对 30 条客户端记录。沿用 Step 6 的数据划分、无 BN、SGD、SAR 与 Sparse OTA。首轮从 L1 通道选择改为前缀切片，并用首卷积层和分类头的公共前缀原始更新，各自 L2 归一化后拼接做 Ward 聚类。此实验同时检验两处改动。

## Feature-static

第 1 轮后，三个簇的规模为 **{sizes(fprune)}**。旋转域最优匹配为 **{feature["hungarian_matched_clients"]}/30（{feature["hungarian_matching_accuracy"]:.2%}）**，ARI 为 **{feature["adjusted_rand_index"]:.4f}**。Step 6 的 classifier-only 首轮参照为 {feature["step6_heading_alignment_reference"]["hungarian_matched_clients"]}/30，ARI 为 {feature["step6_heading_alignment_reference"]["adjusted_rand_index"]:.4f}。各簇覆盖全部四档剪枝率的要求**{status(fprune["every_r1_cluster_represents_all_four_rho"])}**。

### 簇与旋转域

{rotation_table}

### 簇与剪枝率

{feature_rho_table}

## Label-static

第 1 轮后，三个簇的规模为 **{sizes(lprune)}**。各簇覆盖全部四档剪枝率的要求**{status(lprune["every_r1_cluster_represents_all_four_rho"])}**。

{label_rho_table}

训练标签直方图的簇内、簇间平均平方 Hellinger 距离分别为 **{lh["within_cluster_mean"]:.6f}**、**{lh["between_cluster_mean"]:.6f}**，分离度为 **{lh["between_minus_within"]:+.6f}**。在每个剪枝率内做 {lh["conditional_permutations"]:,} 次置换的一侧 **p = {lh["conditional_one_sided_p"]:.4f}**，p < 0.001 的门槛**{status(label["gates"]["conditional_p_below_0_001"])}**。标签两项门槛总体**{status(label["gates"]["both_label_gates_pass"])}**。

这些结果描述 seed 42 的固定划分。该置换检验衡量标签分布关联，并保持观测到的簇与剪枝率列联表固定。
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT)
    parser.add_argument("--baseline", type=Path, default=BASE)
    parser.add_argument("--source-zip", type=Path)
    parser.add_argument("--write", action="store_true", help="Write diagnostic.json and diagnostic.md under --results")
    opts = parser.parse_args()
    output = {
        "dataset": "CIFAR-10", "seed": 42, "verification": {"scenarios": 2, "new_rounds": 2, "new_client_logs": 60,
                                                           "non_warmup_config_matches_corresponding_step6": True},
        "intervention": {"old_initialization": "layerwise L1-selected channels", "new_initialization": "prefix slice",
                         "old_embedding": "normalized aligned classifier update",
                         "new_embedding": "individually normalized raw common-prefix conv1 and classifier updates concatenated",
                         "linkage": "Ward"},
    }
    factory = {"feature-static": describe_feature, "label-static": describe_label}
    for scenario in SCENARIOS:
        new = SHARED["read"](opts.results, scenario, "clusflot")
        old = SHARED["read"](opts.baseline, scenario, "clusflot")
        events = verify(new, old, scenario)
        cfg, rows, _, _ = new
        result = factory[scenario](new, old)
        result.update({"split_sha256": cfg["split_sha256"], "r1_macro_pre": float(rows[0]["macro_accuracy_pre"]),
                       "r1_macro_post": float(rows[0]["macro_accuracy"]), "redispatch_events": events,
                       "method_settings": cfg["method_settings"]})
        output[scenario.replace("-", "_")] = result
    if opts.source_zip is not None:
        with ZipFile(opts.source_zip) as archive:
            assert archive.testzip() is None
            source = archive.read("clusflot/core/server.py").decode()
            assert "_common_prefix_update(" in source
        output["source_sha256"] = hashlib.sha256(opts.source_zip.read_bytes()).hexdigest()
    as_json = json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if opts.write:
        (opts.results / "diagnostic.json").write_text(as_json)
        (opts.results / "diagnostic.md").write_text(markdown(output))
    print(as_json, end="")


if __name__ == "__main__":
    main()
