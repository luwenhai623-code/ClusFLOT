"""Render the audited Step 11 diagnostic; run from the repository root."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
audit = json.loads((ROOT / "diagnostic.json").read_text())
lines = [
    "# Step 11：GroupNorm 主干健康度与 A/B/C 嵌入诊断",
    "",
    "**两场景均完成且止于 5 轮。GroupNorm 提高了 R5 准确率，窄模型未出现梯度幅度严重衰减；但旋转域聚类仍未达标，不能据此确定最终聚类方案。标签偏斜场景只有 C 同时满足条件 p < 0.001 和三个簇覆盖全部四档剪枝率。**",
    "",
    "四层 Conv2d 后、ReLU 前均加入 GroupNorm(1, C, affine=False)，eps=1e-5。未启用 Local BN、Step 10 的 bias-only 或 RMS 缩放。Conv/Linear 初始参数及哈希与此前相同，参数总数仍为 390,986；归一化改变了前向计算，不能用相同参数哈希声称架构相同。",
    "",
    "两场景沿用 seed=42、N=30、剪枝率 0/0.25/0.5/0.75、相同数据划分、SGD lr=0.01/momentum=0.9/weight_decay=5e-4、local_epochs=3、batch_size=128、SAR=0.01、alpha=0.7。运行于 RTX 5060 Ti 8GB，PyTorch 2.9.1+cu128，训练精度沿用 BF16 autocast + FP32 参数。",
    "",
    "全部五轮为固定前缀、全客户端共享聚合预热。R1/R5 从同批上传和实际下发锚点提取更新，对每客户端仅求解一套诊断 OT 并共享给三种表征。R5 预先指定 C 用于结束时分簇，没有根据测试结果选择方案。R5 Pre/Post 均在分簇应用前测量，所以它们不是三个方案分别训练的准确率。",
    "",
    "## R5 准确率",
    "",
    "| 场景 | Step10 无归一化 Post | GN Pre | GN Post | Post 相对 Step10 | GN Post−Pre |",
    "| --- | ---: | ---: | ---: | ---: | ---: |",
]
for scenario, data in audit["scenarios"].items():
    acc = data["macro_accuracy_vs_step10_before_partition_application"]["5"]
    before, after = acc["step10_no_normalization"], acc["groupnorm"]
    lines.append(f"| {scenario} | {100*before['post']:.4f}% | {100*after['pre']:.4f}% | {100*after['post']:.4f}% | {acc['groupnorm_minus_step10_pp']['post']:+.4f} pp | {100*(after['post']-after['pre']):+.4f} pp |")
lines += [
    "",
    "## 真实梯度与参数更新分开报告",
    "",
    "梯度记录统一取 conv1 前 8 个输出通道的 weight+bias（224 个参数），在 backward 后、optimizer.step 前取 L2 范数。首步模型等于下发锚点，SAR 梯度为零，因此首步是 CE 等价梯度。后续为 CE+SAR 梯度范数，按优化步骤等权平均；不包含优化器随后施加的 momentum/weight decay。该均值不是平均梯度向量的范数。各剪枝率组内再按客户端等权平均，不同客户端使用其自身数据，并非同数据配对宽度实验。",
    "",
    "| 场景 | rho | 首步 CE 等价梯度范数 | 各步总损失梯度范数均值 | 原始单轮参数更新范数均值 |",
    "| --- | ---: | ---: | ---: | ---: |",
]
for scenario, data in audit["scenarios"].items():
    health = data["diagnostic_rounds"]["5"]["gradient_and_update_health"]
    for rho, group in health["groups"].items():
        first = group["first_step_CE_common_conv1_gradient_norm"]["mean"]
        steps = group["step_mean_total_loss_common_conv1_gradient_norm"]["mean"]
        delta = group["raw_common_conv1_parameter_update_norm"]["mean"]
        lines.append(f"| {scenario} | {rho} | {first:.6f} | {steps:.6f} | {delta:.6f} |")
lines += ["", "宽/窄比均定义为 rho=0 除以 rho=0.75：", "",
          "| 场景 | R1 首步梯度比 | R5 首步梯度比 | R5 各步梯度均值比 | R5 原始更新均值比 |",
          "| --- | ---: | ---: | ---: | ---: |"]
for scenario, data in audit["scenarios"].items():
    def ratios(n):
        return data["diagnostic_rounds"][str(n)]["gradient_and_update_health"]["fullwidth_to_rho075"]
    r1, r5 = ratios(1), ratios(5)
    vals = [r1["first_step_CE_common_conv1_gradient_norm"]["mean"], r5["first_step_CE_common_conv1_gradient_norm"]["mean"], r5["step_mean_total_loss_common_conv1_gradient_norm"]["mean"], r5["raw_common_conv1_parameter_update_norm"]["mean"]]
    lines.append(f"| {scenario} | " + " | ".join(f"{x:.6f}×" for x in vals) + " |")
lines += [
    "",
    "此前 feature 的 49.0164 是 RMS_all/RMS_rho=0.75 缩放因子，不是全宽/窄模型梯度比。此前没有记录真实反传梯度，不能声称实测梯度从 49× 降到上述数值。可同口径对照的参数更新统计是：feature 中按 rho 居中后的全宽/窄更新 RMS 比，从 Step10 的 88.1536 变为本次 0.3734；它仍不是梯度范数。",
    "",
    "## 同一快照的 A/B/C 聚类",
    "",
    "A：完整 classifier.weight+bias 的 Sparse OT 对齐单轮更新（2570 维），不做 rho 中心化或 L2。上传模型与下发锚点复用同一映射，相减后未观测权重位置为零。",
    "",
    "B：conv1 原始公共前缀更新（224 维），按 rho 组减均值，不再做 L2。",
    "",
    "C：B 做逐客户端 L2，再与减全局均值并做逐客户端 L2 的完整 classifier 更新拼接（2794 维）。三者都采用欧氏 Ward。每客户端记录共同原始输入 SHA-256；原始训练模型快照未另行序列化，原始日志保存候选分配、范数和输入摘要。",
    "",
    "| 场景 | 时刻 | 方案 | 簇大小 | 旋转匹配 / 标签条件 p | ARI | 三簇均覆盖四档 rho |",
    "| --- | --- | --- | --- | --- | ---: | --- |",
]
csv_rows = []
for scenario, data in audit["scenarios"].items():
    for n in (1, 5):
        for mode, item in data["diagnostic_rounds"][str(n)]["candidates"].items():
            pruning = item["cluster_pruning_contingency"]
            covered = pruning["every_r1_cluster_represents_all_four_rho"]
            size = "/".join(map(str, pruning["sizes"]))
            row = {"scenario": scenario, "round": n, "embedding": mode, "cluster_sizes": size,
                   "all_rho_covered": covered, "matched_clients": "", "rotation_ari": "", "conditional_p": ""}
            if scenario == "feature-static":
                rotation = item["rotation"]
                match = rotation["hungarian_matched_clients"]
                ari = rotation["adjusted_rand_index"]
                score, ari_text = f"{match}/30 ({100*match/30:.2f}%)", f"{ari:.6f}"
                row.update(matched_clients=match, rotation_ari=ari)
            else:
                p = item["label_association"]["conditional_one_sided_p"]
                score, ari_text = f"p={p:.4f}", "—"
                row["conditional_p"] = p
            lines.append(f"| {scenario} | R{n} | {mode} | {size} | {score} | {ari_text} | {'是' if covered else '否'} |")
            csv_rows.append(row)
lines += ["", "R5 列联表（行按簇 0/1/2；旋转域列为 0°/90°/180°，rho 列为 0/0.25/0.5/0.75）：", "",
          "| 场景 | 方案 | 旋转域列联表 | rho 列联表 |", "| --- | --- | --- | --- |"]
for scenario, data in audit["scenarios"].items():
    for mode, item in data["diagnostic_rounds"]["5"]["candidates"].items():
        rotation = item.get("rotation", {}).get("cluster_by_rotation_counts", "不适用")
        rho = item["cluster_pruning_contingency"]["rho_counts"]
        lines.append(f"| {scenario} | {mode} | `{rotation}` | `{rho}` |")
lines += [
    "",
    "Feature R5 的 B/C 大体分出了 90° 域，但 0° 与 180° 大量合并。C 在 R1 已达 26/30、ARI=0.624064，却在 R5 降至 20/30、ARI=0.490408；本次结果不支持“固定预热到 R5 必然提高旋转域聚类”。Label R5 的 C 为 14/10/6，条件 p=0.0005，四档 rho 全覆盖；A/B 未满足标签关联门槛。",
    "",
    "## 分支能量与解释边界",
    "",
    "| 场景 | 时刻 | 居中后的原始 conv1 能量占比 | 居中后的原始 classifier 能量占比 | C 逐分支 L2 后 |",
    "| --- | --- | ---: | ---: | --- |",
]
for scenario, data in audit["scenarios"].items():
    for n in (1, 5):
        e = data["diagnostic_rounds"][str(n)]["embedding_branch_energy"]
        a, b = e["centered_raw"]["energy_fractions"]
        lines.append(f"| {scenario} | R{n} | {100*a:.4f}% | {100*b:.4f}% | 50% / 50% |")
lines += [
    "",
    "能量占比不能直接解释为有效语义信号占比。GroupNorm 对同宽度通道置换是等变的；改变宽度仍会改变归一化统计、梯度与预测。它不消除 Sparse OT 分类头的零填充，也不保证任何嵌入与 rho 独立。本次 A 仍存在明显宽度关联，不能把主干尺度改善推导为全部问题已解决。",
    "",
    "标签检验使用训练类频的平方 Hellinger 簇间−簇内平均距离，按 rho 分层置换簇标签 9,999 次、seed=42、一侧加一校正。旋转真值和标签频数仅用于事后评估，不输入聚类。p 为该诊断的条件置换值，不能代替多种子性能验证；三个候选均公开报告，没有择优隐藏结果。",
    "",
    "## 完整性与复现",
    "",
    "45 项测试通过，覆盖 GN 的无状态/无参数、宽度重建、置换等变、五种方法的小规模兼容路径、A/B/C 数值、以及梯度监测不改变参数更新。归档的准确源码与测试快照也单独验证。完整 CIFAR 实验仅运行 ClusFLOT 两场景，不能将兼容测试称为五方法性能比较。",
    "",
    "两场景共 300 条客户端轮记录已核验，数据划分、初始 Conv/Linear 参数、预算和优化器与 Step10 对齐。每场景 EMD 为 120/0/0/0/240：R1/R5 各 120 次共享诊断求解，另有 R5 的 120 次后续下发缓存初始化。预热时暂停漂移检测，因此零触发不计为漂移检测准确率。日志的 FLOPs 仍只计 Conv/Linear，不包括新增 GroupNorm，不能据此声称完整训练开销未增加。",
    "",
    "原始日志见 `feature-static/clusflot/seed-42/` 和 `label-static/clusflot/seed-42/`。`diagnostic.json` 保存完整审计，`clustering.csv` 保存 R1/R5 汇总，`raw-log-sha256.json` 校验八个原始文件；`reproducibility/` 包含源码快照、Step10 差异、执行命令、原始控制台输出、测试和审计脚本。未追加 40 轮或调参训练。",
    "",
]
(ROOT / "diagnostic.md").write_text("\n".join(lines), encoding="utf-8")
with (ROOT / "clustering.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
    writer.writeheader()
    writer.writerows(csv_rows)
hashes = {}
for scenario in audit["scenarios"]:
    for name in ("config.json", "rounds.csv", "clients.jsonl", "summary.json"):
        path = ROOT / scenario / "clusflot" / "seed-42" / name
        hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
(ROOT / "raw-log-sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")
print("Rendered diagnostic.md, clustering.csv, and hashes for eight original files")
