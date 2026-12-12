"""Render a descriptive Step13 report from independently audited outputs."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def pct(x):
    return f"{100 * x:.2f}%"


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join(["---"] * len(headers)) + " |",
                      *["| " + " | ".join(map(str, row)) + " |" for row in rows]])


def main():
    data = json.loads((ROOT / "comparison.json").read_text())
    integrity = json.loads((ROOT / "integrity.json").read_text())
    assert integrity["all_three_new_cells_passed"]
    assert integrity["verified_new_client_rows"] == 3600
    drift, label = data["feature_drift"], data["label_static"]
    dm = drift["detection_and_migration"]
    summary = dm["summary"]
    report = ["# Step 13：GroupNorm 漂移对照与 classifier-only 消融",
        "本次只新增三组 seed=42、40 轮实验。所有准确率均为客户端等权宏平均，固定报告 R40；未选择最佳轮次或补调参数。",
        "feature-drift 的 ClusFLOT 全体 Post 为43.93%，高于HeteroFL的40.23%；漂移9人分别为37.94%和37.40%。首轮检出6/9，但需迁移者正确到达仅4/7。label-static 的 classifier-only 为74.01%，较原C提高1.88个百分点，仍比HeteroFL低0.18个百分点；重新计算的R1条件p为0.0001。",
        "## 配置与公平性",
        "沿用 Step12：30 客户端、四档剪枝率、GroupNorm(1,C,affine=False)、SGD lr=0.01 / momentum=0.9 / weight_decay=0.0005、local_epochs=3、batch_size=128。ClusFLOT 使用 Sparse OTA、α=0.7、SAR λ=0.01。feature-drift 保持 R1 Embedding C，R20 后将预先选定的 9 名客户端切换到相邻旋转域。",
        "classifier-only 仅删除 C 的 conv1 分支，保留完全相同的 full OT classifier weight+bias 更新、全局中心化及逐客户端 L2 归一化（2570维）。它不是 Step11 未中心化的 A 分支。两组 R1 原始更新及训练结果相同，只有聚类输入与后续簇训练不同。",
        "## Feature-drift：固定轮次准确率"]
    rows = []
    for method in ("clusflot", "heterofl"):
        for group, name in (("all", "全体30人"), ("drift", "漂移9人"), ("control", "对照21人")):
            points = drift["fixed_cohort_recovery"][method]["groups"][group]["checkpoints"]
            rows.append([method, name, pct(points["20"]["macro_post"]),
                         pct(points["21"]["macro_pre"]), pct(points["21"]["macro_post"]),
                         pct(points["40"]["macro_pre"]), pct(points["40"]["macro_post"])])
    report.append(table(["方法", "固定人群", "R20 Post", "R21 Pre", "R21 Post", "R40 Pre", "R40 Post"], rows))
    margins = drift["clusflot_minus_heterofl"]
    report.append(f"R40 ClusFLOT−HeteroFL：全体 Post {margins['all']['40']['post_pp']:+.2f} pp；漂移组 Post {margins['drift']['40']['post_pp']:+.2f} pp；对照组 Post {margins['control']['40']['post_pp']:+.2f} pp。")
    rows = []
    for method in ("clusflot", "heterofl"):
        g = drift["fixed_cohort_recovery"][method]["groups"]["drift"]
        rows.append([method, f"{g['r20post_to_r21pre_drop_pp']:.2f} pp",
                     f"{g['matched_static_r21pre_minus_drift_r21pre_pp']:.2f} pp",
                     g["first_post_round_at_or_above_r20post"], f"{g['r40post_minus_r20post_pp']:+.2f} pp"])
    report.append(table(["方法", "R20 Post→R21 Pre 跌落", "同模型 R21 静态→漂移 Pre 跌落", "首次单轮 Post 达到自身 R20 Post", "R40 Post−R20 Post"], rows))
    report.append("跨轮跌落同时包含聚合/下发变化与域切换；同模型 R21 静态→漂移 Pre 指标以 Step12 同方法静态 R21 Pre 为参照，隔离了测试域切换。两方法前20轮的全部客户端非计时输出均逐字段复现 Step12。R21 Post 在服务端迁移之前测量，R21 的迁移只能影响 R22 起的下发，不能用 R21 本地涨幅证明迁移收益。首次单轮达到不代表持续恢复。")
    report.append(f"漂移组的 ClusFLOT Post 优势从 R20 的 {margins['drift']['20']['post_pp']:+.2f} pp 缩至 R40 的 {margins['drift']['40']['post_pp']:+.2f} pp；这组结果不支持‘漂移恢复大幅领先’的表述。")
    report += ["## 检测、迁移与误报",
        f"R21 检出 {summary['r21_detected_all9']}/9；实际换簇 {summary['r21_migration_events_all9']} 次，其中正确迁入目标 {summary['r21_correct_migration_events']} 次。按 R20 冻结簇语义，真正需要换簇的客户端有 {summary['eligible_needs_cluster_change']} 人，R21 正确到达 {summary['r21_target_reached_eligible']}/{summary['eligible_needs_cluster_change']}；R40 在目标簇仍为 {summary['r40_target_reached_all9_frozen_semantics']}/9。",
        "9人中客户端7、27在切换前已位于新域目标簇，不能计为迁移成功；它们在 R21 反而被移出目标。6名检出者均在R21检出，截至R40无新增漂移客户端被检出；客户端2、22、29始终未检出。R20误报使29在R21处于冷却期；2和22在R21有检测资格但未越阈值。这些现象已保留在原始日志中。"]
    rows = []
    for key, name in (("static_pre20_all_clients_false_alarms", "R1–20 全体静态"),
                      ("post_switch_control_false_alarms", "R21–40 未漂移对照"),
                      ("full40_control_false_alarms", "R1–40 未漂移对照")):
        x = dm[key]
        rows.append([name, f"{x['trigger_events']}/{x['client_rounds']}", pct(x["trigger_rate_per_client_round"]),
                     f"{x['trigger_events']}/{x['eligible_opportunities']}", pct(x["trigger_rate_per_eligible_opportunity"]), x["migration_events"]])
    report.append(table(["时段/人群", "误报/客户端轮次", "比例", "误报/可检测轮次", "比例", "换簇数"], rows))
    report.append("HeteroFL 无漂移检测器，其检测误报率记为不适用。目标簇由 R20 唯一最优匹配冻结；R40 的簇内容可能变化，因此固定目标到达率不是重新估计的 R40 语义准确率，也不能单独证明迁移导致了恢复。")
    report.append("## Label-static：classifier-only 单因素消融")
    rows = []
    for method in ("classifier_only", "step12_C", "step12_heterofl"):
        m = label["methods"][method]
        p = label["r1_conditioned_label_association"].get(method)
        rows.append([method, pct(m["r40_overall"]["macro_pre"]), pct(m["r40_overall"]["macro_post"]),
                     f"{p['label_association']['conditional_one_sided_p']:.4f}" if p else "N/A",
                     f"{m['r40_overall']['train_ce']:.4f}", f"{m['r40_overall']['train_sar']:.6f}",
                     m["detector"]["trigger_events"] if method != "step12_heterofl" else "N/A",
                     m["detector"]["migration_events"] if method != "step12_heterofl" else "N/A"])
    report.append(table(["配置", "R40 Pre", "R40 Post", "R1 条件p", "CE", "SAR", "40轮触发", "40轮换簇"], rows))
    report.append("条件置换检验使用固定训练标签直方图，仅在实验后评估（不进入聚类）；在剪枝率组内置换9,999次，seed=42。该p值用于聚类关联诊断，不是准确率显著性检验。完整统计量、p值和剪枝率列联表见 comparison.json 的 r1_conditioned_label_association。")
    report.append("classifier-only 的 R1 簇规模为10/15/5；按ρ=0/0.25/0.50/0.75的簇内人数为[5,3,1,1] / [3,3,5,4] / [0,2,1,2]。各簇均混合多档剪枝率，第三簇缺ρ=0；显著条件p不等同于每簇覆盖全部四档。")
    report.append("本次分类头替换追回了1.88个百分点，四档剪枝率Post均提高，但未超过74.20%的HeteroFL参考；同时静态触发由1/1200增至6/1200，换簇由1次增至2次。这既不支持‘纯分类头也停在72–73%’，也不能证明全部差距均由分簇噪声造成；不能直接将剩余差距唯一归因于分簇切碎主干数据。K=1或共享主干等受控消融才可进一步检验该解释。")
    report.append("## R40 按剪枝率结果")
    rows = []
    for scenario, methods in (("feature-drift", drift["methods"]), ("label-static", label["methods"])):
        for method, metrics in methods.items():
            for rho, x in metrics["r40_by_rho"].items():
                rows.append([scenario, method, rho, pct(x["macro_pre"]), pct(x["macro_post"])])
    report.append(table(["场景", "方法", "ρ", "Pre", "Post"], rows))
    report += ["## 复现与完整性",
        "52/52 CPU测试通过；新实验120轮、3,600条客户端记录全部核验，Step12四组参考的4,800条记录重新审计。每组数据划分、初始化、优化器、训练步数、通信/参数预算、EMD计数、检测阈值与重置逻辑均核验。",
        f"源码归档 SHA-256：`{integrity['source']['archive_sha256']}`。所有训练 START 使用同一哈希；原始结果ZIP和12个原始文件分别进行SHA-256校验。",
        "[完整指标](comparison.json) · [完整性审计](integrity.json) · [汇总CSV](summary.csv) · [分剪枝率CSV](rho.csv) · [漂移客户端详情](migration-clients.csv) · [逐轮检测](detection.csv) · [复现说明](reproducibility/README.md)",
        "逐客户端原始日志：[漂移ClusFLOT](feature-drift/clusflot/seed-42/clients.jsonl)、[漂移HeteroFL](feature-drift/heterofl/seed-42/clients.jsonl)、[label classifier-only](label-static/clusflot/seed-42/clients.jsonl)。各目录同时包含config.json、rounds.csv、summary.json；worker原始ZIP保存在reproducibility/result-archives。",
        "本次未运行FedRolex、MSCFL或SubFLOT新基线，未开展额外调参。单种子描述性差异不等于统计显著性，不能宣称全部场景或漂移机制已全面过关。"]
    (ROOT / "report.md").write_text("\n\n".join(report) + "\n")
    print(ROOT / "report.md")


if __name__ == "__main__":
    main()
