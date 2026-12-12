"""Render verified Step15 results without assuming the proposed mechanism works."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def pct(value):
    return "N/A" if value is None else f"{100*value:.2f}%"


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"]*len(headers)) + " |",
        *["| " + " | ".join(map(str,row)) + " |" for row in rows]])


def main():
    data=json.loads((ROOT/"comparison.json").read_text())
    integrity=json.loads((ROOT/"integrity.json").read_text())
    assert integrity["all_passed"]
    metrics=data["methods"]
    cohort=data["fixed_cohorts"]
    migration=data["detection_and_migration"]
    new=migration["cluster_mean"]["summary"]
    group40=cohort["cluster_mean"]["drift"]["checkpoints"]["40"]
    all40=cohort["cluster_mean"]["all"]["checkpoints"]["40"]
    delta14=data["cluster_mean_minus_reference"]["step14_active"]
    lines=["# Step15：以当前簇均值为方向参考点的单因素验证",
        "完成一组新的seed=42、40轮feature-drift实验。准确率为客户端等权宏平均；固定报告R40，未选择最佳轮次，未修改检测阈值或其他超参。",
        f"新方案R21检出{new['r21_detected_all9']}/9；按本次R20冻结的簇语义，需换簇者正确到达{new['r21_target_reached_eligible']}/{new['eligible_needs_cluster_change']}，原正确目标被移出{new['r21_departed_preexisting_correct_target']}人，目标含糊客户端{new['ambiguous_target_clients']}人。R40漂移组Post为{pct(group40['macro_post'])}（较Step14 {delta14['drift']['40']['post_pp']:+.2f} pp），全体Post为{pct(all40['macro_post'])}（较Step14 {delta14['all']['40']['post_pp']:+.2f} pp）。",
        "## 单因素变更与边界",
        "仅新增--cluster-mean-direction：每轮聚合前冻结当前全部簇模型的等权均值Θ̄=ΣΘk/K，并在K>1时将方向从Θc−Θ0改为Θc−Θ̄；无客户端的簇模型仍计入均值。K=1/R1回退原始Θ0。均值在各客户端及候选簇评分期间不更新，未按样本数加权。",
        "保留Step14的GroupNorm(1,C,affine=False)、Sparse OTA、α=0.7、SAR λ=0.01、R1原始等权Embedding C、conv1/conv4/classifier三层等权余弦及各候选cache.selected活跃坐标。SGD lr=0.01、momentum=0.9、weight_decay=0.0005；30客户端、四档剪枝率、local_epochs=3、batch_size=128。",
        "中心化方向在精确算术下满足Σc(Θc−Θ̄)=0；浮点实现使用数值容差验证。该恒等式不证明残差全是旋转域语义，也不保证方向正确分离。‘80%–90%是共有视觉表征’是本次动机假设，未由实验测量；本报告不将其写成实证结论。",
        "## 固定轮次准确率"]
    rows=[]
    for name in ("cluster_mean","step14_active","step13_clusflot","step13_heterofl"):
        for group in ("all","drift","control"):
            p=cohort[name][group]["checkpoints"]
            rows.append([name,group,pct(p["20"]["macro_post"]),pct(p["21"]["macro_pre"]),
                pct(p["21"]["macro_post"]),pct(p["40"]["macro_pre"]),pct(p["40"]["macro_post"])])
    lines.append(table(["方法","固定人群","R20 Post","R21 Pre","R21 Post","R40 Pre","R40 Post"],rows))
    for ref,d in data["cluster_mean_minus_reference"].items():
        lines.append(f"R40新方案−{ref}：全体Post {d['all']['40']['post_pp']:+.2f} pp；漂移组Post {d['drift']['40']['post_pp']:+.2f} pp；对照组Post {d['control']['40']['post_pp']:+.2f} pp。")
    lines.append("## 漂移检测与定向迁移")
    rows=[]
    for name,m in migration.items():
        s=m["summary"]
        rows.append([name,f"{s['r21_detected_all9']}/9",f"{s['r21_detector_eligible_all9']}/9",
            f"{s['r21_detected_among_needs_cluster_change']}/{s['eligible_needs_cluster_change']}",
            f"{s['r21_target_reached_eligible']}/{s['eligible_needs_cluster_change']}",
            s["already_in_new_target_r21_source"],s["r21_departed_preexisting_correct_target"],
            s["ambiguous_target_clients"],f"{s['r40_target_reached_all9_frozen_semantics']}/9",
            f"{s['detected_by_r40']}/9"])
    lines.append(table(["方法","R21检出","R21有检测资格","需换簇者检出","需换簇者正确到达","切换前已在新目标","误移出正确目标","目标含糊人数","R40在固定目标","截至R40检出"],rows))
    lines.append("主指标对每组独立使用R20的簇×旋转域最大匹配冻结目标标签，出现最优匹配不唯一、目标簇没有对应域唯一多数或空簇时标记含糊。含糊目标不算作成功，也不进入需换簇分母；不得将分母减少解释为迁移改善。未用R40重新排列簇标签提高成功率。")
    for name,m in migration.items():
        mapping=m["fixed_r20_cluster_semantics"]
        lines.append(f"{name}的R20簇×域列联表（域顺序0°/90°/180°）：`{mapping['cluster_by_rotation_counts']}`；冻结目标域→簇：`{mapping['rotation_to_target_cluster']}`；含糊标记：`{mapping['target_ambiguous']}`。")
    rows=[]
    for p in migration["cluster_mean"]["per_drift_client"]:
        rows.append([p["client"],p["rho"],f"{90*p['old_rotation']}°→{90*p['new_rotation']}°",
            p["r21_source_cluster"],p["target_cluster_frozen_r20"],p["target_ambiguous"],p["r21_cluster"],
            p["r21_triggered"],p["first_detection_round"],p["r40_cluster"]])
    lines.append(table(["客户端","ρ","旋转切换","R21原簇","R20冻结目标","含糊","R21最终簇","R21检出","首次检出轮","R40簇"],rows))
    people=migration["cluster_mean"]["per_drift_client"]
    need_missed=[p["client"] for p in people if p["eligible_requires_cluster_change"] and not p["r21_triggered"]]
    wrong=[p["client"] for p in people if p["eligible_requires_cluster_change"] and p["r21_migrated"] and not p["r21_target_reached"]]
    retained=[p["client"] for p in people if p["already_in_new_target_before_switch"] and p["r21_target_reached"] and not p["target_ambiguous"]]
    lines.append(f"本次需换簇者R21漏检客户端：`{need_missed}`；实际换簇但未到正确目标：`{wrong}`；切换前已在新目标且R21保留：`{retained}`。总检出率与需换簇者检出率分别回答分布变化识别和迁移需求识别，不能互换分母。")
    lines.append("R21 Post在服务端检测及迁移之前测量，R21迁移首次影响R22下发；同轮本地涨幅不能证明迁移收益。首次检出轮未发现者保留None，检测延迟均值仅针对检出者，不能掩盖漏检。")
    lines.append("## 静态误报与对照组变化")
    rows=[]
    for name,m in migration.items():
        for key,title in (("static_pre20_all_clients_false_alarms","R1–20全体静态"),
                          ("post_switch_control_false_alarms","R21–40未漂移对照")):
            x=m[key]
            rows.append([name,title,f"{x['trigger_events']}/{x['client_rounds']}",pct(x["trigger_rate_per_client_round"]),
                f"{x['trigger_events']}/{x['eligible_opportunities']}",pct(x["trigger_rate_per_eligible_opportunity"]),x["migration_events"]])
    lines.append(table(["方法","时段/人群","误报/客户端轮次","比例","误报/可检测轮次","比例","换簇数"],rows))
    lines.append("HeteroFL无漂移检测器，其误报率不适用。新参考点从R2起改变监测历史及可能的重置，因此只要求R1与Step14精确一致，不要求前20轮同轨迹。新实验没有同模型权重的静态R21反事实，R20Post→R21Pre变化混合了下发变化和域切换，不称为纯域切换损失。")
    lines.append("## 补充：固定R1簇身份追踪")
    rows=[]
    for name,item in data["supplementary_frozen_r1_identity_tracking"].items():
        s=item["summary"]
        rows.append([name,f"{s['r21_target_reached_eligible']}/{s['eligible_needs_cluster_change']}",
                     f"{s['r21_target_reached_all9']}/9",s["r21_departed_preexisting_correct_target"],f"{s['r40_target_reached_all9']}/9"])
    lines.append(table(["方法","按R1身份需换簇者到达","R21在原始目标身份","误移出原始目标身份","R40在原始目标身份"],rows))
    lines.append("此补充仅追踪相同R1分簇的原始身份，用于显示簇语义随训练变化可能对主指标产生的影响；不替代R20当前域语义判断，不能将两个口径的最有利数字混用。")
    lines.append("## R40按剪枝率")
    rows=[]
    for name in ("cluster_mean","step14_active","step13_heterofl"):
        for rho,p in metrics[name]["r40_by_rho"].items():
            rows.append([name,rho,pct(p["macro_pre"]),pct(p["macro_post"]),f"{p['train_ce']:.4f}",f"{p['train_sar']:.6f}"])
    lines.append(table(["方法","ρ","Pre","Post","CE","SAR"],rows))
    tests=integrity["source"]["tests"]
    lines += ["## 完整性与复现",
        f"{tests['count']}/{tests['count']} CPU测试通过。新40轮1200条客户端记录与三组参考3600条记录完成原始指标、阈值、重置、SAR、EMD、逐层余弦、活跃坐标和资源预算核验。R1除新增reference诊断与计时外全部旧字段精确复现Step14；全部30个原始Embedding C输入hash相同。",
        "reference类型/簇数/聚合前冻结标记已逐客户端核验；等权均值的计算由归档源码与独立测试验证。原始日志未保存每轮完整模型参数，不能仅凭日志重建所有参数均值或测量共有视觉成分比例。",
        f"运行源码SHA-256：`{integrity['source']['archive_sha256']}`。单次START/DONE及结果ZIP哈希可在复现目录核查。",
        "[完整指标](comparison.json) · [完整性审计](integrity.json) · [汇总CSV](summary.csv) · [按剪枝率CSV](rho.csv) · [迁移客户端](migration-clients.csv) · [逐轮检出](detection.csv) · [逐层方向](direction-by-round.csv) · [复现说明](reproducibility/README.md)",
        "[40轮客户端原始日志](feature-drift/clusflot/seed-42/clients.jsonl) · [逐轮CSV](feature-drift/clusflot/seed-42/rounds.csv) · [配置](feature-drift/clusflot/seed-42/config.json)",
        "单种子描述性差异不构成准确率显著性或唯一因果归因；本次未追加其他基线长跑、阈值搜索或分支权重调整。"]
    (ROOT/"report.md").write_text("\n\n".join(lines)+"\n")
    print(ROOT/"report.md")


if __name__=="__main__":
    main()
