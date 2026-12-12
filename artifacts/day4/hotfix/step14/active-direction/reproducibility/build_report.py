"""Build the Step14 descriptive report from verified experimental artifacts."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def percent(x):
    return f"{100*x:.2f}%"


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"]*len(headers)) + " |",
        *["| " + " | ".join(map(str,r)) + " |" for r in rows]])


def main():
    comp=json.loads((ROOT/"comparison.json").read_text())
    audit=json.loads((ROOT/"integrity.json").read_text())
    emb=json.loads((ROOT/"embedding/comparison.json").read_text())
    assert audit["all_passed"]
    methods=comp["methods"]
    migrations=comp["detection_and_migration"]
    new,old=(migrations[k]["summary"] for k in ("active_conv1","step13_clusflot"))
    lines=["# Step14：活跃坐标三层方向与 R1 分支权重诊断",
        "完成一组新的40轮feature-drift实验，以及两个用于补存原始嵌入的R1重放。固定seed=42，所有准确率为客户端等权宏平均；报告固定R40，不挑最佳轮次。",
        "结果未达到本轮预期：R21检出仍为6/9、需换簇者正确到达仍为4/7，仅将原正确目标被移出的数量从2降至1。漂移组R40 Post从37.94%升至38.70%（+0.77pp），全体从43.93%降至43.75%（−0.18pp）。两种新R1分支权重都将Feature匹配从26/30降至16/30，Label分簇及p=0.0719均未改变。",
        "## 变更范围",
        "新漂移实验保留Step13的GroupNorm、Sparse OTA、α=0.7、SAR λ=0.01、R1 Embedding C、SGD lr=0.01/momentum=0.9/weight_decay=0.0005、30客户端、local_epochs=3、batch_size=128。仅启用--active-conv1-direction：将方向比较层改为conv1/conv4/classifier，三层余弦等权；每一候选簇都在自己的OT cache.selected坐标上，比较上传−实际下发的增量与簇模型−初始锚点的方向。",
        "活跃坐标由单射OT选择决定，覆盖卷积输出、输入、所有kernel位置和bias；首层保留RGB输入，分类头保留10类输出。不根据参数或更新是否为零判断覆盖。未选中坐标不进入任一向量的余弦范数。此实验联合改变了层集合和坐标支持，不能分离两者各自贡献。",
        "R1权重诊断独立进行，不修改这次40轮实验的初始聚类。原归档只有范数/hash，没有原始向量；各场景重放一轮后，三种权重共用同一快照，零额外长训练。",
        "## Feature-drift：固定轮次准确率"]
    rows=[]
    for method in ("active_conv1","step13_clusflot","step13_heterofl"):
        for group in ("all","drift","control"):
            p=comp["fixed_cohorts"][method][group]["checkpoints"]
            rows.append([method,group,percent(p["20"]["macro_post"]),percent(p["21"]["macro_pre"]),
                         percent(p["21"]["macro_post"]),percent(p["40"]["macro_pre"]),percent(p["40"]["macro_post"])])
    lines.append(table(["方法","人群","R20 Post","R21 Pre","R21 Post","R40 Pre","R40 Post"],rows))
    for reference in ("step13_clusflot","step13_heterofl"):
        diff=comp["active_minus_reference"][reference]
        lines.append(f"新方案−{reference}的R40 Post：全体{diff['all']['40']['post_pp']:+.2f} pp、漂移组{diff['drift']['40']['post_pp']:+.2f} pp、对照组{diff['control']['40']['post_pp']:+.2f} pp。")
    lines.append("## 检测与定向迁移")
    rows=[]
    for name,m in migrations.items():
        s=m["summary"]
        rows.append([name,f"{s['r21_detected_all9']}/9",f"{s['r21_detector_eligible_all9']}/9",
                     f"{s['r21_target_reached_eligible']}/{s['eligible_needs_cluster_change']}",
                     s["r21_departed_preexisting_correct_target"],f"{s['r40_target_reached_all9_frozen_semantics']}/9",
                     f"{s['detected_by_r40']}/9"])
    lines.append(table(["方法","R21检出","R21有检测资格","需换簇者正确到达","原正确目标被移出","R40在固定目标","截至R40检出"],rows))
    lines.append("每组独立使用其R20簇×旋转域最优匹配冻结目标簇，保留已在新目标者和模糊目标的独立记录；不在R40重新对齐簇标签来提高成功率。R21 Post在服务端迁移之前测量，同轮涨幅不能证明迁移收益；R21迁移首次影响R22下发。")
    rows=[]
    for name,m in migrations.items():
        for key,title in (("static_pre20_all_clients_false_alarms","R1–20全体静态"),
                          ("post_switch_control_false_alarms","R21–40未漂移对照")):
            x=m[key]
            rows.append([name,title,f"{x['trigger_events']}/{x['client_rounds']}",percent(x["trigger_rate_per_client_round"]),
                         f"{x['trigger_events']}/{x['eligible_opportunities']}",percent(x["trigger_rate_per_eligible_opportunity"]),x["migration_events"]])
    lines.append(table(["方法","时段/人群","误报/客户端轮次","比例","误报/可检测轮次","比例","换簇"],rows))
    lines.append("新方案中7号仍被检测为漂移，但候选评分让它留在正确目标簇；27号仍被错误移出。2、22、29截至R40仍未检出，6名检出者均首次出现在R21。R21的22号因先前误报处于冷却期；2、29号有检测资格但得分未超过阈值。静态前20轮误报13/600（旧11/600）；漂移后对照组误报仍7/420，但换簇2次（旧1次）。")
    lines.append("新评分从R2起改变监测历史和潜在代理重置，因此不要求前20轮与Step13同轨迹。两组R1原字段与聚类精确一致；新实验没有同模型权重的静态R21反事实，不能把R20Post→R21Pre变化称为纯域切换损失。HeteroFL无检测器，误报率不适用。")
    lines.append("## 同一R1快照的分支权重诊断")
    rows=[]
    for key,passed in emb["simultaneous_feature_and_label_gate"].items():
        f=emb["scenarios"]["feature-static"]["variants"][key]
        l=emb["scenarios"]["label-static"]["variants"][key]
        rows.append([key,f"{f['matched_clients']}/30",f"{f['adjusted_rand_index']:.4f}",
                     f"{l['label_association']['conditional_one_sided_p']:.4f}",passed])
    lines.append(table(["conv1:head距离权重","Feature匹配","Feature ARI","Label条件p","两门槛同时通过"],rows))
    lines.append("权重指Ward平方欧氏距离的分支贡献：拼接[√w_conv·unit(conv), √w_head·unit(head)]。原C的两个单位分支等价于0.5:0.5；未将原始幅度系数与平方距离权重混用。门槛预先固定为Feature≥25/30且ARI>0.55、Label条件p<0.001。")
    lines.append("两场景的60个原始向量hash、完整R1客户端日志和基准C聚类均精确复现Step12。域标签与训练标签直方图仅在聚类完成后用于评估；条件p采用ρ组内9999次置换，seed=42。此为同种子探索性聚类诊断，不是准确率显著性检验或新权重40轮性能的证据。")
    lines.append("## R40按剪枝率")
    rows=[]
    for method,m in methods.items():
        for rho,p in m["r40_by_rho"].items():
            rows.append([method,rho,percent(p["macro_pre"]),percent(p["macro_post"]),f"{p['train_ce']:.4f}",f"{p['train_sar']:.6f}"])
    lines.append(table(["方法","ρ","Pre","Post","CE","SAR"],rows))
    lines += ["## 完整性与归档",
        "57/57 CPU测试通过，包括四档宽度的独立逐轴索引比对、未覆盖坐标扰动不变性、零更新覆盖、满宽覆盖、R1原行为逐字节一致、缓存零额外EMD与候选簇各自坐标核验。新40轮1200条记录及Step13两参考2400条记录完成阈值、重置、迁移、EMD、训练预算和原始指标复算。另核验两次R1的60条记录。",
        f"运行源码SHA-256：`{audit['source']['archive_sha256']}`。训练前wrapper路径错误发生于任何START之前；已修复为绝对路径，原错误日志保留，没有重复训练。",
        "[完整指标](comparison.json) · [审计](integrity.json) · [汇总CSV](summary.csv) · [逐剪枝率](rho.csv) · [迁移客户端](migration-clients.csv) · [逐层方向](direction-by-round.csv) · [R1诊断](embedding/diagnostic.md) · [复现说明](reproducibility/README.md)",
        "[新40轮原始日志](feature-drift/clusflot/seed-42/clients.jsonl) · [逐轮CSV](feature-drift/clusflot/seed-42/rounds.csv) · [Feature R1原始向量](embedding/feature-static/clusflot/seed-42/embedding-r1.npz) · [Label R1原始向量](embedding/label-static/clusflot/seed-42/embedding-r1.npz)",
        "本次未额外搜索其他权重、阈值或学习率，未追加五方法长跑。数据不满足门槛时保留未达标结果。"]
    (ROOT/"report.md").write_text("\n\n".join(lines)+"\n")
    print(ROOT/"report.md")


if __name__=="__main__":main()
