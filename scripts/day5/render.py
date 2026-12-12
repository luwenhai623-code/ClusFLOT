"""Render publication figures and the Day 5 release report from audited CSV/JSON."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / "artifacts/day5"
plt.rcParams.update({"font.size":9, "pdf.fonttype":42, "axes.spines.top":False, "axes.spines.right":False})


def figures(scales, periods, kappas):
    dest=OUT/"figures"
    dest.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(9.2,2.7),layout="constrained")
    for method,marker,color in (("clusflot","o","#007f75"),("subflot","s","#a04927")):
        rows=[r for r in scales if r["method"]==method]
        for ax,field,y in zip(axes,("mean_server_s","total_emd","down_MB_per_round"),
                              ("Server time (s/round)","EMD solves / 20 rounds","Downlink (MB/round)")):
            ax.plot([r["N"] for r in rows],[r[field] for r in rows],marker=marker,label=method,color=color,
                    linestyle="--" if method=="subflot" else "-")
            ax.set(xlabel="Participating clients",ylabel=y,xticks=[20,50,100])
    axes[0].legend(frameon=False)
    fig.savefig(dest/"server-scalability.pdf"); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(9.2,2.8),layout="constrained")
    for r in periods:
        ax=axes[0]
        ax.scatter(r["total_emd"],100*r["post"],color="#007f75")
        ax.annotate(f"P={r['P']}",(r["total_emd"],100*r["post"]),xytext=(0,5),textcoords="offset points",ha="center",fontsize=7)
    axes[0].margins(.15,.25); axes[0].set(xlabel="EMD solves",ylabel="R40 macro Post (%)")
    x=[r["kappa"] for r in kappas]
    axes[1].plot(x,[100*r["detected"]/r["shifted_N"] for r in kappas],"o-",label="Detected / shifted")
    axes[1].plot(x,[100*r["target_reached"]/r["needs_move"] if r["needs_move"] else float("nan") for r in kappas],
                 "s--",label="Reached / needed")
    axes[1].set(xlabel="Detection threshold κ",ylabel="R21 rate (%)",xticks=x,ylim=(0,105))
    axes[1].legend(fontsize=7,frameon=False)
    axes[2].plot(x,[100*r["static_fpr"] for r in kappas],"o-",color="#a04927")
    axes[2].set(xlabel="Detection threshold κ",ylabel="Pre-drift false alarms (%)",xticks=x,ylim=(0,max(1,120*max(r["static_fpr"] for r in kappas))))
    fig.savefig(dest/"har-sensitivity.pdf"); plt.close(fig)


def table(header,rows):
    return ["| "+" | ".join(header)+" |","| "+" | ".join("---" for _ in header)+" |"]+[
        "| "+" | ".join(map(str,row))+" |" for row in rows]


def ratio(success,total):
    return "—" if success is None else f"{success}/{total}"


def main():
    doc=json.loads((OUT/"summary.json").read_bytes())
    a,s,p,k=[doc[key] for key in ("ablation","scalability","cache_period","threshold")]
    figures(s,p,k)
    names={"full":"Full (Day 4)","no-clustering":"w/o Clustering","no-drift":"w/o Drift & Reset",
           "prefix":"w/o OT Alignment","no-sar":"w/o SAR"}
    lines=["# Day 5 · ClusFLOT ablation, scalability and sensitivity",
           "", "本报告使用 seed 42。21 组新训练共 720 轮。两个 Full 对照及敏感性扫描的默认点直接引用 Day 4 原始日志。准确率是各客户端本地测试准确率的等权平均，差值以百分点计。","",
           "## 5.4 核心消融",""]
    ref={r["dataset"]:r for r in a if r["variant"]=="full"}
    lines+=table(["数据集","变体","R40 全体 Post %","相对 Full (pp)","R40 漂移组 Post %","相对 Full (pp)","R21 检出","准确迁入 / 需换簇","静态误报 / 客户端轮","ρ=.75 Post %"],
                 [[r["dataset"],names[r["variant"]],f"{100*r['post']:.2f}",f"{100*(r['post']-ref[r['dataset']]['post']):+.2f}",
                   f"{100*r['shifted_post']:.2f}",f"{100*(r['shifted_post']-ref[r['dataset']]['shifted_post']):+.2f}",
                   ratio(r["detected"],r["shifted_N"]),ratio(r["target_reached"],r["needs_move"]),
                   ratio(r["static_fp"],r["static_client_rounds"]),f"{100*r['rho075_post']:.2f}"] for r in a])
    lines+=["","两个数据集各有 30 位客户端，9 位在 R21 切换域。迁移指标采用 R20 冻结的三簇到三域最大匹配，剔除目标不明确者，以切换前确实需要移动者为分母。单簇的目标迁移无定义。关闭检测时，检出和误报率留空，簇指派冻结仍可计算到达结果。",""]
    for dataset in ("har","cifar"):
        variants=[r for r in a if r["dataset"]==dataset and r["variant"]!="full"]
        low=min(variants,key=lambda r:r["shifted_post"])
        lines.append(f"- {dataset.upper()} 漂移组中，{names[low['variant']]} 的 R40 Post 最低，为 {100*low['shifted_post']:.2f}%，同数据集 Full 为 {100*ref[dataset]['shifted_post']:.2f}%。")
    lines+=["","去掉 OT 后，映射规则也会改变进入 R1 聚类的更新向量。按簇编号最佳匹配，固定前缀与 Full 的 R1 指派一致人数为 " +
            "、".join(f"{r['dataset'].upper()} {r['r1_cluster_agreement_with_full']}/30" for r in a if r["variant"]=="prefix")+
            "。该消融衡量替换对齐机制的整体影响。"]
    lines+=["","ρ=.75 的适配稳定性按每个客户端相邻两轮 Post 准确率的绝对变动衡量，再对 R22–40 及该档客户端等权平均。",""]
    lines+=table(["数据集","SAR","ρ=.75 R40 Post %","相邻轮平均绝对变动 (pp)"],
                 [[r["dataset"],"开启" if r["variant"]=="full" else "关闭",f"{100*r['rho075_post']:.2f}",
                   f"{100*r['rho075_mean_abs_post_change_after_shift']:.2f}"] for r in a if r["variant"] in ("full","no-sar")])
    lines+=["","## 5.5 可扩展性与敏感性","",
            "CIFAR-10 保留 50,000 张训练图像及 10,000 张测试图像，随 N 重新划分。每客户端平均训练图像数随 N 从 2,500 降到 1,000 和 500，因此跨规模准确率也受本地样本量和优化步数影响。每轮全参与、本地 3 个 epoch。三个旋转域近等大，约 30% 客户端从 R11 切换至相邻域，故 R20 衡量十轮适配后的准确率。每个 N 下两方法的样本划分、初始权重、剪枝率与漂移成员均匹配。",""]
    lines+=table(["N","方法","服务端秒/轮","总 EMD","总下行 MB/轮","下行 MB/客户端轮","R20 全体 Post %","R20 漂移组 Post %"],
                 [[r["N"],r["method"],f"{r['mean_server_s']:.3f}",r["total_emd"],f"{r['down_MB_per_round']:.3f}",
                   f"{r['down_MB_per_client_round']:.3f}",f"{100*r['post']:.2f}",f"{100*r['shifted_post']:.2f}"] for r in s])
    lines+=["","服务端时间为实测 dispatch + receive 的 20 轮均值。下行按模型载荷计，MB 采用十进制。"]
    for n in (20,50,100):
        c,b=[r for r in s if r["N"]==n]
        lines.append(f"- N={n}，SubFLOT / ClusFLOT 耗时比 {b['mean_server_s']/c['mean_server_s']:.2f}×，EMD 减少 {100*(1-c['total_emd']/b['total_emd']):.2f}%。")
    lines+=["","[Server scalability 曲线](figures/server-scalability.pdf)","","### UCI-HAR 缓存刷新周期",""]
    lines+=table(["P","R40 全体 Post %","R40 漂移组 Post %","总 EMD","服务端秒/轮","Pareto 前沿"],
                 [[r["P"],f"{100*r['post']:.2f}",f"{100*r['shifted_post']:.2f}",r["total_emd"],f"{r['mean_server_s']:.3f}",
                   "是" if r["pareto_post_emd_time"] else "否"] for r in p])
    default=next(r for r in p if r["P"]==5)
    best=max(p,key=lambda r:r["post"])
    lines+=["",f"默认 P=5 的 R40 全体 Post 为 {100*default['post']:.2f}%，比本次最高值（P={best['P']}）低 {100*(best['post']-default['post']):.2f} pp。相对 P=1，其 EMD 次数减少 {100*(1-default['total_emd']/p[0]['total_emd']):.2f}%。"]
    lines+=["","前沿同时考虑最大化全体 Post、最小化 EMD 和服务端时间。P=5 的墙钟来自 Day 4 同一型号 GPU 的历史运行。单次墙钟的细小差异会影响前沿判定。","","### UCI-HAR 漂移检测门限",""]
    lines+=table(["κ","R21 检出 / 漂移客户端","R21 准确到达 / 需换簇","静态误报 / 客户端轮","静态误报率 %","R40 漂移组 Post %"],
                 [[r["kappa"],ratio(r["detected"],r["shifted_N"]),ratio(r["target_reached"],r["needs_move"]),
                   ratio(r["static_fp"],r["static_client_rounds"]),f"{100*r['static_fpr']:.3f}",f"{100*r['shifted_post']:.2f}"] for r in k])
    default=next(r for r in k if r["kappa"]==2)
    lines+=["",f"默认 κ=2.0 在漂移首轮检出 {default['detected']}/{default['shifted_N']} 人，正确到达目标簇 {default['target_reached']}/{default['needs_move']} 人，漂移前误报 {default['static_fp']} 次。"]
    if len({(r["detected"],r["needs_move"],r["target_reached"],r["static_fp"]) for r in k})==1:
        lines+=["","四个门限在上述三项检测指标上给出相同结果。该种子的证据支持这一范围内的首轮决策稳定性。"]
    lines+=["","静态误报以 R1–20 的全部 600 客户端轮为分母。表中保留各门限自己的需迁移人数。CSV 同时给出有完整窗口且已结束冷却的监测机会数。两项扫描各自仅改变列出的一个参数。","","[敏感性曲线](figures/har-sensitivity.pdf)","","## 实验复现","",
           "HAR 继承 Day 3 hotfix 的 HARCNN、Adam、α=.5 和 SAR λ=1。CIFAR-10 继承 Step 15 的 GroupNorm、SGD、Sparse OTA、α=.7 和 SAR λ=.01。SubFLOT 保留独立的全量 OTP/OTA 与 α=.5。固定前缀消融在所有轮次用前缀下发、仅对已覆盖坐标加权平均，仍用同一聚类规则，并用前缀对应滤波器及分类头的归一化残差作为检测器的距离分量。HAR 的原始 R1 选取 L1 幅值较大的通道，该变体从同一模型中截取前缀。前缀变体的 EMD 为零。禁用聚类时仍运行检测与原簇代理重置。","",
           "每组的 config.json、rounds.csv、clients.jsonl、summary.json 与运行日志位于 [raw](raw/)。[完整性记录](integrity.json) 绑定每组文件哈希。[运行工具](../../scripts/day5/) 使用冻结的两套源码和公开补丁。实验仅有一个种子，所报差值描述该次配对结果。"]
    (OUT/"README.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
