# ClusFLOT · Step 18

[消融报告](report.md) · [逐轮交互图](explore.html) · [HAR](har.csv) · [CIFAR-10](cifar.csv) · [全部 16 组](summary.csv) · [配对差值](contrasts.csv) · [窄端逐人明细](narrow_clients.csv) · [报警记录](alarms.csv) · [核验记录](integrity.json)

## 如何读这组实验

两套数据均为 seed 42、R1–40、R21 起 9 人漂移，固定首轮模型、每人剪枝率、簇编号和标签偏移或图像旋转。每套数据把 Full 作为三个问题的共同参照。8 组结果各自只计一次。基线选择和编号见 matrix18.py。每组原始数据位于 results/数据集-组名/ 下，包括 config.json、clients.jsonl、rounds.csv 和 summary.json。

| 分组 | 文件键 | 控制变量 |
| --- | --- | --- |
| A | prefix、dense、full | 固定 R1 簇和簇均值检测器，改变通道对应及聚合 |
| B | no-sar、constant、full | 固定单射和稀疏聚合，改变近端正则项 |
| C | none、mig、reset、full | 保留在线检测与历史冷却，仅改变迁移和重置响应 |

准确率和报警率在 CSV 中使用 0–1 小数。后缀 pp 表示百分点。narrow_mad_pp 计算 7 名最窄客户端在 R22–40 共 126 个相邻轮对的平均绝对变化。narrow_group_curve_mad_pp 先取 7 人均值再计算相邻差，narrow_mad_r1_40_pp 覆盖完整 40 轮。对照报警只用 R21–40 的 21 人。EMD 次数按实际求解层数核对，Prefix 为 0。

## 离线重建报告

解压后在本目录执行。Python 3.11 或更新版本即可，复算无需数据集、GPU 或第三方包。

```sh
python verify_bundle.py
python report18.py --out replay
```

校验文件换行和字节摘要，再逐人复算准确率、SAR 权重、报警资格、阈值、实际改簇、重置行为和 EMD。每组均与 Full 比对 30 人的初始簇和首轮训练前正确数。除去从 R1 就关闭正则的 no-sar，其他组还要核对首次干预前的逐人正确数。C 组校验包括触发当轮。Step 18 新组直接固定各自数据集 Full 已产生的 R1 簇编号，未让不同干预重新学习初始簇。locks.json 和 reuse.json 记录匹配条件与来源。原始测试正确数只用于一致性检查，不参与迁移决策。

## 在原环境重跑 10 组

训练入口为 run18.py。使用与 Step 16、17 相同的 RTX 5060 Ti、CUDA 12.8、PyTorch 2.9.1+cu128 与 POT 0.9.7.post1。依赖见 requirements-day4-cuda.txt。原始数据未收入包内。HAR.zip 为 UCI 发布的包含 UCI HAR Dataset.zip 的外层 ZIP。cifar-10-python.tar.gz 为 CIFAR-10 官方 Python 归档。锁定文件含数据集和划分 SHA-256。训练入口拒绝其他 HAR 清单，重新检查原始窗口边界，并重建 CIFAR-10 分配指纹。

```sh
python test_switches.py
python run18.py --har HAR.zip --cifar cifar-10-python.tar.gz --output new-results
python attach_reuse.py new-results
python report18.py --results new-results --out new-report
```

开关测试通过手工构造一次报警来验证控制逻辑，无训练。运行时使用 --only har-constant 等参数可只跑一个新组。若需复算原报告，直接读取已归档的结果即可。同配置重训在不同软硬件条件下可能出现数值差异。目录 runtime 内含复用的历史代码，仅用作依赖与来源审计，不能用其中的旧划分入口代替本实验。day5-cifar.patch 记录两组已复用 CIFAR-10 消融的历史改动。

## 解释范围

特化方向以当前各簇参数的等权均值为参照。三种通道映射下方向和残差在各自的有效坐标上计算，无法将其性能差异全部归结于上行聚合。本组实验只有一个种子，不能单独推断跨种子的统计显著性。训练和评估使用历史的模拟标签偏移或图像旋转，不能直接外推到所有自然漂移。
