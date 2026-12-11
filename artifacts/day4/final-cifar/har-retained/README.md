# UCI-HAR 历史结果原样保留

本目录为 Day 4 收官 Release 保留此前已完成的 **35 个 UCI-HAR 实验**，没有重新训练，也没有将它们记为本次 Step 15 CIFAR-10 提交生成的结果。原始 140 个文件与旧 `ClusFLOT-Day4.zip` 中对应文件逐字节一致；seed=42 的 40 个文件还分别与原 Day 3 / Day 3 Hotfix 包逐字节核对通过。

完整性核验覆盖 1,400 轮、42,000 个客户端记录：CSV 与客户端日志准确率/漂移状态/通信量/计算量/峰值参数量/触发和迁移计数一致，服务端时间满足 `dispatch + receive`，EMD 总数及最后一轮与 summary 一致。同场景五方法的共享配置和同种子的初始权重一致。

## 文件与复核

- [manifest.json](manifest.json)：35 cells、140 个原始文件 SHA256、旧 source 的 SHA256、源代码来源、协议与硬件记录。
- [per_seed.csv](per_seed.csv)：35 行逐种子准确率与系统开销；准确率是 `[0,1]` 小数。
- [aggregate.csv](aggregate.csv)：15 行场景/方法汇总，包含 R40 Pre/Post、漂移组、渐进过渡段、通信/FLOPs/墙钟/EMD。标准差使用样本标准差 `ddof=1`；渐进只有一个种子，标准差留空。
- [integrity.csv](integrity.csv)：35/35 完整性结果。
- [原始日志目录](../../har/)：每个 cell 的 `config.json`、`rounds.csv`、`clients.jsonl`、`summary.json`。
- [historical-har-reproduction.zip](historical-har-reproduction.zip)：约 3.7 MB，自包含旧原始日志、恢复的运行源代码、split 索引、汇总与核验工具；**不含数据集、权重或新的训练结果**。解压后保留仓库相对路径。
- [source/](source/) 保存逐文件 SHA256 核验后的历史代码；[source_manifest.original.json](source_manifest.original.json) 和 [README.original.md](README.original.md) 保留旧 Day 4 来源记录与完整协议说明。旧 README 中 CIFAR 数字属于旧实验，本目录汇总不收录它们。

在仓库根目录或上述 ZIP 解压目录运行（仅 Python 标准库，无需 GPU/PyTorch）：

```bash
python3 artifacts/day4/final-cifar/har-retained/verify_retained.py
```

核验工具使用 `audit-source/` 中原 Day 4 发布的审计代码，不依赖当前实验分支中的实现。

## 固定协议与源码来源

| 项目 | 历史 UCI-HAR 协议 |
| --- | --- |
| 矩阵 | static / drift：seed=42,43,44；gradual：seed=42；每场景 HeteroFL、FedRolex、MSCFL、SubFLOT、ClusFLOT |
| 数据 | 合并官方 train/test，30 名受试者各为一个客户端；受试者内部约 80/20 分层划分；共 8,225 train + 2,074 test 窗口 |
| 划分与异构 | protocol_seed=42；四档 rho=0/.25/.5/.75、30 客户端、同一 split；训练 seed 只改变初始权重/批次随机数 |
| 主干/训练 | HARCNN 两层 Conv1d，完整模型 8,070 参数；40 轮，Adam lr=.002，local_epochs=3，batch=64 |
| OT 方法 | 原历史版本 ClusFLOT/SubFLOT alpha=.5、SAR lambda=1.0；ClusFLOT reset alpha=.9、window=5、cache period=5 |
| 突变 | 三个初始循环标签偏移域；固定 9 客户端于 R21 切换到相邻域，训练/测试同步映射 |
| 渐进 | 同一 9 客户端的固定嵌套窗口子集：R16/18/20/22/24 分别切换 20/40/60/80/100%；过渡段指标为 R16–25 |
| static/drift 硬件 | RTX 5060 Ti，PyTorch 2.9.1+cu128，CUDA 12.8 |
| gradual 硬件 | CPU，PyTorch 2.11.0；五个方法均在该环境运行 |

MSCFL 在每轮总计 3 个本地 epoch 内分配 1 个全宽预训练 + 2 个剪枝后训练，其余方法训练子模型 3 个 epoch。通信与 FLOPs 包含各方法的相应操作。**HAR 不使用本次 CIFAR-10 的 GroupNorm/SGD、Sparse OTA、alpha=.7、SAR=.01 协议；不同数据集不要求共用这些超参数。** static/drift 与 gradual 的墙钟统计不可直接跨硬件求加速比。

| 结果 | 对应恢复源码 |
| --- | --- |
| static/drift seed=42，四个基线 | `source/day3-original/`，对应原 `day3-seed42` 发布包 |
| static/drift seed=42，ClusFLOT | `source/day3-hotfix/`，对应原 `day3-hotfix-seed42` 发布包 |
| static/drift seed=43,44，四个基线 | `source/har-cuda/baseline/`，原 Day 4 启动包快照 |
| static/drift seed=43,44，ClusFLOT | `source/har-cuda/hotfix/`，原 Day 4 启动包快照 |
| gradual seed=42，五个方法 | `source/har-gradual-cpu/`，原 Day 4 CPU 启动包快照 |

每份运行源码从旧 ZIP 中恢复，并验证原 `source_manifest.json` 记录的 SHA256。来源用旧包哈希/单文件哈希标识；未推断不存在的历史 Git commit。相关原发布记录：[Day 3](https://github.com/luwenhai623-code/ClusFLOT/releases/tag/day3-seed42)、[Day 3 Hotfix](https://github.com/luwenhai623-code/ClusFLOT/releases/tag/day3-hotfix-seed42)、[原 Day 4](https://github.com/luwenhai623-code/ClusFLOT/releases/tag/day4)。

## 保留结果（R40 Post，百分数）

| 方法 | static 全体，3 seeds | drift 全体，3 seeds | drift 漂移组，3 seeds | gradual 全体，seed42 | gradual 漂移组，seed42 |
| --- | ---: | ---: | ---: | ---: | ---: |
| HeteroFL | 73.05 ± 1.46 | 72.41 ± 1.60 | 64.21 ± 3.12 | 72.78 | 63.14 |
| FedRolex | 72.21 ± 1.07 | 71.68 ± 1.36 | 62.32 ± 1.37 | 70.22 | 61.45 |
| MSCFL | 77.84 ± 0.48 | 78.26 ± 0.97 | 65.46 ± 1.41 | 78.05 | 62.49 |
| SubFLOT | 60.08 ± 2.61 | 59.40 ± 2.36 | 55.65 ± 2.27 | 56.83 | 52.81 |
| ClusFLOT | 78.38 ± 2.22 | 77.98 ± 1.45 | 73.76 ± 2.38 | 82.00 | 76.54 |

ClusFLOT 在 static 全体和 drift 漂移组平均值领先，但 drift 全体平均值低于 MSCFL；不能表述为所有场景/所有种子全面第一。渐进 R40 恢复最好，但 R16–25 漂移组过渡段均值为 43.44%，低于 HeteroFL 49.57% 和 FedRolex 47.49%，不能把最终恢复优势延伸为全程领先。

该 HAR 评估针对已参与训练的受试者，受试者内部窗口随机划分可能包含重叠信号窗口；不应宣称未见受试者泛化或时序隔离。上述局限与原实验一并保留。
