# ClusFLOT

## 最新实验与审计

[Step 24 第四轮补验](artifacts/step24/report.md) · [复算说明与代码](artifacts/step24/) · [逐轮日志](artifacts/step24/results/) · [分表](artifacts/step24/tables/) · [完整性台账](artifacts/step24/integrity.json) · [Release 与完整 ZIP](https://github.com/luwenhai623-code/ClusFLOT/releases/tag/step24-mechanism-portability)

Step 24 新增 56 条轨迹，复用 36 条历史对照。实验覆盖 HAR 和 CIFAR-10 的单波与双波漂移、12 组 R21 单轮选簇分叉及 K=2、3、4 对照。提供 CPU 或 CUDA 复跑入口与匿名检查脚本。

[Step 23 第三轮补验](artifacts/step23/report.md) · [复算说明与代码](artifacts/step23/) · [逐轮日志](artifacts/step23/results/) · [分表](artifacts/step23/tables/) · [完整性台账](artifacts/step23/integrity.json) · [Release 与完整 ZIP](https://github.com/luwenhai623-code/ClusFLOT/releases/tag/step23-mechanism-holdout)

Step 23 包含 HAR 训练内验证、稠密与稀疏映射对照、相同迁出名单下的非源簇选簇、双波漂移、固定快照计时、全员预热及两组独立重复。新增 118 条轨迹，复用 49 条历史对照。独立重复单列。

[Step 21–22 完整报告](artifacts/step21_22/report.md) · [复核说明与代码](artifacts/step21_22) · [原始日志](artifacts/step21_22/results) · [审计记录](artifacts/step21_22/integrity.json)

- [Step 22 · 窄端 OT、错开漂移与部分参与](https://github.com/luwenhai623-code/ClusFLOT/releases/tag/step22-hybrid-participation) · [服务端耗时与 EMD](artifacts/step21_22/tables/server_report.md) · [部分参与](artifacts/step21_22/tables/partial_report.md)
- [Step 21 · 浮点分叉、漂移选簇与 HAR 验证选参](https://github.com/luwenhai623-code/ClusFLOT/releases/tag/step21-mechanism-audit) · [浮点追踪](artifacts/step21_22/tables/trace_report.md) · [迁移对照](artifacts/step21_22/tables/routing_report.md) · [HAR 验证选参](artifacts/step21_22/tables/har_report.md)

两个 Release 共用同一份 [完整实验 ZIP](https://github.com/luwenhai623-code/ClusFLOT/releases/download/step22-hybrid-participation/ClusFLOT-Step21-22.zip) 和 [SHA-256 校验文件](https://github.com/luwenhai623-code/ClusFLOT/releases/download/step22-hybrid-participation/ClusFLOT-Step21-22.zip.sha256)，按实验主题分别提供重点表格。

[逐次汇总](artifacts/step21_22/tables/per_replicate.csv) · [配对差值](artifacts/step21_22/tables/paired_differences.csv) · [逐轮记录](artifacts/step21_22/tables/per_round.csv)

## Step 18b 与 Step 19

- [Step 19 · CIFAR-10 旋转域漂移三组配对重复](artifacts/step19/report.md) · [审计汇总](artifacts/step19/summary.csv) · [原始日志](artifacts/step19/results) · [Release 与 ZIP](https://github.com/luwenhai623-code/ClusFLOT/releases/tag/step19-cifar10-paired)
- [Step 18b · UCI-HAR 的 SAR 强度消融](artifacts/step18b/report.md) · [审计汇总](artifacts/step18b/summary.csv) · [原始日志](artifacts/step18b/results) · [Release 与 ZIP](https://github.com/luwenhai623-code/ClusFLOT/releases/tag/step18b-har-sar)

[下载 Step 18b 与 Step 19 合并审计工作簿](https://github.com/luwenhai623-code/ClusFLOT/releases/download/step19-cifar10-paired/ClusFLOT-Audit.xlsx) · [逐次配对差](artifacts/step19/paired_differences.csv) · [R21 客户端去向](artifacts/step19/r21_destinations.csv)

## UCI-HAR 时间块划分与消融实验

后续 HAR 实验统一使用 [Step 16 冻结清单](artifacts/step16/har_split_clean.json)。旧随机划分存在大量相邻窗口重叠，保留历史结果仅供追溯。新实验请使用下列各阶段目录中的运行入口与核验脚本。

- [Step 18 · HAR 与 CIFAR-10 双数据集消融](artifacts/step18/report.md) · [下载归档](https://github.com/luwenhai623-code/ClusFLOT/releases/tag/step18-ablations)
- [Step 17 · HAR 六方法基准](artifacts/step17/report.md) · [下载归档](https://github.com/luwenhai623-code/ClusFLOT/releases/tag/step17-har-clean)
- [Step 16 · HAR 时间块划分与四组对照](artifacts/step16/report.md) · [下载归档](https://github.com/luwenhai623-code/ClusFLOT/releases/tag/step16-har-clean)
- [Day 4 · Step 3–15 历史诊断](artifacts/day4/hotfix/README.md) · [下载归档](https://github.com/luwenhai623-code/ClusFLOT/releases/tag/day4-diagnostics-steps3-15)

## Day 4 与 Day 5 历史基准

Day 4 的 CIFAR-10 配置冻结在 Step 15，GroupNorm 主干、Sparse OTA、R1 Embedding C、当前簇均值特化方向。Day 4 收官比较固定 seed=42，五方法、三个场景、每场景 40 轮；所有方法共用数据划分、宽度分配和 SGD 训练预算。

- [Day 5 核心消融、可扩展性与敏感性报告](artifacts/day5/README.md) · [复现脚本](scripts/day5/)
- [Day 4 收官结果与复现](artifacts/day4/final-cifar/README.md)
- [统一协议与基线适配说明](artifacts/day4/final-cifar/protocol-review.md)
- [保留的 UCI-HAR 三种子及渐进漂移结果](artifacts/day4/final-cifar/har-retained/README.md)

下列内容保留开发过程中的历史实验，使用各自注明的源码和协议；旧 CIFAR 数值不并入收官比较。Day 4 和 Day 5 的 HAR 数值使用早期划分。新实验使用 Step 16 的时间块划分，两套结果应分开引用。

# ClusFLOT Day 1

## Windows GPU 运行环境

在 Windows GPU 环境准备一个独立的 Day 1 项目目录。目录中的`external/MSCFL` 保留上游提交 `66944d1d4fbe7a7b41cdc9396367538b3c1f325a`，`data/fashion` 和 `data/uci-har.zip` 保存公开数据，`.venv-gpu` 使用 Python 3.11、PyTorch 2.9.1 + CUDA 12.8、torchvision 0.24.1 和 POT 0.9.7.post1。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\run-day1-windows.ps1
```

脚本依次验证 CUDA 反向传播与 `ot.emd`，运行 Fashion-MNIST 五轮，并对 UCI-HAR 的真实批次运行 HARCNN 前向与反向传播。输出保存在 `artifacts/windows-day1`。五轮演示保留默认 10 个客户端、首轮 10 个本地 epoch 和后续每轮 5 个本地 epoch。

实测 CUDA 反向通过，POT 校验的最优代价为 `0.5`。Fashion-MNIST 五轮客户端平均测试准确率为 `98.92%`、`99.06%`、`99.21%`、`99.23%`、`99.28%`。原版掩码聚合在计数为零的位置发出除法警告，随后过滤非有限值，五轮损失均为有限值。HARCNN 的真实批次输出形状为 `32 × 6`，交叉熵为 `1.8200`，梯度 L2 范数为 `0.2281`。

## 本机预检

本地使用 macOS arm64 和 Python 3.11。依赖验证使用项目下的 `.venv-day1`。

```bash
python3.11 -m venv .venv-day1
.venv-day1/bin/python -m pip install -r requirements-day1.txt
```

已核对 Apple M1 Pro 14 核集成 GPU、16 GB 统一内存、0 张 CUDA GPU。PyTorch 2.11.0 的 CPU 和 MPS 均通过简单的前向与反向测试。POT 0.9.7.post1 的 `ot.emd` 返回了预期传输计划和质量边缘。

## MSCFL 原版 Demo

本地上游仓库在 `external/MSCFL`，固定版本为 `66944d1d4fbe7a7b41cdc9396367538b3c1f325a`。上游默认剪枝器的三处 `.cuda()` 在 Apple Silicon 上会触发 CUDA 初始化错误。CPU 兼容补丁让这些张量保留输入张量的设备，剪枝及聚合公式沿用上游。

```bash
# 在需要重新获得基线时检出固定版本并应用补丁。
git clone https://github.com/TaiyakiOffical/MSCFL.git external/MSCFL
git -C external/MSCFL checkout 66944d1d4fbe7a7b41cdc9396367538b3c1f325a
git -C external/MSCFL apply ../../artifacts/mscfl-cpu-compat.patch
cd external/MSCFL
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=4 \
  ../../.venv-day1/bin/python -u MSCFL.py --dataset fmnist --device cpu \
  --first_train_ep 10 --epochs 5 --total_rounds 5 \
  --datadir "$HOME/.cache/torch/vision" --logdir ../../artifacts/mscfl-fmnist
```

| 内容 | 上游文件 |
| --- | --- |
| 本地预训练、调用剪枝、簇内聚合 | `client.py` |
| 创建通道和全连接掩码、结构化通道剪枝、非结构化权重剪枝 | `weightsPrune.py` |
| 掩码相似度、层次聚类、漂移模拟与重聚类 | `MSCFL.py` |
| 数据集适配和客户端数据划分 | `dataset.py`、`data_process.py` |
| 默认配置和参数 | `miscellaneous.py` |

## UCI-HAR 数据加载器与 HARCNN

`clusflot/har.py` 读取官方发布的 9 通道惯性信号，保留受试者 ID，并将活动标签转换为 `0–5`。`HARCNN` 使用两层一维卷积、池化和六类全连接输出。官方切分提供 7,352 个训练窗、2,947 个测试窗以及互不重叠的 21/9 位受试者。

[UCI 官方数据页](https://archive.ics.uci.edu/dataset/240/human%2Bactivity%2Brecognition%2Busing%2Bsmartphones)

```bash
.venv-day1/bin/python -m clusflot.har --archive data/uci-har.zip --device cpu
```

官方 ZIP 的 SHA-256 为 `c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031`。

## Day 2 ClusFLOT 闭环

实验数据集组合为 UCI-HAR、CIFAR-10 和 Digit5。Day 2 使用 UCI-HAR 验证核心训练闭环。

### 复现

复现本节的原始单域漂移验收时，请使用 [Day 2 归档源码](https://github.com/luwenhai623-code/ClusFLOT/releases/tag/day2)。在 Windows 的 Day 2 源码目录运行以下 PowerShell 命令。`--output` 要指向新的运行目录，既有划分清单会在校验后复用。

```powershell
$day1 = Join-Path $env:USERPROFILE 'ClusFLOT-Day1'
& "$day1\.venv-gpu\Scripts\python.exe" run_har_smoke.py `
  --archive "$day1\data\uci-har.zip" --device cuda `
  --manifest artifacts/day2/har_split.json --output artifacts/day2/har-rerun
```

固定种子为 42。将官方数据合并后，每位受试者独立按活动标签分层划分 80/20，共 30 个客户端、8,225 个训练窗及 2,074 个测试窗。`load_har_clients` 接受同一归档、种子及 `har_split.json`，用于各基线复用完全相同的索引。资源预算档位由实验设置分配。准确率是全体客户端训练后本地测试准确率的宏平均。

随机窗口划分用于闭环验收。对该种子的分割，在同一受试者内比较九个通道，2,074 个测试窗中有 1,940 个与一个训练窗共享完全相同的 64 采样点半窗。论文中的独立测试需要按记录段划分，并隔离跨边界的重叠窗口。

### 验收结果

| 项目 | RTX 5060 Ti 实测 |
| --- | --- |
| 结构化剪枝率 | 0、0.25、0.5、0.75。各档参数量分别为 8,070、4,902、2,502、870，保持 9 通道输入与 6 类输出。 |
| 权重范数 | 第 1 轮全部 30 客户端、90 个权重张量的对齐后与参考层范数之比为 0.854–1.101。 |
| 20 轮训练 | 第 10、11、20 轮全体客户端宏准确率分别为 63.37%、49.36%、70.85%。 |
| 标签漂移 | 第 10 轮结束后，9 个客户端的训练和本地测试标签同时循环平移一位。受影响组归一化代价均值由第 10 轮 0.02577 变为第 11 轮 0.02620，第 14 轮达 0.03381。|
| 检测与恢复 | 第 11 轮检测到 3/9，至第 13 轮累计检测到 6/9。受影响组本地训练后准确率由第 10 轮 63.91% 降至第 11 轮 14.83%，第 20 轮回升至 57.99%。受影响客户端的 14 次触发均保留原簇。构造的迁簇单测验证了候选选择及下一轮的代理权重 0.9、迁移年龄 0。|
| 服务端单轮耗时 | 全量刷新 0.566 秒（4 轮，含首轮热身和聚类）；剔除首轮后为 0.203 秒（3 轮）。仅复用缓存 0.100 秒（8 轮，0 次 EMD）。仅事件刷新 0.129 秒（8 轮）。计时包含下行调度和上传后的服务端处理。 |

前 10 轮无注入漂移，共触发 14 次。标签漂移注入后，未改标签的客户端触发 15 次。第 1 轮层次聚类得到 16、7、7 个客户端的三个簇。均匀且为正的 OT 耦合边际使当前通道映射的归一化分母为正。上述结果来自一次烟雾测试，受影响组在观察窗口内尚未回到漂移前准确率。

结果位于 `artifacts/day2/har-smoke/`。

- `rounds.csv` 保存 20 轮准确率、代价、触发数、迁簇数和计时。
- `clients.jsonl` 保存 600 条逐客户端观测，包括阈值、触发时各候选簇代价和 SAR 参数。
- `summary.json` 汇总权重范数、检测、恢复和计时。
- `config.json` 保存设备、种子、剪枝率、漂移客户端和训练配置。

可在 CPU 环境运行 `python -m unittest discover -s tests -v` 验证 OT 归一化、缓存复用及迁簇逻辑。

## Day 2 修订与多簇漂移测试

- 漂移分数取隐藏层平均 OT 代价与分类头残差的等权均值。分类头仅随上一隐藏层对齐输入通道，按参考分类头权重的 Frobenius 范数归一化，不新增分类头 EMD 求解。
- 监测阈值用过去五个分数的均值加两倍噪声尺度。噪声尺度取标准差、均值的 8% 和 `1e-6` 中的最大值。触发重置或实际迁簇后清空窗口，迁移年龄 0–2 的轮次暂停判定。
- 同轮只有一人触发时比较各现有簇的传输代价。两人及以上触发时，将所有上传模型对齐到共同参考空间，取对齐权重与同一参考模型之间的深层权重和分类头残差，再执行层次聚类。按成员最大重叠保留簇 ID，实际移动的客户端使用目标簇映射聚合。首轮热身仍用各客户端上传与起始模型的对齐差值。
- 三个初始标签域各 10 人。第 10 轮结束后，每个域里 3 人切换到已有的下一个标签域。初始聚类用 Hungarian 匹配评分，迁簇目标使用第 10 轮冻结的映射。标签域只用于客户端构造与评估。

```powershell
$day1 = Join-Path $env:USERPROFILE 'ClusFLOT-Day1'
& "$day1\.venv-gpu\Scripts\python.exe" run_har_smoke.py `
  --archive "$day1\data\uci-har.zip" --device cuda `
  --manifest artifacts/day2/har_split.json --output artifacts/day2-hotfix/har-rerun
```

在 RTX 5060 Ti 上，用同一份索引清单、实验入口、种子和三域切换轨迹分别运行了 20 轮。三个版本的初始聚类 Hungarian 匹配准确率均为 28/30（93.33%，ARI 0.8082）。第 10 轮冻结各域对应的目标簇。漂移时有一人已在目标簇，因此迁移成功率的分母为 8。

| 实测指标 | 原算法 | 对齐本地更新重聚类 | 共同参考残差重聚类（Hotfix） |
| --- | ---: | ---: | ---: |
| 第 11 轮检测到的漂移客户端 | 0/9 | 0/9 | 0/9 |
| 截至第 20 轮检测到的漂移客户端 | 1/9 | 6/9 | 4/9 |
| 静态阶段触发次数 | 1 | 0 | 0 |
| 注入后对照组触发次数 | 0 | 9 | 3 |
| 注入后对照组迁移次数 | 0 | 21 | 0 |
| 正确迁入冻结目标簇的客户端 | 0/8 | 0/8 | 0/8 |
| 第 20 轮漂移组宏平均准确率 | 38.63% | 50.97% | 38.81% |

Hotfix 共同参考版本的漂移组均值在第 11 轮从 0.08908 降到 0.07248，未出现预期尖峰。对齐本地更新的版本在第 12 轮把簇规模从 10/12/8 重分成 1/27/2。Hotfix 共同参考版本同轮保留 10/12/8，在第 12、13 轮均执行了重聚类。两种热修版本在冷却年龄小于 3 的轮次均无重复检测。首次检测和正确迁簇仍未达到验收预期。

`artifacts/day2-hotfix/` 保存三个版本的原始 `rounds.csv`、`clients.jsonl`、配置、汇总及 `comparison.json`。在 [Day 2 Hotfix tag](https://github.com/luwenhai623-code/ClusFLOT/tree/day2-hotfix) 的源码上应用 `aligned-local-delta.patch` 可复现诊断变体。原算法对照使用原始 Day 2 的 `clusflot/` 配合当前 `run_har_smoke.py`。

## Day 2 定向漂移复核

新版本沿用原有 UCI-HAR 划分、种子、剪枝率和三域标签切换轨迹。服务器使用同一源簇的 OT 耦合对齐下发和上传的子模型，取两者末两层参数差作为本地更新。簇方向使用当前簇模型相对固定初始参考模型的末两层参数差。监测分数等于传输代价与源簇方向余弦距离的均值。检测触发后，在已有簇中选择余弦相似度最高的目标簇。相似度并列时保留源簇。迁移上传在目标簇重新对齐后聚合。三个标签域和冻结映射用于数据构造及结果评分。

在同一 RTX 5060 Ti 上训练 20 轮，30 个客户端全参与。第 11 轮切换 9 位参与者的标签域。

| 验收项 | 实测 |
| --- | --- |
| 第 1–10 轮零触发 | 0 次，通过 |
| 第 11 轮检测至少 6/9 | 6/9，通过 |
| 第 20 轮前至少 6/8 进入冻结目标簇，且对照组零迁移 | 6/8，对照组 0 次，通过 |
| 第 20 轮漂移组准确率 | 定向版 49.02%，原算法 38.63%，差值 +10.39 个百分点 |

冻结映射取自第 10 轮结束后的簇分配。第 11 轮派发时已在目标簇的漂移客户端单独记录。其余客户端在第 11–20 轮实际进入目标簇时计入成功，每位至多计一次。六位成功迁移者均于第 11 轮进入目标簇，第 20 轮仍在目标簇。准确率取漂移组参与者的本地测试准确率宏平均，该项未预先指定数值门槛。随机窗口切分保留了前述的窗口重叠，本结果用于工程验证。

原始日志位于 `artifacts/day2-directional/har-smoke/`。[验收报告](artifacts/day2-directional/acceptance.json) 保存验收计数和逐人迁移轮次，[对照汇总](artifacts/day2-directional/comparison.json) 保存历史及定向版结果。

从源码目录复跑时，将 `--output` 指向新的目录。

```text
python run_har_smoke.py --archive data/uci-har.zip --manifest artifacts/day2/har_split.json --device cuda --seed 42 --rounds 20 --drift-after 10 --local-epochs 2 --batch-size 64 --lr 0.002 --output artifacts/day2-directional/har-rerun
```

## Day 3 UCI-HAR 基线对比

在统一的 UCI-HAR 划分、HARCNN 初始权重、本地训练预算和漂移轨迹下，ClusFLOT、SubFLOT、MSCFL、HeteroFL 与 FedRolex 分别完成静态和突变漂移实验。每组训练 40 轮，30 位客户端全参与，使用训练种子 42。ClusFLOT 第 40 轮的静态宏准确率为 79.58%，漂移场景中的漂移组宏准确率为 52.07%。

[实验协议与结果](artifacts/day3/README.md) · [准确率 CSV](artifacts/day3/comparison_seed42.csv) · [系统开销 CSV](artifacts/day3/system_seed42.csv) · [完整日志和可复现源码](https://github.com/luwenhai623-code/ClusFLOT/releases/tag/day3-seed42)

## Day 3 修订版复核

本次在同一块 RTX 5060 Ti 上复跑 ClusFLOT 静态与突变漂移各 40 轮，训练种子为 42。沿用 Day 3 的数据划分、初始模型、剪枝率和本地训练预算。原始五方法对照仍可从 [Day 3 Seed42 Release](https://github.com/luwenhai623-code/ClusFLOT/releases/tag/day3-seed42) 获取。

修订版第 21 轮正确迁入目标簇的人数为 8/8。漂移组第 40 轮宏准确率为 75.83%，原 ClusFLOT 为 52.07%。详细验收、原始对照和系统耗时见 [修订版记录](artifacts/day3-hotfix/README.md)。[下载完整源码和日志](https://github.com/luwenhai623-code/ClusFLOT/releases/tag/day3-hotfix-seed42)。

## Day 4 主实验

Day 4 对比五种方法，覆盖 UCI-HAR 的静态、突变和渐进漂移，以及 CIFAR-10 的静态特征域、特征漂移和静态标签偏斜。本包收录 50/50 个完整核验的实验单元。按场景报告客户端训练后宏准确率、配对服务端耗时、EMD 求解次数和数据完整性。

[实验协议与结果](artifacts/day4/README.md) · [逐种子表](artifacts/day4/report/per_seed.csv) · [种子汇总](artifacts/day4/report/aggregate.csv) · [完整性记录](artifacts/day4/report/integrity.csv) · [发布包](https://github.com/luwenhai623-code/ClusFLOT/releases/tag/day4)
