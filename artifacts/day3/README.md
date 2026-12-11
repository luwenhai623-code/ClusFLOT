# Day 3 UCI-HAR 基线对比

## 数据和训练协议

比较 ClusFLOT、SubFLOT、MSCFL、HeteroFL 和 FedRolex。每种方法分别运行静态与突变漂移场景，共 10 个实验单元。本轮结果来自单个训练种子，用于核对同一协议下的性能和开销，尚无跨种子误差范围。

- **数据划分。** 使用 [UCI-HAR 官方数据](https://archive.ics.uci.edu/dataset/240/human%2Bactivity%2Brecognition%2Busing%2Bsmartphones) 的九路惯性信号。将官方训练与测试窗口依次合并，每位受试者按活动标签分层划分约 80/20，得到 30 个客户端、8,225 个训练窗和 2,074 个测试窗。所有方法复用 [Day 2 划分清单](../day2/har_split.json)。相邻窗口原有 50% 重叠，随机窗口划分可能使训练窗与测试窗共享信号片段。这里评估参与受试者的个性化表现，独立时段或未见受试者泛化另需验证。
- **固定的协议种子。** 数据划分、各客户端的剪枝率、初始标签域与漂移客户端均由 `protocol_seed=42` 确定。训练种子 `--seed` 单独控制模型初始化与本地批次顺序。本轮使用训练种子 42，同一训练种子的各方法共用相同初始权重。本地批次种子为 `seed + 100 * round_id + client_id`。
- **训练预算。** 每轮全部 30 位客户端参与，共 40 轮。全宽 HARCNN 包含两层一维卷积，通道数为 32 和 64，保留 9 路输入、128 点窗口和 6 类输出。卷积通道剪枝率使用 `{0, 0.25, 0.5, 0.75}`，对应 8,070、4,902、2,502、870 个模型参数。每轮本地 3 个数据遍历，Adam 学习率为 0.002，批大小为 64。MSCFL 的 3 次遍历分成 1 次全宽预训练和 2 次剪枝后训练，两阶段之间重新初始化 Adam。
- **静态和漂移。** 三个初始标签域各含 10 位客户端。域编号为 `j = 0, 1, 2` 时，活动标签 `y` 映射为 `(y + j) mod 6`。静态场景全程保留初始标签域。漂移场景在第 20 轮结束后，每个域各 3 位客户端切换到域 `(j + 1) mod 3`。第 21 轮起，这 9 位客户端的训练与本地测试标签均按新域映射。21 位对照客户端保持原域，惯性信号和样本索引全程固定。服务端处理上传模型、样本数及 MSCFL 所需的通道掩码，实验标签域用于构造数据、评估和日志。

## 基线及统一调整

| 方法 | 此实验中的实现与调整 |
| --- | --- |
| HeteroFL | 固定嵌套前缀切片，逐坐标对实际提供该位置的客户端按样本数加权。使用统一 HARCNN 与普通交叉熵，省去原论文中的静态批归一化、Scaler 及非 IID 设置中的类别掩蔽。 [原论文](https://arxiv.org/abs/2010.01264) |
| FedRolex | 第一轮从坐标 0 开始，随后每轮在各隐藏层循环平移一位，按坐标聚合实际上传的参数，保留未覆盖坐标。原论文主设置采用客户端等权选择性平均。本实验采用样本加权，卷积结构、归一化与优化器遵循共同协议。 [原论文](https://proceedings.neurips.cc/paper_files/paper/2022/hash/bf5311df07f3efce97471921e6d2f159-Abstract-Conference.html) |
| MSCFL | 下发全宽簇模型，客户端做一遍预训练和 L1 结构化通道剪枝，再训练紧凑模型。使用两层卷积通道掩码的较小部分重叠相似度、三簇完全链接层次聚类及簇内坐标均值。连续掩码的 Hamming 距离超过前一距离的 1.1 倍时触发重聚类。适配使用 HARCNN 的通道掩码，替代上游卷积掩码和全连接非结构化掩码组合。统一漂移时序、剪枝率与训练预算。 [原论文](https://ojs.aaai.org/index.php/AAAI/article/download/39952/43913) · [上游实现](https://github.com/TaiyakiOffical/MSCFL) |
| SubFLOT | 单一全宽服务端模型，使用上一轮客户端代理、0.5 融合权重及按剪枝率缩放的 SAR。每轮独立求解下行 OTP 与上行 OTA。OTA 将客户端输入轴用前一层的反向耦合投到全局坐标，再求客户端到全局的欧氏代价最优传输，遵循原论文 §3.4。使用统一 HARCNN、按样本数聚合。 [原论文](https://openaccess.thecvf.com/content/CVPR2026/papers/Jiang_Submodel_Extraction_for_Efficient_and_Personalized_Federated_Learning_via_Optimal_CVPR_2026_paper.pdf) |
| ClusFLOT | 使用 Day 2 的方向匹配版本。首轮按对齐的本地更新对客户端做三簇层次聚类。此后以传输代价与方向余弦距离的均值监测漂移。阈值为过去 5 个观测的均值加 2 倍噪声尺度，噪声尺度取标准差、均值的 8% 和 `1e-6` 三者最大值。按 5 轮周期刷新 OT。触发时按方向相似度从现有簇中选择，重置后的下一轮将簇模型融合权重从 0.5 提升到 0.9，并调整 SAR 正则强度。用实际目的簇的耦合对齐后再聚合。 |

## 指标

- **准确率。** 先计算每位客户端在其本地测试集上的准确率，再对客户端取等权平均。`pre` 针对本轮收到的模型，`post` 针对本地训练完成并准备上传的模型。主表默认为 `post`。MSCFL 的训练前评估使用全宽簇模型，训练后评估使用紧凑子模型。第 21 轮分别报告训练前和训练后准确率，恢复轮指漂移组训练后准确率首次重新达到其第 20 轮水平的轮次。漂移触发数与迁移数为日志中的事件次数，同一个客户端可以贡献多次。
- **通信。** 以模型张量元素数乘数据类型字节数，分别计入下行与上行。MSCFL 上行另计两层卷积的打包掩码，共 12 字节。统计为逻辑载荷，省去序列化、传输协议、控制元数据和网络测时。
- **计算与模型大小。** 客户端 FLOPs 为卷积和线性层训练的分析估算，每次乘加计 2 FLOPs。计前向和权重梯度，输入需要梯度的层另计输入梯度。MSCFL 按实际输入样本数分别累计全宽与剪枝阶段。估算范围限于上述层的乘加。每个客户端轮次的峰值模型参数量取下载模型和上传模型参数数目的最大值，按全局最大值与客户端轮次均值汇总，用作模型参数存储的代理指标。
- **服务端耗时。** 记录模型下行准备与接收上传后处理的墙钟时间之和，另报排除首轮的均值。计算加速比时，将比较方法的平均服务端耗时除以 ClusFLOT 的对应耗时。客户端训练、测评和网络传输处于该计时范围之外。EMD 计数按实际求解的隐藏层耦合统计。

## 复现和产物

在仓库根目录运行下列 PowerShell 命令。先装好与运行平台匹配的 PyTorch、NumPy、SciPy、scikit-learn 和 POT，并将 UCI 官方归档保存为 `data/uci-har.zip`。复用仓库中的分割清单。CUDA 与 CPU 都可运行，跨设备的服务端耗时应分别比较。选择新的输出目录可保留已发布的原始日志。

```powershell
foreach ($scenario in @("static", "drift")) {
  foreach ($method in @("heterofl", "fedrolex", "mscfl", "subflot", "clusflot")) {
    python run_har_bench.py --method $method --scenario $scenario --seed 42 --device cuda `
      --archive data/uci-har.zip --manifest artifacts/day2/har_split.json `
      --rounds 40 --local-epochs 3 --drift-after 20 --mscfl-pre-epochs 1 `
      --batch-size 64 --lr 0.002 --output artifacts/day3-reproduction
    if ($LASTEXITCODE -ne 0) { throw "Run failed: $scenario/$method" }
  }
}
python -m clusflot.baselines.report --output artifacts/day3-reproduction --seed 42
```

正式汇总位于 [本目录](.)，包括 `comparison_seed42.csv/.json` 与 `system_seed42.csv/.json`。[`day3-seed42` 发布页](https://github.com/luwenhai623-code/ClusFLOT/releases/tag/day3-seed42) 的 `ClusFLOT-Day3-Seed42.zip` 提供完整原始结果，每个场景、方法与训练种子下保存 `config.json`、`rounds.csv`、`clients.jsonl`、`summary.json`。配置包含硬件和软件版本、初始模型哈希、归档与划分哈希、客户端预算和标签域分配。

`source_manifest.json` 记录训练源码和归档的 SHA-256。包含复现环境、完整观测与校验结果的文件见发布包。

## 训练种子 42 实测

| 方法 | 静态 R40 宏准确率 | 漂移 R20 漂移组 | 漂移 R21 漂移组 | 漂移 R40 漂移组 | 漂移 R40 宏准确率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| HeteroFL | 74.34% | 63.70% | 61.25% | 63.68% | 73.27% |
| FedRolex | 71.02% | 60.22% | 53.96% | 60.84% | 70.12% |
| MSCFL | 78.22% | 61.23% | 38.98% | 64.21% | 78.16% |
| SubFLOT | 57.25% | 48.37% | 32.34% | 53.69% | 57.67% |
| ClusFLOT | 79.58% | 62.61% | 21.75% | 52.07% | 73.39% |

表内为本地训练后准确率。训练前的第 21 轮准确率、相对第 20 轮的下降和恢复轮次见 [准确率表](comparison_seed42.csv)。

### 冻结目标簇诊断

种子 42 的第 20 轮 Hungarian 匹配为 28/30，评估映射为 域 0→簇 0、域 1→簇 2、域 2→簇 1。真实域及该映射仅用于评估迁移。第 21 轮检测并移动了 8/8 位需要迁移的客户端。2 位（11、29）进入目标簇。其余 6 位第 40 轮仍在目标簇之外。其中 6 位一直留在第 21 轮选定的簇。客户端 22 在切换时已处于目标簇，一直保留到第 40 轮。这六人的真实目标均排第二。所选簇与真实目标的余弦相似度差为 0.00534–0.02945。漂移阶段对照组触发 24 次，实际迁移 0 次。

## 系统开销与计时

| 场景 | ClusFLOT 对 MSCFL 下行节省 | ClusFLOT 对 MSCFL 卷积/线性训练 FLOPs 节省 | MSCFL / ClusFLOT 服务端耗时 | SubFLOT / ClusFLOT EMD 次数 | SubFLOT / ClusFLOT 服务端耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 静态 | 47.39% | 23.76% | 0.22× | 9.16× | 0.84× |
| 突变漂移 | 47.39% | 23.76% | 0.22× | 9.02× | 0.86× |

完整的客户端上下行 MB、训练 MFLOPs、模型参数峰值与服务端耗时见 [系统表](system_seed42.csv)。[核验记录](integrity.json) 对照了全部客户端观测和轮次记录。
