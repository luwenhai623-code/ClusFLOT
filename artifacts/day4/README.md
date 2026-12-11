# Day 4 主实验协议

同一实验单元比较 HeteroFL、FedRolex、MSCFL、SubFLOT 和 ClusFLOT。HAR 静态与突变漂移各用训练种子 42、43、44，HAR 渐进漂移与三个 CIFAR-10 场景各用训练种子 42。共 50 个方法、场景和种子组合。协议种子固定为 42，用于划分数据、分配剪枝率、确定初始域和漂移客户端。训练种子决定模型初始化和本地批次顺序。每轮由 30 个客户端全参与，每位客户端每轮训练 3 遍，共 40 轮。剪枝率为 0、0.25、0.5、0.75。MSCFL 的本地预算分为全宽预训练 1 遍和剪枝后训练 2 遍。

## UCI-HAR

沿用 [Day 2 固定划分](https://github.com/luwenhai623-code/ClusFLOT/blob/day3-seed42/artifacts/day2/har_split.json) 和 [UCI-HAR 官方发布](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)。合并官方两个窗口池，再按受试者和活动标签分层建立约 80/20 的本地训练与测试集，共 8,225 个训练窗和 2,074 个测试窗。重叠窗口可能共享信号片段，指标适用于这一固定窗口划分下的参与受试者。HARCNN 沿用两层一维卷积，输入为 9 路、每路 128 点的惯性信号，输出 6 类。Adam 学习率 0.002，批大小 64。

| 场景 | 处理 |
| --- | --- |
| 静态 | 三个标签域各 10 人。标签域 `j` 将活动标签 `y` 映射为 `(y+j) mod 6`，每位客户端全程保留初始域。 |
| 突变漂移 | 每个初始域中固定 3 人在第 20 轮结束后切换到域 `(j+1) mod 3`。第 21 轮起，九位客户端的本地训练与测试标签均用新域映射。信号、样本索引和其余客户端的域保持原样。 |
| 渐进漂移 | 使用相同的九位客户端及目标域。对每位漂移客户端的训练和测试窗口分别生成固定种子的排列。第 16、18、20、22、24 轮起，依次将该排列前 20%、40%、60%、80%、100% 的窗口改为新域标签。每个阶段保留上阶段已转换的窗口，样本数分别四舍五入。第 16–25 轮用于计算过渡期均值。五种方法均在同一台 Mac 上以 CPU FP32 运行。 |

静态与突变漂移的训练种子 42 沿用原发布的完整运行。四个基线来自 [`day3-seed42`](https://github.com/luwenhai623-code/ClusFLOT/releases/tag/day3-seed42)，ClusFLOT 来自 [`day3-hotfix-seed42`](https://github.com/luwenhai623-code/ClusFLOT/releases/tag/day3-hotfix-seed42)。训练种子 43 和 44 在 CUDA 环境中按相同的方法与源码标签对应关系复跑。渐进漂移使用 Day 4 的运行入口和源码。

## CIFAR-10

使用 [CIFAR-10 官方 Python 归档](https://www.cs.toronto.edu/~kriz/cifar.html) 的 50,000 张训练图与 10,000 张测试图。训练和测试分别分配给 30 位客户端，图像始终留在原始官方划分中。归档校验 MD5 为 `c58f30108f718f92721af3b95e74349a`，SHA-256 为 `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`。每种划分的分配哈希、逐类计数及归档哈希均由 `config.json` 保存。

- **特征静态与特征漂移。** 在训练和测试中分别按类别均匀分派样本。每个官方划分内，客户端样本总量至多相差一张。初始特征域为逆时针旋转 0°、90°、180°，各 10 位客户端。静态场景保留初始旋转。漂移场景从第 21 轮起，将每个域中的固定 3 人切换到下一个旋转域，180° 域的目标为 0°。训练与测试同时换旋转角度，类别与样本索引保持原样。
- **静态标签偏斜。** 每类抽取一个 30 维的 `Dirichlet(β=0.3)` 客户端配比，官方训练和测试分配复用同一配比。按最大余数取整后，分别在各自的官方分区内打乱并分派该类图像。所有图像保留原类别与 0° 方向。分配结果和必要的非空客户端补齐记录写入配置。
- **模型与数值路径。** CIFAR10CNN 使用四层 3×3 卷积，默认通道为 32、64、128、256。每层使用 ReLU，前三层之后做 2×2 最大池化，最后做全局平均池化和 10 类线性输出。所有方法使用相同的物理通道预算、Adam 学习率 0.002、批大小 128。CUDA 客户端统一使用 channels-last 张量、设备内索引取批、BF16 自动混合精度与 fused Adam。传输的模型参数为 FP32。
- **共享实测前缀。** `feature-pair` 对每个方法只执行一次第 1–20 轮。在第 20 轮结束复制服务端状态，从该状态分别完成静态分支和漂移分支的第 21–40 轮。两份日志共享首 20 轮准确率、事件、开销和实测时间。这段前缀代表同一条训练轨迹，样本数为一个训练种子。

## 指标和产物

`per_seed.csv` 按数据集、场景、方法、种子保存各单元结果，`aggregate.csv` 汇总种子均值和样本标准差，`paired_vs_clusflot.csv` 记录逐种子配对差值与比值的均值和样本标准差，以及胜出的种子，`integrity.csv` 标注完备性。表中 `r40_macro_accuracy` 与 `r40_shift_group_accuracy` 分别表示第 40 轮全体与漂移组的客户端等权宏平均。`pre_train` 指下发模型，默认准确率来自本地训练后的上传模型。突变恢复以第 20 轮漂移组准确率为参照，从第 21 轮搜索首次达到该水平的轮次。渐进恢复以第 15 轮为参照，从完全转换的第 24 轮开始搜索。`gradual_r16_r25_macro_mean` 与 `gradual_r16_r25_shift_group_mean` 汇总第 16–25 轮。准确率以 0–1 小数记录，带 `pp` 的差值单位为百分点，单种子记录的标准差留空。

系统表按客户端轮次报告上下行模型载荷（十进制 MB）、估算的训练卷积与线性层 MFLOPs、最大和平均峰值模型参数数目。MSCFL 的训练 FLOPs 按两阶段分别累加，上传计入打包通道掩码。服务端计时是 CPU 计算阶段的墙钟时间，即 `dispatch_s + receive_s`，涵盖准备模型、接收更新后的检测、对齐与聚合。客户端 GPU 训练、评估和实际网络耗时处于该计时边界之外。汇总同时报告包含与排除首轮的均值。EMD 计数记录隐藏层实际求解次数，墙钟比值按同一数据集、场景、种子的 SubFLOT 或其他基线服务端耗时除以 ClusFLOT 耗时。HAR 渐进与 CUDA 运行的客户端路径和硬件条件分别解读。`report.json` 的 `criteria` 记录预设比较口径。HAR 静态比较三种子的第 40 轮全体宏准确率，突变漂移比较三种子的第 40 轮漂移组宏准确率。CIFAR-10 按场景核对 SubFLOT 与 ClusFLOT 的平均服务端耗时比是否达到 2.5。

[Day 4 汇总](https://github.com/luwenhai623-code/ClusFLOT/tree/day4/artifacts/day4/report) 包含上述 CSV 及 `report.json`。[Day 4 发布页](https://github.com/luwenhai623-code/ClusFLOT/releases/tag/day4) 的 `ClusFLOT-Day4.zip` 提供原始运行文件，路径为 `artifacts/day4/<dataset>/<scenario>/<method>/seed-<seed>/`。每个单元保存 `config.json`、`rounds.csv`、`clients.jsonl` 和 `summary.json`。渐进漂移的 `clients.jsonl` 还记录逐轮 `shift_fraction`。

## 复现命令

下载两个历史 Release 的 ZIP，将源码分别解压至 `sources/day3-seed42` 和 `sources/day3-hotfix-seed42`。在 Day 4 仓库根目录准备两个官方数据归档和固定 HAR 划分清单。训练与评估使用配置所列 PyTorch 环境，CUDA 路径需要支持 BF16 的设备。以下示例使用 PowerShell，输出目录需要为空。

```powershell
$repo = (Get-Location).Path
$har = (Resolve-Path "data/uci-har.zip").Path
$harSplit = (Resolve-Path "artifacts/day2/har_split.json").Path
$harOutput = Join-Path $repo "artifacts/day4-reproduction/har"
$cifarOutput = Join-Path $repo "artifacts/day4-reproduction/cifar"
$methods = @("heterofl", "fedrolex", "mscfl", "subflot", "clusflot")

foreach ($method in $methods) {
  $source = if ($method -eq "clusflot") { "day3-hotfix-seed42" } else { "day3-seed42" }
  Push-Location (Join-Path $repo "sources/$source")
  try {
    foreach ($seed in @(42, 43, 44)) {
      foreach ($scenario in @("static", "drift")) {
        python run_har_bench.py --method $method --scenario $scenario --seed $seed --device cuda `
          --archive $har --manifest $harSplit --output $harOutput --rounds 40 --drift-after 20 `
          --local-epochs 3 --mscfl-pre-epochs 1 --batch-size 64 --lr 0.002
        if ($LASTEXITCODE -ne 0) { throw "HAR run failed: $method/$scenario/$seed" }
      }
    }
  } finally {
    Pop-Location
  }
}

foreach ($method in $methods) {
  python run_har_bench.py --method $method --scenario gradual --seed 42 --device cpu `
    --archive $har --manifest $harSplit --output $harOutput --rounds 40 --drift-after 20 `
    --local-epochs 3 --mscfl-pre-epochs 1 --batch-size 64 --lr 0.002
  if ($LASTEXITCODE -ne 0) { throw "Gradual HAR run failed: $method" }

  foreach ($scenario in @("feature-pair", "label-static")) {
    python run_cifar_bench.py --method $method --scenario $scenario --seed 42 --device cuda `
      --archive data/cifar-10-python.tar.gz --output $cifarOutput --rounds 40 --drift-after 20 `
      --local-epochs 3 --mscfl-pre-epochs 1 --batch-size 128 --lr 0.002 --beta 0.3
    if ($LASTEXITCODE -ne 0) { throw "CIFAR-10 run failed: $method/$scenario" }
  }
}

python -m clusflot.baselines.day4_report --root artifacts/day4-reproduction --strict
```

也可将种子 42 的历史运行原样放入 `artifacts/day4-reproduction/har/{static,drift}/<method>/seed-42/`，并在复跑循环中仅列 43 和 44。


## 实测快照

当前归档收录 50/50 个完整核验的实验单元。

| 数据集 | 场景 | 设备 | PyTorch / CUDA | 训练精度 | 已收录单元 |
| --- | --- | --- | --- | --- | ---: |
| cifar | feature-drift | NVIDIA GeForce RTX 5060 Ti | 2.9.1+cu128 / 12.8 | bf16_autocast_fp32_parameters | 5 |
| cifar | feature-static | NVIDIA GeForce RTX 5060 Ti | 2.9.1+cu128 / 12.8 | bf16_autocast_fp32_parameters | 5 |
| cifar | label-static | NVIDIA GeForce RTX 5060 Ti | 2.9.1+cu128 / 12.8 | bf16_autocast_fp32_parameters | 5 |
| har | drift | NVIDIA GeForce RTX 5060 Ti | 2.9.1+cu128 / 12.8 | fp32 | 15 |
| har | gradual | cpu | 2.11.0 / CPU 路径 | fp32 | 5 |
| har | static | NVIDIA GeForce RTX 5060 Ti | 2.9.1+cu128 / 12.8 | fp32 | 15 |

HAR 渐进漂移采用同一台 Mac 的 CPU。HAR 静态和突变漂移及 CIFAR-10 采用 RTX 5060 Ti 的 CUDA 环境。耗时比均来自同设备、同场景的配对运行。

| 数据集 / 场景 | 方法 | 有效种子数 | R40 全体宏准确率 | R40 漂移组宏准确率 |
| --- | --- | ---: | ---: | ---: |
| har / static | heterofl | 3/3 | 73.05% ± 1.46 个百分点 | 66.96% ± 1.24 个百分点 |
| har / static | fedrolex | 3/3 | 72.21% ± 1.07 个百分点 | 65.98% ± 2.26 个百分点 |
| har / static | mscfl | 3/3 | 77.84% ± 0.48 个百分点 | 65.92% ± 3.63 个百分点 |
| har / static | subflot | 3/3 | 60.08% ± 2.61 个百分点 | 57.11% ± 3.67 个百分点 |
| har / static | clusflot | 3/3 | 78.38% ± 2.22 个百分点 | 75.94% ± 5.34 个百分点 |
| har / drift | heterofl | 3/3 | 72.41% ± 1.60 个百分点 | 64.21% ± 3.12 个百分点 |
| har / drift | fedrolex | 3/3 | 71.68% ± 1.36 个百分点 | 62.32% ± 1.37 个百分点 |
| har / drift | mscfl | 3/3 | 78.26% ± 0.97 个百分点 | 65.46% ± 1.41 个百分点 |
| har / drift | subflot | 3/3 | 59.40% ± 2.36 个百分点 | 55.65% ± 2.27 个百分点 |
| har / drift | clusflot | 3/3 | 77.98% ± 1.45 个百分点 | 73.76% ± 2.38 个百分点 |
| har / gradual | heterofl | 1/1 | 72.78% | 63.14% |
| har / gradual | fedrolex | 1/1 | 70.22% | 61.45% |
| har / gradual | mscfl | 1/1 | 78.05% | 62.49% |
| har / gradual | subflot | 1/1 | 56.83% | 52.81% |
| har / gradual | clusflot | 1/1 | 82.00% | 76.54% |
| cifar / feature-static | heterofl | 1/1 | 52.66% | 48.77% |
| cifar / feature-static | fedrolex | 1/1 | 52.52% | 50.27% |
| cifar / feature-static | mscfl | 1/1 | 51.83% | 49.77% |
| cifar / feature-static | subflot | 1/1 | 31.99% | 27.80% |
| cifar / feature-static | clusflot | 1/1 | 27.73% | 22.93% |
| cifar / feature-drift | heterofl | 1/1 | 52.65% | 49.91% |
| cifar / feature-drift | fedrolex | 1/1 | 52.60% | 50.57% |
| cifar / feature-drift | mscfl | 1/1 | 52.72% | 49.64% |
| cifar / feature-drift | subflot | 1/1 | 31.65% | 27.94% |
| cifar / feature-drift | clusflot | 1/1 | 28.18% | 24.00% |
| cifar / label-static | heterofl | 1/1 | 76.58% | 无漂移组 |
| cifar / label-static | fedrolex | 1/1 | 74.19% | 无漂移组 |
| cifar / label-static | mscfl | 1/1 | 74.97% | 无漂移组 |
| cifar / label-static | subflot | 1/1 | 58.28% | 无漂移组 |
| cifar / label-static | clusflot | 1/1 | 58.63% | 无漂移组 |

准确率表以单元内的客户端等权宏平均为基础。均值与样本标准差只使用已完成的种子。

### HAR 三种子比较

| 场景 | 对照 | ClusFLOT 减对照均值（百分点） | 胜出种子数 / 配对种子数 | 三种子准则 |
| --- | --- | ---: | ---: | --- |
| static | heterofl | +5.329 | 3/3 | 达到 |
| static | fedrolex | +6.175 | 3/3 | 达到 |
| static | mscfl | +0.540 | 2/3 | 达到 |
| static | subflot | +18.306 | 3/3 | 达到 |
| drift | heterofl | +9.549 | 3/3 | 达到 |
| drift | fedrolex | +11.436 | 3/3 | 达到 |
| drift | mscfl | +8.301 | 3/3 | 达到 |
| drift | subflot | +18.112 | 3/3 | 达到 |

### HAR 渐进漂移（种子 42，Mac CPU）

| 方法 | R15 漂移组 | R16 漂移组 | R16–25 全体均值 | R16–25 漂移组均值 | R40 漂移组 |
| --- | ---: | ---: | ---: | ---: | ---: |
| heterofl | 60.45% | 47.84% | 63.57% | 49.57% | 63.14% |
| fedrolex | 60.90% | 47.36% | 61.87% | 47.49% | 61.45% |
| mscfl | 53.31% | 45.31% | 63.68% | 42.04% | 62.49% |
| subflot | 47.53% | 37.57% | 49.71% | 36.44% | 52.81% |
| clusflot | 51.88% | 46.12% | 64.22% | 43.44% | 76.54% |

### CIFAR-10 服务端效率

| 场景 | SubFLOT / ClusFLOT 墙钟比 | SubFLOT / ClusFLOT EMD 次数比 | 墙钟比 ≥2.5 |
| --- | ---: | ---: | --- |
| feature-static | 1.216× | 9.412× | 未达到 |
| feature-drift | 1.179× | 9.266× | 未达到 |
| label-static | 1.283× | 9.412× | 未达到 |

### CIFAR-10 首轮对齐核验

| 场景 | 观测张量数 | 对齐后 / 参考范数最小值 | 对齐后 / 参考范数最大值 |
| --- | ---: | ---: | ---: |
| feature-static | 150 | 0.839454 | 1.259044 |
| feature-drift | 150 | 0.839454 | 1.259044 |
| label-static | 150 | 0.841434 | 1.238103 |

逐层、逐剪枝率与交叉分组的实际范围见 [对齐核验表](report/cifar_alignment.csv)。该核验校对首轮的形状、范数和比值。

[完整性表](report/integrity.csv) · [配对比较表](report/paired_vs_clusflot.csv) · [源码和运行来源](source_manifest.json)
