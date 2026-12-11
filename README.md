# ClusFLOT Day 1

## Tailscale Windows 运行环境

验收设备为 `DESKTOP-NM27MV9`，使用独立项目目录 `C:\Users\10152\ClusFLOT-Day1`。在该目录中，`external/MSCFL` 保留上游提交 `66944d1d4fbe7a7b41cdc9396367538b3c1f325a`，`data/fashion` 和 `data/uci-har.zip` 保存公开数据，`.venv-gpu` 使用 Python 3.11、PyTorch 2.9.1 + CUDA 12.8、torchvision 0.24.1 和 POT 0.9.7.post1。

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

在 Windows 的 Day 2 源码目录运行以下 PowerShell 命令。`--output` 要指向新的运行目录，既有划分清单会在校验后复用。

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
