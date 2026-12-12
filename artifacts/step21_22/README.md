# Step 21–22 复核说明

最终报告见 [report.md](report.md)，完整性记录见 [integrity.json](integrity.json)。本目录包含实验和分析代码、冻结的索引和配对锁、原始逐轮与逐客户端日志、统计表和图。原始传感器信号、原始 CIFAR 图像和 GPU 设备 UUID 未打包。

## 不训练的复核

在解压目录内运行以下命令。校验器仅使用 Python 标准库，重建报告需要 Python 3.11 和 NumPy。建议先校验文件，再在副本中重建报告，避免不同 Python 版本的序列化差异影响下次校验。

```sh
python verify_bundle.py
python report21.py
```

- `results/trace` 是六次浮点诊断。张量证据包括逐点 SHA-256、变化元素数和最大绝对差，不含原始梯度张量。
- `results/selection/selection.json` 保存选择规则、24 份验证轨迹的摘要哈希和各自的验证分数。验证阶段使用 `locks/har/validation.json`，验证日志内的通用评估字段指验证数据。
- 其余目录名形如 `cifar-r1-clusflot-min`。每条轨迹附 config.json、clients.jsonl、rounds.csv 和 summary.json。每行 JSON 对应一个全局轮次，clients 字典只记录本轮参与者。相同前缀在各自文件中重复保留，便于独立分析。共享状态用哈希核验，复现实验时需要重新生成 R20 内存快照。
- `tables/per_replicate.csv` 的准确率为 0–100。总体配对差由左侧减右侧，准确率差为百分点。计时为秒。分表有些采用 0–1 比例，详见列名与报告。主表中部分参与按轮内参与者等权，未参与的设备不会当成错误样本。`partial_*` 另列最近一次可用观测。
- `tables/per_round.csv` 的 source_run 和 reused 标识共享前缀，`actual_emd` 在每个原始 rounds.csv 中单独列出。所有 40 轮汇总都计入自己的完整前缀开销。浮点诊断额外拦截梯度，不并入系统计时。
- `tables/route_summary.csv` 使用 R20 对应关系。scope=strict 剔除多重最优解造成的模糊目标。`tables/detector_points.csv` 的 matched 系列仅在冻结的训练信号上调整读出点，不会改变后续状态、代理或报告准确率。

## 变体字典

| 变体 | 干预 |
| --- | --- |
| base | 从 R21 开始保持原方向性选择。无选簇机制的方法直接运行基准 |
| min / stay | 从同一个 R20 后状态切换为最小残差 / 留在原簇 |
| static | 对应的 HAR 不漂移轨迹 |
| direction / residual | 从 R1 使用纯方向 / 纯残差检测 |
| eqcomposite / eqdirection / eqresidual | 固定匹配后的 κ 自 R1 起完整重训，参数和训练端依据在 results/operating/points.json |
| global | R1 首层由档内中心化改为全局中心化 |
| val00 / val01 / val10 / val100 | 训练内 λ 网格，分别为 0、0.01、0.1、1 |
| sgd01 / sgd100 | 训练内额外诊断，不参与网格选择 |
| late | R22 突变，R21 只发生常规计划刷新及可能的自发告警 |
| partial / wall | 每轮 18 人，分别按个人参与次数 / 全局轮次推进时钟 |
| two | R16 与 R26 分别切换 4 人与 5 人 |

## 重新训练

另建不含 results、tables 和生成报告的副本，保留所有输入锁。在同一 CUDA 工作站的 Python 3.11 环境依次运行下列命令，把两个归档路径替换成原数据包所在位置。硬件和软件核验会拒绝不同设备，跨设备复现实验需要显式另设环境记录。严格复现环境见 requirements-day4-cuda.txt。命令按 Windows cmd 给出。

```bat
mkdir results
python -u trace21a.py --cifar CIFAR_ARCHIVE > results\a.log 2>&1
python -u worker21.py --har HAR_ARCHIVE > results\b.log 2>&1
python -u run21.py --cifar CIFAR_ARCHIVE --har HAR_ARCHIVE > results\c.log 2>&1
python -u extra21.py --cifar CIFAR_ARCHIVE --har HAR_ARCHIVE > results\d.log 2>&1
python -u matched21.py --cifar CIFAR_ARCHIVE --har HAR_ARCHIVE > results\e.log 2>&1
python report21.py
```

正式运行前可用 `python -m unittest discover -s . -p "test_*.py"` 做合成上传检查。程序不联网。CIFAR 三个分配向量及原始工作站的运行库哈希在 locks/cifar，HAR 切分审计和三次名单在 locks/har。训练与评估的分界见 har_data.py、worker21.py 与 run21.py。

reference19 仅用于检查 CIFAR 主轨迹的逐轮可复现性，包含 Step 19 原始表的只读副本和当时的文件哈希。results/probe* 仅包含计算检测器可行阈值所需的训练侧信号，不包含测试评估。
