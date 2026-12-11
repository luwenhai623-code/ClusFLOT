# Day 3 修订版复核

保留原 Day 3 的五方法结果。本次复跑 ClusFLOT 静态与突变漂移各 40 轮。训练种子 42，协议种子 42，30 位客户端全参与。复用 UCI-HAR 数据、[划分清单](../day2/har_split.json)、初始模型、每客户端剪枝率和标签域。实验采用 Day 3 的 RTX 5060 Ti 和三次本地数据遍历预算。[完整实验协议](../day3/README.md)

## 修订内容

首轮层次聚类沿用拼接参数更新后的余弦相似度。随后漂移评分和迁移选择分别计算第二个卷积层、分类头的方向余弦，再取两层的等权均值。触发后对每个候选簇求解新的 OT，用同一候选映射投影上传模型和下发锚点，再计算该簇坐标内的更新方向。聚合复用胜出簇的对齐。命中缓存的下行及锚点只执行投影，省去重复评分。

## 验收结果

| 验收项 | 修订版实测 | 门槛 | 结果 |
| --- | ---: | ---: | --- |
| R21 正确迁入目标簇 | 8/8 | 至少 6/8 | 通过 |
| 漂移组 R40 宏准确率 | 75.8263% | 严格高于原 MSCFL 64.2086% | 通过 |
| 漂移场景 R40 全体宏准确率 | 78.2443% | 严格高于原 MSCFL 78.1574% | 通过 |
| 静态平均单轮服务端耗时 | 0.283494 秒 | <0.30 秒 | 通过 |
| 漂移平均单轮服务端耗时 | 0.284992 秒 | <0.30 秒 | 通过 |

第 20 轮结束后用 Hungarian 匹配冻结用于评估的映射（域 0→簇 0、域 1→簇 2、域 2→簇 1，28/30）。第 21 轮需迁移人数按该轮派发时的位置计算。已在目标簇的参与者单独计数。九位漂移客户端中有 8 位触发。对照组在第 21–40 轮共触发 31 次、迁移 1 次。真实标签域用于实验数据构造和迁移评分。接受标准使用未四舍五入的记录。

## EMD 与服务端墙钟时间

| 场景 | 方法 | 全部 40 轮平均秒数 | 除首轮后的平均秒数 | 40 轮 EMD 求解次数 |
| --- | --- | ---: | ---: | ---: |
| 静态 | ClusFLOT 修订版 | 0.283494 | 0.245605 | 614 |
| 静态 | ClusFLOT 原版 | 0.386452 | 0.350306 | 524 |
| 静态 | MSCFL 原对照 | 0.086287 | 0.086069 | 0 |
| 静态 | SubFLOT 原对照 | 0.323860 | 0.284649 | 4800 |
| 突变漂移 | ClusFLOT 修订版 | 0.284992 | 0.249145 | 722 |
| 突变漂移 | ClusFLOT 原版 | 0.392089 | 0.354767 | 532 |
| 突变漂移 | MSCFL 原对照 | 0.086351 | 0.086163 | 0 |
| 突变漂移 | SubFLOT 原对照 | 0.335502 | 0.295725 | 4800 |

墙钟时间包含下行准备与接收上传后的服务端处理。EMD 统计隐藏层实际求解次数。准确率和系统对照见 [comparison_seed42.csv](comparison_seed42.csv)，逐人迁移诊断和校验哈希见 [acceptance_seed42.json](acceptance_seed42.json)。这里记录一个训练种子的结果。随机 HAR 窗划分沿用原实验的重叠窗口条件。

## 复现

在 CUDA 环境中使用同一 UCI-HAR 归档和固定清单，输出到新的目录。原 Day 3 对照源码仍可从 [原发布页](https://github.com/luwenhai623-code/ClusFLOT/releases/tag/day3-seed42) 获取。

```powershell
foreach ($scenario in @("static", "drift")) {
  python run_har_bench.py --method clusflot --scenario $scenario --seed 42 --device cuda `
    --archive data/uci-har.zip --manifest artifacts/day2/har_split.json `
    --rounds 40 --local-epochs 3 --drift-after 20 --mscfl-pre-epochs 1 `
    --batch-size 64 --lr 0.002 --output artifacts/day3-hotfix-rerun
  if ($LASTEXITCODE -ne 0) { throw "Run failed: $scenario" }
}
```

[源码清单](source_manifest.json) 记录修订版源码及原始文件快照的位置。原始基础数据通过 UCI 或 Day 1 Release 获取。
