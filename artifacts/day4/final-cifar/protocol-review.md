# Day 4 CIFAR-10 冻结协议审阅

本文件是运行前的代码与计量审阅，不是结果验收。范围为锁定后的 Step 15 配置、五方法的统一数据/训练预算、`feature-pair` 分支复用及日志统计口径。未改变生产算法，未启动 GPU 实验。五方法 CPU 分支等价测试通过，未发现阻止收官运行的问题。

## 冻结配置及执行参数

共同主干为四层 `CIFAR10CNN`，全宽 `32 → 64 → 128 → 256`，每层卷积后 `GroupNorm(1, C, affine=False, eps=1e-5)`；首层 RGB 输入和十类输出维度不剪枝。30 个客户端全参与，剪枝率 `0 / 0.25 / 0.50 / 0.75` 的人数分别为 `8 / 8 / 7 / 7`。不启用 Local BN、数据增强、梯度诊断或额外预热。

所有运行明确传入下列共同参数，避免依赖当前默认 Adam 或默认 SGD 学习率：

```text
--device cuda --seed 42 --rounds 40 --drift-after 20
--local-epochs 3 --mscfl-pre-epochs 1 --batch-size 128
--optimizer sgd --lr 0.01 --groupnorm --beta 0.3
```

SGD 代码常量为 `momentum=0.9, weight_decay=0.0005`，本地每次训练新建优化器。CUDA 路径统一使用 BF16 autocast、FP32 参数、确定性 cuDNN、单 CPU Torch 线程和相同按设备索引的批处理路径。客户端本地打乱种子为 `42 + 100 * round + client_id`。数据划分的 `protocol_seed=42` 固定；模型训练种子也为 42。

每方法运行一次 `--scenario feature-pair` 和一次 `--scenario label-static`。`feature-pair` 生成两个完整场景归档；旋转漂移从 R21 开始。`label-static` 使用 Dirichlet `beta=0.3`，无漂移。输出路径由启动器指定，不能覆盖既有实验。

| 方法 | 额外参数 | 保持的方法差异 |
| --- | --- | --- |
| HeteroFL | 无 | 固定前缀下发，样本数加权的坐标聚合，alpha=1，无 SAR |
| FedRolex | 无 | 每轮各层滚动一步，样本数加权的坐标聚合，alpha=1，无 SAR |
| MSCFL | `--mscfl-pre-epochs 1` | 完整模型下发；全宽 1 epoch + 剪后 2 epochs；L1 通道掩码、COUNTTARGET、complete HC、Hamming 重聚类；无 SAR |
| SubFLOT | `--sar-lambda 0.01` | 单全局模型、alpha=0.5、每轮独立完整 OTP/OTA、标准 SAR；保留其稠密投影 |
| ClusFLOT | `--sar-lambda 0.01 --alpha 0.7 --warmup-rounds 1 --embedding-c --active-conv1-direction --cluster-mean-direction` | R1 Embedding C + Ward；Sparse OTA；按需 OT；活跃坐标 `(conv1, conv4, classifier)` 等权余弦；当前簇均值方向；alpha_reset=0.9 |

`--alpha` 是 ClusFLOT 专用参数；不要把 0.7 传给 SubFLOT。`--sar-lambda 0.01` 只传给两种 OT 方法，其余方法实际 SAR 系数为 0。ClusFLOT 的 Embedding C 是每支路单位化后的等权拼接，不能开启 `embedding-classifier-only / width-centering / layerwise-centering / bias-rms-embedding / embedding-panel` 旧诊断模式。

这是统一主干与优化器下的基线适配比较，应继续公开适配差异，不宣称逐字复现所有原论文配置：FedRolex 在本框架采用样本加权；MSCFL 使用结构化通道掩码替代上游分别处理的通道/非结构化 FC 掩码，并采用可用坐标的客户端等权平均。MSCFL 聚合保留未覆盖坐标并过滤非有限值；不是只平均“所有客户端掩码的交集”。这些均为冻结前既有实现，本次不修改。

## `feature-pair` 等价性与时间口径

`run_cifar_bench.py` 先跑 static。在 R20 结束后，`run_har_bench._write_run` 深拷贝完整服务器状态；static 继续 R21–40。随后 drift 从该 R20 副本继续 R21–40，并把已完成的 R1–20 原始记录写入其归档。

本地 shuffle 使用显式客户端/轮次种子；模型无 Dropout，输入无随机增强，优化器状态不跨轮保存。因而执行 static 后半段不会改变 drift 后半段的随机输入。深拷贝包含缓存、代理、聚类、历史监测窗口和掩码，不会在两条分支间共享可变状态。

新增验证 `tests/test_feature_pair_protocol.py`：对五个方法使用小型四层 GN CNN、四档宽度、4 轮、R2 分叉；比较独立 static/drift 与 paired static/drift 的所有客户端记录、最终模型哈希及 EMD 总数，并验证 drift 不改变 static 终态。执行：

```text
.venv-day1/bin/python -m unittest tests.test_feature_pair_protocol -v
Ran 1 test in 3.993s — OK（五个方法子用例）
```

该 CPU 检查验证分支控制逻辑与状态隔离，不替代实际 GPU 归档的完整性核查；墙钟时间本就不要求逐值相等。

每场景的 40 轮逻辑开销可独立报告，包括共同 R1–20。两份 feature 日志的前 20 轮时间是同一次测量的复用，不能作为两次独立计时观测或相加为物理 campaign 总耗时。每方法 feature-pair 实际训练 60 轮（相对独立两次 80 轮省 25%），再加 label 40 轮为 100 轮；五方法实际 500 轮，归档逻辑 600 轮（总体省 16.7%）。对应实际/逻辑客户端训练记录为 15,000 / 18,000。

## 准确率、检测和迁移解释

`macro_accuracy_pre` 是当轮下发后、本地训练前的客户端等权测试准确率；`macro_accuracy` 是当轮本地训练后的准确率。漂移组同样客户端等权，R40 按 rho 的表在每个档内等权。所有准确率保留 [0,1] 原始值，展示时乘 100；差值使用百分点。

MSCFL 的 Pre 评估完整下发模型，Post 评估剪枝后的轻量模型，rho>0 时两者容量不同。因此不能把 MSCFL 的 Post−Pre 全部解释为相同模型的本地适配收益。其他方法 Pre/Post 容量相同。

R21 的 Pre 和 Post 都在服务器收到该轮更新之前测量；R21 检测/迁移影响 R22 的下发，不应将 R21 Post 称为迁移后的恢复表现。

检测器必须分方法核查：

- ClusFLOT：之前五个监测值形成门限 `mean + 2 * max(std, 0.08 * mean, 1e-6)`；`migration_age >= 3` 且有门限才有检测机会；触发后清空历史并冷却。报告全客户端轮次事件率与可检测机会事件率两种分母。
- MSCFL：R1 无前掩码；R2 有 Hamming 距离但尚无门限；R3 起门限为 `1.1 * previous_round_hamming_distance`，当前距离大于门限即触发。这是固定倍数规则，不是 ClusFLOT 滑窗规则。rho=0 的全保留掩码不变，Hamming 恒为 0。
- MSCFL 任一触发会全网重聚类，未触发客户端也可能换簇。触发事件、重聚类和实际迁移须分别列出。持久簇 ID 由旧/新分配最大重叠匹配保持，不将裸 HC 标签重编号计为迁移。
- HeteroFL / FedRolex / SubFLOT 无漂移检测与迁移机制。对应检测率、误报率、精准迁移列应为 `N/A`，不能用实现日志中的 `False` 宣称零误报的检测器优势。

全静态场景可报告 flags/1200；feature-drift 的静态期为 R1–20 共 600 客户端轮次，漂移后未漂移对照组为 R21–40 共 420 客户端轮次。R21 检出分母为 9 个真实漂移客户端。需换簇者和已在目标簇者必须按固定的漂移前簇↔域匹配规则计算，并保存匹配表、个体 ID 和分母；不能把 9 个漂移者自动当作 9 个必须迁移者，也不能用 R40 最优重命名回溯改变目标。

## 系统计量范围

`server_s = dispatch_s + receive_s`。下发计时只包围每客户端服务器 dispatch，接收计时只包围整轮 `finish_round`，不重复包含本地训练。日志、数据准备、分支 deepcopy 和结果文件写入不在该计时内。返回 CPU 模型和评估 `.item()` 同步发生在接收计时前。`client_s` 包括本地训练及 Pre/Post 评估等工作，不是纯训练秒数。

所有方法在同一设备顺序运行；不要并行争用 CPU/GPU 来采集可比较墙钟。速度比用同场景 `mean(SubFLOT server_s) / mean(ClusFLOT server_s)`，同时给出 dispatch 与 receive 均值。EMD 数是每层实际求解计数，不等于总 OT 路径耗时，也不包含 Hungarian 指派次数。

SubFLOT 的四层每客户端每轮下行 4 次 + 上行 4 次 EMD，即 240 次/轮、9,600 次/40 轮场景。HeteroFL / FedRolex / MSCFL 均为 0。ClusFLOT 随缓存刷新和触发而变，需从完整日志求和，不固定预期获益。

通信是原始模型张量逻辑字节数，FP32 参数计 4 字节。MSCFL 上传额外 480 位通道掩码，即 60 字节；不计序列化、协议头、传输握手或模拟器元数据。用十进制 MB=`bytes/1e6`，明确“单客户端平均每轮”与“全网每轮总量”。

| rho | 轻量模型参数量 | 模型字节数 | Conv/Linear 训练 FLOPs/样本 |
| --- | ---: | ---: | ---: |
| 0 | 390,986 | 1,563,944 | 88,488,960 |
| 0.25 | 220,666 | 882,664 | 50,441,472 |
| 0.50 | 98,730 | 394,920 | 23,010,816 |
| 0.75 | 25,178 | 100,712 | 6,196,992 |

`peak_model_params` 是每客户端下发/上传模型两者的参数量最大值，不是实测 GPU 显存、进程驻留量或全部模型副本+优化器+激活总和。轮级日志同时给出客户端平均与全网客户端最大值；由于存在 rho=0 客户端，五方法的后一个最大值均为 390,986。系统收益应报告平均客户端峰值模型参数或分 rho 数值，不能把共同的全网最大值误称减少。

训练 FLOPs 为 Conv/Linear 乘加解析估计：首层计前向与权重梯度，后续计前向、权重梯度及输入梯度。明确排除 GroupNorm、偏置、池化、激活、CE/SAR、优化器、掩码选择与评估。MSCFL 为全宽 FLOPs×1 epoch 样本数 + 子模型 FLOPs×2 epochs 样本数；其他方法为子模型 FLOPs×3 epochs 样本数。此列不得简称实测总训练 FLOPs。

## 可复用验收清单 / JSON 字段建议

每 cell 保存 `config.json, rounds.csv, clients.jsonl, summary.json` 及执行命令、源文件 SHA256 清单和源提交标识。最终结果必须全部来自同一冻结生产源码；此前 HAR 结果保留其原提交和独立溯源，不能标为本次重新执行。

建议最终审计结构按下列字段组织，检查通过后写实际值而不是预填成功：

```json
{
  "provenance": {
    "production_source_sha256": {}, "source_commit": null,
    "argv_by_cell": {}, "dataset_archive_sha256": null
  },
  "common_protocol": {
    "same_initial_model_hash": null, "same_normalization": null,
    "same_optimizer_and_budget": null, "same_pruning_assignment": null,
    "same_partition_within_scenario": null, "same_feature_prefix": null
  },
  "cells": {
    "scenario/method/seed-42": {
      "round_count": 40, "client_round_count": 1200,
      "finite_metrics": null, "client_ids_complete": null,
      "examples_seen_equal_3_train_samples": null,
      "steps_equal_3_ceil_n_over_128": null,
      "server_time_equals_dispatch_plus_receive": null,
      "summary_emd_equals_round_sum": null,
      "detector_rule": null, "detector_replay_passed": null,
      "r21_detection_and_migration": {}, "static_event_denominators": {},
      "r40_by_rho": {}, "system_units_and_scope": {}
    }
  },
  "physical_execution": {
    "paired_prefix_reused_rounds_per_method": 20,
    "logical_rounds": 600, "executed_rounds": 500,
    "logical_client_rounds": 18000, "executed_client_rounds": 15000,
    "wallclock_observations_shared_in_prefix": true
  }
}
```

逐 cell 核查 `round=1..40` 连续、每轮客户端集合一致、训练预算与样本数一致、剪枝率和旋转映射固定、无非有限值、summary 与 rounds 最后一行相等。feature-pair 的两分支 R1–20 原始 rows/clients 必须完全一致。Label 分区与 Feature 分区允许不同，但各自跨方法完全一致。须另外复核冻结 ClusFLOT feature-drift 对 Step 15 已存档结果的非计时指标，以排除启动参数或源码漂移。

本审阅未检验“最终优于基线”或达到指定速度比；这些是待运行结果，应无论达标与否原样归档。
