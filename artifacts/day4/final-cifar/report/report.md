# Day 4 CIFAR-10：冻结配置完整对照

所有数值来自 seed=42、统一 GroupNorm 主干、SGD 0.01、3 个本地 epoch、40 轮的 15 个 cell。单种子诊断比较，不表示统计显著性。

## 准确率（%）

| 场景 | 方法 | R40 Pre | R40 Post | 漂移组 R40 Post |
| --- | --- | ---: | ---: | ---: |
| feature-static | heterofl | 44.13 | 40.80 | N/A |
| feature-static | fedrolex | 38.84 | 39.10 | N/A |
| feature-static | mscfl | 45.08 | 41.07 | N/A |
| feature-static | subflot | 35.84 | 34.93 | N/A |
| feature-static | clusflot | 50.92 | 46.58 | N/A |
| feature-drift | heterofl | 43.98 | 40.23 | 37.40 |
| feature-drift | fedrolex | 38.33 | 38.68 | 35.30 |
| feature-drift | mscfl | 43.85 | 41.12 | 39.70 |
| feature-drift | subflot | 35.63 | 34.26 | 31.87 |
| feature-drift | clusflot | 51.42 | 45.82 | 41.64 |
| label-static | heterofl | 54.49 | 74.20 | N/A |
| label-static | fedrolex | 44.61 | 70.29 | N/A |
| label-static | mscfl | 55.56 | 70.83 | N/A |
| label-static | subflot | 70.28 | 71.29 | N/A |
| label-static | clusflot | 70.56 | 72.23 | N/A |

Pre 是本轮下发后、本地训练前；Post 是本地训练后、服务器收取前。MSCFL 的 Pre 为完整模型，Post 为剪后模型。R21 迁移只影响 R22 及后续下发。

## 系统开销

| 场景 | 方法 | 下行 MB/客户端轮 | 上行 MB/客户端轮 | 平均客户端峰值参数 | Conv/Linear 训练 MFLOPs/客户端轮 | 服务端 s/轮 | EMD 总数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| feature-static | heterofl | 0.7681 | 0.7681 | 192019.1 | 219327.5 | 0.1767 | 0 |
| feature-static | fedrolex | 0.7681 | 0.7681 | 192019.1 | 219327.5 | 0.1799 | 0 |
| feature-static | mscfl | 1.5639 | 0.7681 | 390986.0 | 293699.9 | 0.1751 | 0 |
| feature-static | subflot | 0.7681 | 0.7681 | 192019.1 | 219327.5 | 0.7102 | 9600 |
| feature-static | clusflot | 0.7681 | 0.7681 | 192019.1 | 219327.5 | 0.4828 | 984 |
| feature-drift | heterofl | 0.7681 | 0.7681 | 192019.1 | 219327.5 | 0.1779 | 0 |
| feature-drift | fedrolex | 0.7681 | 0.7681 | 192019.1 | 219327.5 | 0.1770 | 0 |
| feature-drift | mscfl | 1.5639 | 0.7681 | 390986.0 | 293699.9 | 0.1799 | 0 |
| feature-drift | subflot | 0.7681 | 0.7681 | 192019.1 | 219327.5 | 0.7114 | 9600 |
| feature-drift | clusflot | 0.7681 | 0.7681 | 192019.1 | 219327.5 | 0.4934 | 1044 |
| label-static | heterofl | 0.7681 | 0.7681 | 192019.1 | 200516.1 | 0.1798 | 0 |
| label-static | fedrolex | 0.7681 | 0.7681 | 192019.1 | 200516.1 | 0.1767 | 0 |
| label-static | mscfl | 1.5639 | 0.7681 | 390986.0 | 281159.0 | 0.1788 | 0 |
| label-static | subflot | 0.7681 | 0.7681 | 192019.1 | 200516.1 | 0.7067 | 9600 |
| label-static | clusflot | 0.7681 | 0.7681 | 192019.1 | 200516.1 | 0.4931 | 960 |

MB 使用 10^6 字节。通信为逻辑张量载荷（MSCFL 上传含 60 B mask），不含传输协议开销。峰值参数不是实测显存；所有方法的全客户端最大模型参数均为 390,986。FLOPs 仅计 Conv/Linear，排除 GroupNorm、损失、SAR、优化器和评估。服务端秒数为 dispatch+receive。

## 漂移与稳定性

| 场景 | 方法 | 静态 flags/客户端轮 | 静态 flags/可检测机会 | R21 漂移组检出/9 | R21 漂移组迁移 | 漂移后对照 flags/420 |
| --- | --- | --- | --- | --- | --- | --- |
| feature-static | heterofl | N/A | N/A | N/A | N/A | N/A |
| feature-static | fedrolex | N/A | N/A | N/A | N/A | N/A |
| feature-static | mscfl | 308/1200 | 308/1140 | N/A | N/A | N/A |
| feature-static | subflot | N/A | N/A | N/A | N/A | N/A |
| feature-static | clusflot | 2/1200 | 2/1040 | N/A | N/A | N/A |
| feature-drift | heterofl | N/A | N/A | N/A | N/A | N/A |
| feature-drift | fedrolex | N/A | N/A | N/A | N/A | N/A |
| feature-drift | mscfl | 146/600 | 146/540 | 5/9 | 0 | 89/420 |
| feature-drift | subflot | N/A | N/A | N/A | N/A | N/A |
| feature-drift | clusflot | 2/600 | 2/440 | 6/9 | 6 | 1/420 |
| label-static | heterofl | N/A | N/A | N/A | N/A | N/A |
| label-static | fedrolex | N/A | N/A | N/A | N/A | N/A |
| label-static | mscfl | 290/1200 | 290/1140 | N/A | N/A | N/A |
| label-static | subflot | N/A | N/A | N/A | N/A | N/A |
| label-static | clusflot | 0/1200 | 0/1050 | N/A | N/A | N/A |

ClusFLOT 的 R20 固定簇↔旋转域映射下，R21 需换簇者精准到达 5/7；误移出原本正确目标簇 0 人；模糊目标 0 人（排除于精准迁移分母）。个体记录及映射列联表见 summary.json。

ClusFLOT 使用滑窗/相对噪声地板与冷却；MSCFL 使用前轮 Hamming 距离的 1.1 倍门限并全网重聚类。无检测器的 HeteroFL、FedRolex、SubFLOT 记 N/A，不能当作零误报检测器。

## 相对系统收益

- feature-static：ClusFLOT 对 MSCFL 下行减少 50.89%，平均峰值模型参数减少 50.89%，Conv/Linear 训练量减少 25.32%；对 SubFLOT 服务端墙钟 1.471×，EMD 减少 89.75%。
- feature-drift：ClusFLOT 对 MSCFL 下行减少 50.89%，平均峰值模型参数减少 50.89%，Conv/Linear 训练量减少 25.32%；对 SubFLOT 服务端墙钟 1.442×，EMD 减少 89.12%。
- label-static：ClusFLOT 对 MSCFL 下行减少 50.89%，平均峰值模型参数减少 50.89%，Conv/Linear 训练量减少 28.68%；对 SubFLOT 服务端墙钟 1.433×，EMD 减少 90.00%。

完整逻辑归档：600 轮、18,000 客户端轮次。feature-pair 复用 R1–20 后实际执行 500 轮、15,000 客户端轮次。共享前缀时间来自同一次测量；不得相加为两次物理执行或独立观测。15 组最终结果没有复用历史长实验。

详细 R40 四档 rho 表见 r40_by_rho.csv；逐项校验见 integrity.json；冻结协议和基线适配声明见 protocol-review.md。此前 HAR 归档是独立历史结果，保留其原始源码与提交来源。
