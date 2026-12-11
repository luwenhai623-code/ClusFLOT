# Day 4 final: frozen CIFAR-10 comparison and retained HAR results

冻结 Step 15 后，完成统一 GroupNorm/SGD 协议下 5 方法 × 3 场景的 40 轮 seed42 对照。15 组新结果全部通过日志、预算、检测器、源代码与执行来源审计；feature-pair 实际训练 500 轮，归档 600 轮。

R40 Post（%）：

| 方法 | Feature static Post | Feature drift Post | 漂移组 Post | Label static Post |
| --- | ---: | ---: | ---: | ---: |
| HeteroFL | 40.80 | 40.23 | 37.40 | 74.20 |
| FedRolex | 39.10 | 38.68 | 35.30 | 70.29 |
| MSCFL | 41.07 | 41.12 | 39.70 | 70.83 |
| SubFLOT | 34.93 | 34.26 | 31.87 | 71.29 |
| ClusFLOT | 46.58 | 45.82 | 41.64 | 72.23 |

ClusFLOT R21 检出 6/9，需换簇者精准到达 5/7，误移出正确目标簇 0。

- feature-static：相对 SubFLOT 服务端墙钟 1.471×，EMD 减少 89.75%；相对 MSCFL 下行减少 50.89%，平均客户端峰值模型参数减少 50.89%，Conv/Linear 训练量减少 25.32%。
- feature-drift：相对 SubFLOT 服务端墙钟 1.442×，EMD 减少 89.12%；相对 MSCFL 下行减少 50.89%，平均客户端峰值模型参数减少 50.89%，Conv/Linear 训练量减少 25.32%。
- label-static：相对 SubFLOT 服务端墙钟 1.433×，EMD 减少 90.00%；相对 MSCFL 下行减少 50.89%，平均客户端峰值模型参数减少 50.89%，Conv/Linear 训练量减少 28.68%。

保留 UCI-HAR 历史 35 组结果与对应源码：静态/突变各三种子、渐进 seed42。ClusFLOT 静态全体 78.38±2.22%，突变漂移组 73.76±2.38%；突变全体低于 MSCFL，渐进过渡段也非全面领先。HAR 沿用 HARCNN/Adam，渐进 CPU 与其余 CUDA 时间不跨场景比较。

资产包含完整原始日志、源码、复现命令与独立审计工具：

- `ClusFLOT-Day4-CIFAR-Final.zip`
- `ClusFLOT-Day4-HAR-Retained.zip`
- `SHA256SUMS`

CIFAR 为单种子结果，不能据此声称统计显著。报告公开基线适配差异、MSCFL Pre/Post 容量差异及各计量边界；所有未领先结果原样保留。

冻结运行源码：`2f074a459ca9c0aefef98ecb2c4a316d5428a188`；Release 所指提交同时包含结果归档。
