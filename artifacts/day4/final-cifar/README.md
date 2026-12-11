# Day 4 收官：冻结配置完整对照

完成 CIFAR-10 **5 方法 × 3 场景 × 40 轮，seed=42** 的同源码运行，独立核验 **600 轮、18,000 条客户端记录、60 个原始文件**。feature-pair 共享每方法 R1–20，实际训练 500 轮。此前 UCI-HAR 的 35 组结果按原协议、原日志与对应历史源码保留，没有作为本次新训练结果。

源码冻结提交：[2f074a4](https://github.com/luwenhai623-code/ClusFLOT/commit/2f074a459ca9c0aefef98ecb2c4a316d5428a188)。本目录结果归档提交可以晚于源码冻结；全部 17 个运行文件已逐字节核验。

## R40 准确率（%）

| 方法 | Feature static Post | Feature drift Post | 漂移组 Post | Label static Post |
| --- | ---: | ---: | ---: | ---: |
| HeteroFL | 40.80 | 40.23 | 37.40 | 74.20 |
| FedRolex | 39.10 | 38.68 | 35.30 | 70.29 |
| MSCFL | 41.07 | 41.12 | 39.70 | 70.83 |
| SubFLOT | 34.93 | 34.26 | 31.87 | 71.29 |
| ClusFLOT | 46.58 | 45.82 | 41.64 | 72.23 |

完整 **Pre / Post、四档 rho、漂移与系统开销** 见 [汇总报告](report/report.md)、[CSV](report/summary.csv)、[JSON](report/summary.json)、[rho 表](report/r40_by_rho.csv)、[系统收益](report/system_savings.csv)。这是单种子比较，不代表统计显著性。

R21 检出 6/9；需换簇者中检出 6/7，精准到达 5/7，误移出已正确目标簇 0 人。目标映射固定于 R20；R21 末迁移从 R22 下发开始生效。

## 冻结协议

全方法共用 `CIFAR10CNN + GroupNorm(1,C,affine=False)`、30 客户端、rho=0/.25/.5/.75、SGD lr=.01/momentum=.9/weight_decay=.0005、3 local epochs、batch=128。ClusFLOT 为 Sparse OTA、alpha=.7、SAR=.01、R1 Embedding C、当前簇均值方向与活跃坐标三层余弦。SubFLOT 保留 alpha=.5、SAR=.01 和每轮完整 OTP/OTA；MSCFL 在 3 个本地 epoch 内分配 1 个全宽预训练与 2 个剪后训练。

[协议审阅与适配差异](protocol-review.md)说明各基线在统一框架中的实现口径；不宣称逐字复现各原论文的全部设置。MSCFL 的 Pre 是全宽模型，Post 是子模型。无检测器方法的误报指标记 N/A。

## 原始数据、复现与归档

- `feature-static/`、`feature-drift/`、`label-static/`：每方法 `seed-42/{config.json,rounds.csv,clients.jsonl,summary.json}`。
- [独立审计](report/integrity.json)：重算客户端到轮级汇总，重放检测器与 EMD 计数，验证共享前缀、源代码和执行记录。
- [运行来源与复现步骤](reproducibility/README.md)、[实测环境](reproducibility/environment.json)、[全部命令](reproducibility/protocol.json)。CUDA 数值路径为 BF16 autocast/FP32 参数，服务端单 CPU 线程；硬件为 RTX 5060 Ti。
- [UCI-HAR 保留结果](har-retained/README.md)：静态/突变各三种子，渐进 seed42；原始 1,400 轮、42,000 客户端记录和历史源码已核验。

在仓库根目录只需 Python 标准库即可重建 CIFAR 汇总：

```sh
python3 scripts/day4_final_cifar_report.py --runs artifacts/day4/final-cifar --output artifacts/day4/final-cifar/report --reference-fixture scripts/fixtures/day4_step15_reference.json
```

通信是逻辑张量字节数，使用十进制 MB；训练 FLOPs 仅含 Conv/Linear，排除 GN、损失、优化器与评估；参数峰值是模型大小而非实测显存。服务端耗时为 dispatch+receive。共享前 20 轮的计时是一次观测，不能相加成两次物理训练或独立计时样本。静态、漂移、Label 场景均保留未领先结果。
