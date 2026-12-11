# Day 4 热修 · 测试 B（Local BatchNorm2d）

测试 B 在 CIFAR-10 静态旋转特征偏移场景运行。三种方法使用相同的四层 CIFAR10CNN、Local BatchNorm2d、30 个客户端、训练种子 42、数据划分、Conv/Linear 初始权重和优化器设置。每轮训练 3 个本地 epoch，Adam 学习率为 0.002，批量大小为 128。ClusFLOT 的 SAR 系数沿用测试 A 的 0.01。Local BN 配置也为 SubFLOT 固定该系数。本次执行了 ClusFLOT、HeteroFL 和 MSCFL。

| 方法 | R15 客户端平均测试准确率 | 15 轮原始记录 |
| --- | ---: | --- |
| HeteroFL | 48.46% | [日志和配置](feature-static/heterofl/seed-42) |
| MSCFL | 46.76% | [日志和配置](feature-static/mscfl/seed-42) |
| ClusFLOT | 40.05% | [日志和配置](feature-static/clusflot/seed-42) |

准确率在第 15 轮本地训练结束后汇总，各客户端等权。ClusFLOT 较无 BN 的 [测试 A](https://github.com/luwenhai623-code/ClusFLOT/releases/tag/day4-hotfix-step1) 提高 2.13 个百分点，仍落后 HeteroFL 8.41 个百分点和 MSCFL 6.71 个百分点，低于 50% 的预期。当前归档仅覆盖测试 B。已从 45 轮的 1,350 条客户端记录复算准确率并核验配置。

四个卷积层后各有一个 BatchNorm2d。仿真中每个客户端的 BN 仿射参数和运行统计量独立保留。OT 对齐、模型聚合和 SAR 只处理共享的卷积层与线性层。BN 状态不计入仿真的通信量。

[结构化汇总](diagnostic.json)

## 复现

解压 Release 附件，再把其中的 `source.zip` 解压到同一目录。训练使用 PyTorch 2.9.1、CUDA 12.8、POT 0.9.7.post1 和 RTX 5060 Ti。客户端使用 BF16 自动混合精度，模型参数保持 FP32。CIFAR-10 官方 Python 归档的 SHA-256 为 `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`。

```sh
for method in clusflot heterofl mscfl; do
  python run_cifar_bench.py --method "$method" --scenario feature-static --device cuda \
    --seed 42 --rounds 15 --local-epochs 3 --batch-size 128 --lr 0.002 \
    --local-batchnorm --archive path/to/cifar-10-python.tar.gz --output diagnostic-results
done
```

`source.zip` 是 GPU 实际使用的源码包，SHA-256 为 `93b5fad9eac901fc43dfca96fa94935aee1336af6bd454d8785cdd83d1b75dc5`。解压源码后，可运行 `python -m unittest discover -s tests -q` 检查通道映射与各方法的本地 BN 状态隔离。
