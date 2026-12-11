# Day 4 热修 · CIFAR-10 15 轮诊断

测试 A 在 CIFAR-10 静态旋转特征偏移场景运行，使用 30 个客户端、seed 42 和 RTX 5060 Ti。相同的 CIFAR10CNN 初始权重、客户端划分、四档剪枝率、Adam、学习率 0.002、batch size 128 和每轮 3 个本地 epoch 均沿用 Day 4。唯一改变的训练超参是将 ClusFLOT 的 SAR 系数从 1.0 降至 0.01。

| 指标 | Day 4 原版 ClusFLOT | 测试 A |
| --- | ---: | ---: |
| R15 平均客户端测试准确率 | 20.70% | 37.92% |
| R15，剪枝率 0.50 | 10.21% | 34.49% |
| R15，剪枝率 0.75 | 9.98% | 30.25% |

R15 指当地训练结束后的等权客户端平均。原版同轮 HeteroFL 为 42.01%，MSCFL 为 44.03%。测试 A 低于 45% 的目标，高于触发测试 B 的 35% 门限。本次只完成测试 A。测试 B、服务端改造与批量重跑有待后续决定。

[结构化汇总](diagnostic.json) · [逐轮 CSV](a-sar001/feature-static/clusflot/seed-42/rounds.csv) · [逐客户端 JSONL](a-sar001/feature-static/clusflot/seed-42/clients.jsonl) · [Day 4 原始基准](https://github.com/luwenhai623-code/ClusFLOT/releases/tag/day4)

## 复现

使用 Release 附件中的 `source.zip` 解压出的源码和原版 CIFAR-10 Python 数据归档。归档 SHA-256 为 `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`。原运行使用 PyTorch 2.9.1、CUDA 12.8 和 BF16 自动混合精度，模型参数为 FP32。

```sh
python run_cifar_bench.py --method clusflot --scenario feature-static --device cuda --seed 42 --rounds 15 --local-epochs 3 --batch-size 128 --lr 0.002 --sar-lambda 0.01 --archive path/to/cifar-10-python.tar.gz --output diagnostic-results
```

实际运行源码 ZIP 的 SHA-256 为 `86b396c4cb8e755bfbdcd3576ad5ad61bfda9cabaeea1e286c5bd80461124f9f`。已对照 Day 4 原始结果核验数据划分和模型初始化哈希。
