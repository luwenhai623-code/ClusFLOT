# Day 4 热修 · Ward 聚类与硬下行 OT 诊断

本次只复跑 ClusFLOT 的 CIFAR-10 `feature-static`，seed 42，15 轮。沿用测试 B 的 Local BatchNorm2d、`sar_lambda=0.01`、数据划分、初始权重、Adam 和 RTX 5060 Ti。原版 ClusFLOT 与 HeteroFL 的参照数据来自已发布的 [Local BN 测试 B](https://github.com/luwenhai623-code/ClusFLOT/releases/tag/day4-hotfix-local-bn)。

首轮分别对最后一个卷积层和分类头的对齐更新做 L2 归一化，再拼接执行欧氏 Ward 聚类。下行投影为每个客户端通道选择 EMD 耦合列中质量最大的簇通道，保留原有代理融合权重。上行投影、EMD 求解和传输代价沿用原逻辑。两项改动在同一组实验中联合检验。

| 指标 | 原测试 B ClusFLOT | 本次 ClusFLOT | 原测试 B HeteroFL |
| --- | ---: | ---: | ---: |
| R15 本地训练前准确率 | 25.35% | 38.81% | 35.42% |
| R15 本地训练后准确率 | 40.05% | 39.71% | 48.46% |
| R14 训练后至 R15 训练前跌幅 | 14.41 个百分点 | 2.99 个百分点 | 13.26 个百分点 |
| R1 簇规模 | 23 / 5 / 2 | 16 / 7 / 7 | 30（单一模型） |

**本次 R15 结果未达到 48.5% 验收线。** 相对原版 ClusFLOT 下降 0.34 个百分点，相对 HeteroFL 落后 8.75 个百分点。虽然簇规模更均衡，旋转域最佳匹配仍是 13/30，ARI 从 0.0006 降到 −0.0232。两个 7 人簇分别按 0.50 和 0.75 的剪枝率聚集。第 1 轮聚类前的客户端训练和测试记录与原测试 B 一致，24 项单测通过。

[诊断汇总](diagnostic.json) · [15 轮 CSV](feature-static/clusflot/seed-42/rounds.csv) · [450 条逐客户端记录](feature-static/clusflot/seed-42/clients.jsonl) · [运行配置](feature-static/clusflot/seed-42/config.json)

## 复现

解压 Release 附件，再将 `source.zip` 解压到同一目录。运行环境与测试 B 一致，使用 PyTorch 2.9.1、CUDA 12.8、POT 0.9.7.post1，客户端使用 BF16 自动混合精度。CIFAR-10 官方 Python 归档的 SHA-256 为 `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`。

```sh
python run_cifar_bench.py --method clusflot --scenario feature-static --device cuda \
  --seed 42 --rounds 15 --local-epochs 3 --batch-size 128 --lr 0.002 --sar-lambda 0.01 \
  --local-batchnorm --archive path/to/cifar-10-python.tar.gz --output ward-hard-results
python -m unittest discover -s tests -q
```

`source.zip` 的 SHA-256 为 `1f4309154d429950f1353ffcd018240c504719d79e43e401e372d105d626ea9f`。两处运行代码的 SHA-256 记录在 [诊断汇总](diagnostic.json) 中。
