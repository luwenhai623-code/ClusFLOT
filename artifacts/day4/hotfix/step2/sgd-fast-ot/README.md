# Day 4 热修 · SGD 与服务器 OT 提速验收

在 CIFAR-10 静态旋转特征偏移下对比 ClusFLOT、HeteroFL 和 SubFLOT。三种方法使用相同的 30 个客户端、四档剪枝率、Local BatchNorm2d 架构、Conv/Linear 初始权重、seed 42 和 RTX 5060 Ti。每组 15 轮，每轮 3 个本地 epoch，batch size 128。优化器统一为 SGD，学习率 0.02、动量 0.9、权重衰减 0.0005。ClusFLOT 与 SubFLOT 的 SAR 系数为 0.01。

两种 OT 方法共享 FP32 投影和代价计算，POT EMD 使用 FP64。ClusFLOT 保留 Ward 聚类与硬下行，并只投影末两层下载锚点用于更新量计算。SubFLOT 沿用软下行和每轮完整 OTP/OTA。比较保留了各方法原有的 EMD 调度。

| 方法 | R15 训练前 | R15 训练后 | 平均接收耗时 | 平均服务端总耗时 | EMD 次数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ClusFLOT | 32.26% | 34.01% | 0.409 s | 0.546 s | 444 |
| HeteroFL | 34.39% | 39.79% | 0.118 s | 0.264 s | 0 |
| SubFLOT | 28.65% | 33.41% | 0.362 s | 0.773 s | 3,600 |

准确率按客户端等权平均。ClusFLOT 的 R15 全体训练后提升 1.75 个百分点，未剪枝的 8 个客户端从 45.58% 降到 32.35%。全体训练后准确率低于 HeteroFL 5.78 个百分点。平均接收耗时通过 0.55 秒门槛。服务端墙钟耗时取第 1–15 轮的下发与接收之和，不含客户端训练和评估。ClusFLOT 相对同期 SubFLOT 加速 1.42×，低于 2.5× 门槛。这是统一改用 SGD 与投影优化后的单种子结果。

[诊断汇总](diagnostic.json) · [ClusFLOT 原始日志](feature-static/clusflot/seed-42) · [HeteroFL 原始日志](feature-static/heterofl/seed-42) · [SubFLOT 原始日志](feature-static/subflot/seed-42)

## 复现

解压 Release 所附 ZIP，再将其中的 `source.zip` 解压到同一目录。实际运行使用 PyTorch 2.9.1、CUDA 12.8、POT 0.9.7.post1，以及客户端 BF16 自动混合精度。CIFAR-10 官方 Python 归档的 SHA-256 为 `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`。

```sh
for method in clusflot heterofl subflot; do
  python run_cifar_bench.py --method "$method" --scenario feature-static --device cuda \
    --seed 42 --rounds 15 --local-epochs 3 --batch-size 128 --optimizer sgd --lr 0.02 \
    --local-batchnorm --archive path/to/cifar-10-python.tar.gz --output diagnostic-results
done
python -m unittest discover -s tests -q
```

`source.zip` 对应 GPU 运行源码，SHA-256 为 `da7e7688b8a7bdbc411a4fb5d24a87ceed60a79695185eba2aafd91a14d5b620`。归档包含 45 个逐轮记录和 1,350 条客户端记录，复现包从独立解压目录运行的 27 项单测均通过。
