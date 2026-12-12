# Step 11 GroupNorm 诊断复现

[source.zip](source.zip) 含 GPU 运行所用的 **17 个源码文件**。数据集另行提供。ZIP 的 SHA-256 见 [source.sha256](source.sha256)，逐文件哈希见 [source-manifest.json](source-manifest.json)。[source.patch](source.patch) 是相对 Step 10 Bias-RMS 归档的五文件增量，已在隔离目录应用并核对全部 17 个文件与 Step 11 源码逐字节一致。远端验证源码后启动两组运行，[run.log](run.log) 保留两组 `START` 的源码哈希与两组 `DONE` 的结果包哈希。[source-provenance.json](source-provenance.json) 保存核对记录。

## 复现两组五轮运行

使用现有 CIFAR-10 官方 Python 归档、训练配置所列 PyTorch CUDA 环境及支持 BF16 的 GPU。解压 `source.zip` 后进入源码目录，从那里调用相邻的 [run-command.ps1](run-command.ps1)，并向 `-Archive` 传入本机的数据归档位置。脚本会检查官方归档的 SHA-256。运行时请选择新的输出目录。

```powershell
python -m zipfile -e source.zip runtime
Push-Location runtime
try {
  & ../run-command.ps1 -Archive ../data/cifar-10-python.tar.gz -Output results
} finally {
  Pop-Location
}
```

固定协议为 `feature-static` 和 `label-static` 各五轮、30 个客户端全参与、训练种子和协议种子均为 42。共同训练参数为 SGD、学习率 0.01、动量 0.9、权重衰减 0.0005、每轮 3 遍本地训练和批大小 128。ClusFLOT 使用 `alpha=0.7`、`SAR=0.01`、五轮共享热身与宽度中心化。四层卷积后、ReLU 前均使用 `num_groups=1`、`affine=False`、`eps=1e-5` 的 GroupNorm。

第 1 和第 5 轮用同一次客户端更新与对应下发模型生成 A、B、C 三种诊断向量。各客户端只求解一套诊断 OT。第 5 轮聚合完成后以 C 的标签分簇并建立后续轮次的初始缓存。第 1 轮只记录候选分簇。每轮另记录首层共同前缀 8 个通道的首步、均值与 RMS 梯度 L2 范数。

远端 [启动器](clusflot_groupnorm_health_launch.py) 和 [收集器](clusflot_groupnorm_health_collect.py) 是实验当时的传输与校验脚本，运行它们需要预先配置的实验主机。上述复现命令使用本机的数据与输出路径。

## 复核测试

对 `source.zip` 的一份独立解压副本运行完整的 [tests](tests) 快照，**45 项 CPU 测试全部通过**。快照含新增的 [GroupNorm 模型测试](tests/test_groupnorm_models.py) 和 [嵌入诊断与梯度记录测试](tests/test_embedding_panel.py)。运行命令、环境和结果见 [tests.log](tests.log) 与 [tests-metadata.json](tests-metadata.json)，逐文件校验见 [tests-manifest.json](tests-manifest.json)。

```powershell
Copy-Item -Recurse tests runtime/tests
Push-Location runtime
try {
  python -m unittest discover -s tests -v
} finally {
  Pop-Location
}
```
