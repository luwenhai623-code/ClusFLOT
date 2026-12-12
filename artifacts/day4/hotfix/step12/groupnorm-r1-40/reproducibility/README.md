# Step 12 GroupNorm 四组对照实验复现

[source.zip](source.zip) 保存训练时使用的 17 个源码文件。CIFAR-10 数据归档另行准备。[source.sha256](source.sha256) 和 [source-manifest.json](source-manifest.json) 分别记录 ZIP 和逐文件校验值。[source.patch](source.patch) 包含相对 [Step 11 运行源码](../../../step11/groupnorm-health/reproducibility/source.zip) 的三个文件变更。从 Step 11 隔离副本应用该补丁后，17 个文件均与 Step 12 源码包逐字节一致。

四组试验均在工作机完成 40 轮。[运行日志](run.log)保留四组 `START`、160 条轮次记录与四组 `DONE`。[源码与运行来源记录](source-provenance.json)核对了各组启动时的源码哈希，并保存工作机完成时报告的结果包 SHA-256。

## 复现实验

准备 CIFAR-10 官方 Python 数据归档和支持 BF16 的 PyTorch CUDA 环境。解压 `source.zip` 并从解压目录调用 [run-command.ps1](run-command.ps1)。脚本校验数据归档的 SHA-256，并要求新的输出目录。按实际存储位置替换 `-Archive` 的值。

```powershell
python -m zipfile -e source.zip runtime
Push-Location runtime
try {
  & ../run-command.ps1 -Archive ../data/cifar-10-python.tar.gz -Output results
} finally {
  Pop-Location
}
```

顺序为特征静态 ClusFLOT、特征静态 HeteroFL、标签静态 ClusFLOT、标签静态 HeteroFL。每组 40 轮，训练种子与协议种子均为 42，每轮 30 个客户端全参与。各组统一使用 GroupNorm、SGD、学习率 0.01、动量 0.9、权重衰减 0.0005、本地 3 个 epoch、批大小 128。标签偏斜场景使用 Dirichlet `β=0.3`。

ClusFLOT 的独立参数为 `--embedding-c --alpha 0.7 --sar-lambda 0.01`。Embedding C 只在第 1 轮用于分簇。卷积更新按剪枝率中心化，分类头对齐更新按全体客户端中心化。两部分分别归一化后拼接。首轮复用用于聚合的对齐，按簇做 SparseOTA 聚合，之后沿用原生的缓存与漂移调度。HeteroFL 使用固定通道前缀。两种方法均未启用梯度监测。

[启动器](clusflot_groupnorm_r1_compare_launch.py)和[收集器](clusflot_groupnorm_r1_compare_collect.py)保存本次实验的工作机传输与校验流程。另行复现时使用上面的本机命令。

## 源码验证

用 `source.zip` 的独立解压副本执行 [11 个测试文件](tests)，47 项 CPU 测试全部通过。新增 [首轮 Embedding-C 测试](tests/test_round1_embedding_c.py) 覆盖配置约束、首轮分簇、对齐复用及后续路径。[测试日志](tests.log)和[环境记录](tests-metadata.json)包含命令与结果。[tests-manifest.json](tests-manifest.json)提供逐文件哈希。

```powershell
Copy-Item -Recurse tests runtime/tests
Push-Location runtime
try {
  python -m unittest discover -s tests -v
} finally {
  Pop-Location
}
```
