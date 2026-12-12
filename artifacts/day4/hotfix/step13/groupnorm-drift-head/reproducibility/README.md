# Step 13 GroupNorm 漂移与分类头消融复现

[source.zip](source.zip) 保存本次训练的 17 个源码文件；[source.sha256](source.sha256) 和 [source-manifest.json](source-manifest.json) 分别记录 ZIP 与逐文件 SHA-256。[source.patch](source.patch) 仅包含相对 [Step 12 运行源码](../../../step12/groupnorm-r1-40/reproducibility/source.zip) 的三个文件变更。补丁已在 Step 12 独立解压副本上验证，所得 17 文件与本次 ZIP 的内容逐字节一致。

[来源记录](source-provenance.json) 和 [运行日志](run.log) 按已观测到的 START/DONE 保存进度；`run_complete` 仅在三组均有 DONE 时为 true。这里的源码包与每次 START 的 SHA-256 必须相同。结果回收先核对 DONE 的 ZIP SHA-256，再校验配置、40 轮完整性、首轮诊断和 R21 的漂移切换。

## 复现实验

准备 CIFAR-10 官方 Python 数据归档和支持 BF16 的 PyTorch CUDA 环境。解压源码，从解压目录运行 [run-command.ps1](run-command.ps1)。命令校验数据归档 SHA-256，并要求新的输出目录。

```powershell
python -m zipfile -e source.zip runtime
Push-Location runtime
try {
  & ../run-command.ps1 -Archive ../data/cifar-10-python.tar.gz -Output results
} finally {
  Pop-Location
}
```

试验顺序为 `drift-clusflot`（feature-drift / ClusFLOT）、`drift-heterofl`（feature-drift / HeteroFL）、`label-head`（label-static / ClusFLOT）。每组 40 轮，训练种子与协议种子均为 42，每轮 30 个客户端全参与；统一使用 GroupNorm、SGD、学习率 0.01、动量 0.9、权重衰减 0.0005、本地 3 个 epoch、批大小 128。标签偏斜为 Dirichlet β=0.3。漂移在第 20 轮结束后发生，9 个固定客户端从 R21 使用 `(old+1)%3` 的旋转域。

ClusFLOT 均使用 `--alpha 0.7 --sar-lambda 0.01`。漂移组用 `--embedding-c`，仅 R1 用 C 分簇；分类头消融组用 `--embedding-classifier-only`，仅移除 C 的卷积分支，完整保留同一稀疏 OT 对齐、分类头全局中心化和 L2 归一化后的 2570 维分支，区别于 Step 11A 的原始 head-only。两组均复用 R1 聚合对齐，按簇执行 SparseOTA，后续缓存、漂移检测和迁移逻辑相同。HeteroFL 使用固定通道前缀，命令不传 alpha/SAR 参数。

[启动器](clusflot_groupnorm_drift_head_launch.py) 与 [回收器](clusflot_groupnorm_drift_head_collect.py) 保存工作机传输流程。启动器在首个 START 后拒绝重启，工作机的 `training.started` 标记也防止重复启动。回收器支持已完成单组提前收集、断块续传、全包 SHA-256 校验与已安装文件逐字节核对。另行复现使用上面的便携命令。

## 源码验证

用源码包的独立解压副本运行 [测试快照](tests)，12 个测试文件、52 项 CPU 测试全部通过。[测试日志](tests.log)、[环境记录](tests-metadata.json) 与 [测试文件哈希](tests-manifest.json) 可供核对。

```powershell
Copy-Item -Recurse tests runtime/tests
Push-Location runtime
try {
  python -m unittest discover -s tests -v
} finally {
  Pop-Location
}
```
