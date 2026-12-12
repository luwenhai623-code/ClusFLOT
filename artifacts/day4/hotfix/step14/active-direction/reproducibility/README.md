# Step 14 活跃坐标漂移方向与 R1 权重体检复现

[source.zip](source.zip) 保存本次训练的17个源码文件；[source.sha256](source.sha256) 和 [source-manifest.json](source-manifest.json) 分别记录ZIP与逐文件SHA-256。[source.patch](source.patch) 仅包含相对 [Step13源码](../../../step13/groupnorm-drift-head/reproducibility/source.zip) 的四个文件变更，已在独立解压副本上逐字节重建验证。

[来源记录](source-provenance.json) 和 [运行日志](run.log) 保存实际START/DONE。三组START使用同一源码SHA；辅助R1观察脚本有独立SHA，并在工作机启动训练前核验。回收器先核对DONE的结果ZIP哈希，再验证配置、轮次、首轮诊断、漂移切换和捕获NPZ哈希。

## 运行

准备官方CIFAR-10 Python归档及支持BF16的CUDA PyTorch。源码独立解压后，从解压目录执行便携命令：

```powershell
python -m zipfile -e source.zip runtime
Push-Location runtime
try {
  & ../run-command.ps1 -Archive ../data/cifar-10-python.tar.gz -Output results
} finally { Pop-Location }
```

运行顺序：feature-static R1、label-static R1、feature-drift ClusFLOT 40轮。两个R1是原C配置的精确重放，用独立[观察脚本](clusflot_embedding_weight_capture.py)保存原始conv/head向量；它返回原panel结果不变，不以标签或旋转域真值参与训练/聚类。R1完成后离线权重诊断不会改变40轮实验配置。

共同设定：seed/protocol_seed=42、30客户端全参与、GroupNorm、SGD lr=0.01/momentum=0.9/weight_decay=0.0005、本地3 epochs、batch128、α=0.7、SAR λ=0.01、R1 Embedding C。40轮组新增 `--active-conv1-direction`：方向包含conv1/conv4/classifier，并只在本客户端SparseOTA匹配覆盖的权重及偏置坐标上计算各层余弦。R1聚类保持原C，没有采用权重体检的候选权重。R20结束后固定9人从R21切换相邻旋转域。

观察脚本、其SHA和所有传输辅助脚本与源码分开归档。工作机启动器在首START后拒绝重启，远端training.started标记阻止重复启动；回收器支持按cell收集、断点续传、ZIP全哈希及已安装原文件逐字节核对。便携复现不依赖工作机。

## 测试

源码独立解压副本与[测试快照](tests)共13个测试文件、57项CPU测试通过。见[日志](tests.log)、[环境](tests-metadata.json)、[测试哈希](tests-manifest.json)。

```powershell
Copy-Item -Recurse tests runtime/tests
Push-Location runtime
try { python -m unittest discover -s tests -v } finally { Pop-Location }
```
