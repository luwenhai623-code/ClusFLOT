# Step 15 等权簇均值方向单因素对照复现

[source.zip](source.zip)保存本次40轮运行的17个源码文件。[source.sha256](source.sha256)、[source-manifest.json](source-manifest.json)记录ZIP与逐文件SHA-256；[source.patch](source.patch)仅涉及相对[Step14源码](../../../step14/active-direction/reproducibility/source.zip)的3个文件，已从独立解压副本逐字节重建验证。

[来源记录](source-provenance.json)、[运行日志](run.log)记录实际START/DONE和源码/结果ZIP哈希。启动器在首START之后及远端training.started存在时拒绝重启，回收器支持断点续传、整包SHA与已安装文件逐字节核对。便携复现不依赖原工作机。

## 运行

准备官方CIFAR-10 Python归档和支持BF16的CUDA PyTorch。独立解压源码并执行：

```powershell
python -m zipfile -e source.zip runtime
Push-Location runtime
try {
    & ../run-command.ps1 -Archive ../data/cifar-10-python.tar.gz -Output results
} finally { Pop-Location }
```

仅运行feature-drift、ClusFLOT、seed/protocol_seed=42、40轮、30客户端全参与；R20结束后固定9人在R21切换相邻旋转域。保持GroupNorm、Sparse OTA、R1 Embedding C 0.5:0.5、α=0.7、SAR λ=0.01、SGD lr=0.01/momentum=0.9/weight_decay=0.0005、本地3 epochs、batch128。

与Step14相比唯一算法变化是 `--cluster-mean-direction`：当当前簇模型数大于1时，以本轮聚合前各簇的等权均值替代初始模型作为方向基准；source和每个candidate都使用相同冻结均值，仍在各候选簇自己的Sparse OTA活跃坐标上计算conv1/conv4/classifier三层等权余弦。R1单模型回退到初始锚点，首轮聚类保持原样。

本次没有R1权重重放、没有新权重搜索或其他方法训练。原始日志用于验证R1重现、每轮均值基准、检测/迁移、漂移恢复与非漂移客户端影响；单种子结果不自动证明残差具有域语义。

## 测试

[source.zip](source.zip)独立解压副本和[测试快照](tests)含14个测试文件、62项CPU测试通过。见[测试日志](tests.log)、[环境与命令](tests-metadata.json)、[测试文件哈希](tests-manifest.json)。

```powershell
Copy-Item -Recurse tests runtime/tests
Push-Location runtime
try { python -m unittest discover -s tests -v } finally { Pop-Location }
```
