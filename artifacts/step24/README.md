# Step 24 · 复算与复现实验

[中文报告](report.md) · [逐项完整性记录](integrity.json) · [分表](tables/) · [正式运行](results/) · [历史对照](reference/) · [可移植复核](portability/)

## 先从日志复算

解压 `ClusFLOT-Step24.zip`，进入 `step24`。使用 Python 3.11，在原目录执行以下命令。只需标准库，无需 GPU、原始数据或网络。

```sh
python -B verify_bundle.py
```

程序核对 `SHA256SUMS` 与 `integrity.json`，在独立临时目录用客户端原始计数、分配锁和计时日志重建表格、中文报告与审计记录，并逐字节比较。导读中的数字、报告和全部数值分表均从日志复算。请保留原始行尾。其他 Python 版本可能改变浮点求和结果。校验期间不要在包内写入其他文件。

- `results/` 每条轨迹有 `config.json`、`clients.jsonl`、`rounds.csv` 和 `summary.json`。另有 `machine/` 和运行标准输出。每行 JSONL 对应一轮 30 名客户端。
- `reference/` 收录 36 条历史轨迹。相同对照在多张表中复用，统计时按独立重复配对。主组 rep0–2 和留出组 rep3–4 分开列示。
- `source24.json` 列出父清单摘要与所需文件。离线复算检查随包的 200 个冻结输入和 3 个固定入口摘要。正式执行前另核对过三份完整历史清单。
- `checks/transfers.json` 将训练机临时 ZIP 的摘要、控制台记录和此次取回的文件哈希关联。最终 ZIP 采用不同的目录结构，其摘要在包外的 `.zip.sha256` 中。候选包解压凭据写入 `integrity.json` 后再独立解压最终包复算，最后一次凭据见同批发布的 `ClusFLOT-Step24.verification.json`。
- [逐轨迹 EMD](tables/emd_audit.csv) 给出 H、K、启用 OT 的人数、报警次数 A 和与刷新重合的报警次数 B。逐轮和总计均检查。服务器墙钟由原始 dispatch 和 receive 相加，R2–40 排除初始化。重训时不对耗时要求逐位一致。

## 运行训练和测试

使用隔离的 Python 3.11 环境。严格模式的软件版本见 [冻结依赖](frozen/requirements-day4-cuda.txt) 和 [设备记录](environment_actual.json)。请按自身平台安装相应的 PyTorch。跨设备复核可使用 CPU 版本，以下命令适用于已有兼容 Python 的环境。

```sh
python -m pip install torch torchvision numpy scipy scikit-learn POT
python -B -m unittest discover -s . -p 'test_*.py' -v
python -B reproduce_portable.py --portable --device cpu --check-only --output ../machine-check
```

重训使用原始压缩包。为避免发布原始个人传感器记录和图像，ZIP 内只附分配锁及索引。请将两份原始文件置于示例中的 `../data/`，或直接修改命令的文件参数。加载时会重新校验字节和数据归属。

|原始文件|SHA-256|
|---|---|
|UCI-HAR 的 uci-har.zip|`c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031`|
|CIFAR-10 的 cifar-10-python.tar.gz|`6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`|
|包内 HAR 干净划分|`634a02ad6637be1aa72c0980a21512c2099b9b92a85da31c5576791096656e46`|

每次使用包外的全新输出目录。先试跑单条 HAR，或在另一台 CUDA 设备运行单条 CIFAR-10。可重复指定 `--run`，名称与 `results/` 下的轨迹目录相同。省略 `--run` 会执行 56 条，需同时提供两份数据。

```sh
python -B reproduce_portable.py --portable --device cpu --har ../data/uci-har.zip --run har-r0-clusflot-single_tau --output ../cpu-har
python -B reproduce_portable.py --portable --device cuda --cifar ../data/cifar-10-python.tar.gz --run cifar-r0-clusflot-swap --output ../cuda-swap
python -B reproduce_portable.py --strict-hw --har ../data/uci-har.zip --cifar ../data/cifar-10-python.tar.gz --output ../strict-all
```

默认 `--strict-hw` 检查原设备 UUID 摘要、运行库、初始模型和逐客户端日志。跨设备用 `--portable`，保留算法与数据哈希核验，`environment_actual.json` 和 `input_audit.json` 标明实际环境及差异。支持 BF16 的 CUDA 视觉训练沿用原加速路径。CPU 与不支持该精度的设备使用常规精度。跨设备运行的初始化、触发名单和后续状态可能出现数值分叉。

`tolerance_report.json` 对照 R40 与 R21–40 的漂移组、对照组、全体 Pre 和 Post 共 12 项。任一指标超出预设 ±1.5 个百分点时保存报告并以状态 2 结束。每次运行的 EMD 公式须精确成立，跨设备总次数差异随报警及其时点单列。包内 CPU 实例只说明一条轨迹的可移植性。

## 变体与边界

|后缀|作用|
|---|---|
|`single_tau`、`wave_tau`|从 R1 使用 Confirm-2 Frozen-τ。首个跨簇提议后只冻结该人的下一轮门限。单波 R21，双波 R16 和 R26。|
|`wave`、`wave_cross`|为 CIFAR-10 rep1–2 补齐双波 Base 与旧版 Confirm-2。|
|`swap`|历史归档只有状态摘要，按原代码重建至 R20，核对状态及前 20 轮日志后复制。严格模式另核对 R21 上传、报警、实迁名单和原非源规则完整动作行。R22 起调用原方向法，允许留在原簇。|
|`k2`、`k4`|仅改变初始聚类数，与 K=3 冻结对照比较。|

预设 HAR λ=0，CIFAR-10 λ=0.01。所有变体全参与，聚类和路由不读测试集标签。客户端的真实漂移域只参与事后匹配统计。冷却年龄在冻结实现中可能封顶，次轮待确认直接具备资格，不依赖年龄继续递增。

## 双盲材料检查

准备包外 UTF-8 词表，每行一个需要排查的真实姓名、单位或账号别名。以下命令既可用于目录，也可直接读取 ZIP。请勿将词表或带有命中位置的失败报告一并提交。

```sh
python -B check_anonymity.py . --terms-file ../private-terms.txt
python -B check_anonymity.py ../ClusFLOT-Step24.zip --terms-file ../private-terms.txt
```

扫描器核对相对路径、文本内容和 Python 注释等，输出命中类别、文件与行号。个人标识外的研究内容、设备摘要、文本相似度和公开发布记录仍可能关联作者。匿名投稿前应单独检查会议政策、引用、附件元数据及可检索性。
