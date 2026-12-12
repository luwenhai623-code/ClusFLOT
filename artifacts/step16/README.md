# ClusFLOT · Step 16 · clean HAR

[实验报告](report.md) ｜ [汇总](summary.csv) ｜ [逐轮曲线](recovery.svg) ｜ [R21 迁移](migration_r21.csv) ｜ [冻结清单](har_split_clean.json)

## 仅复核已归档结果

在解压后的本目录运行。Python 3.11 或更新版本即可，复算汇总无需 GPU、原始数据或额外依赖。

```sh
python report.py --out replay
```

程序验证冻结清单、训练机审计回执和源码哈希，读取四组逐轮及逐人日志，复算样本量、宏平均、阈值、冷却和报警机会、R21 精准迁移、EMD 次数和服务端耗时。原始结果在 results/方法名/ 下，summary.csv 的准确率与误报率取 0–1 小数，时间单位为秒。SHA256SUMS 列出压缩包内除校验清单本身外的所有文件。复核前请保留原始换行符。

## 审计原始数据并复现实验

使用官方 UCI HAR 外层压缩包，文件名可自定。无需预先解压。包内应包含 UCI HAR Dataset.zip。原始数据未打入结果包。本地工作区使用 ../../data/uci-har.zip，完整 SHA-256 如下。

```text
c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031
```

安装项目 CUDA 依赖可参考 requirements-day4-cuda.txt。实际运行的框架版本、硬件和种子记录在各组的 config.json。下方命令中的路径替换为该压缩包的路径，训练写入新目录。

```sh
python runtime/clean.py /path/to/uci-har.zip
python audit_replay.py /path/to/uci-har.zip
python runtime/run.py /path/to/uci-har.zip --output new-results
python report.py --results new-results --out new-report
```

runtime/clean.py 按官方 train 后接 test 的行序重构并逐字节核对清单。audit_replay.py 直接从原始文本解码为 32 位浮点数并逐对比对位模式。control/har_split.json 是旧随机划分，仅用于阳性对照。runtime/run.py 在训练前重新核对数据、清单和所有边界条件，失败即停止。可以用 --only 加单个方法名选择运行，最终汇总需要四组全部完成。

## 实现与边界

- runtime/ 下包含本次训练机使用的源码。公共模型、训练与 OT 内核来自 Day 4 归档，固定前缀工具来自 Day 5。runtime/step16_server.py 约束四个组的初始化、分簇、方向和聚合，runtime/run.py 为本实验入口。
- 受试者编号与活动编号均从 1 开始。har_split_clean.json 的窗口索引从 0 开始。每个受试者每个活动均留出连续 2 窗间隔。subject_activity.csv 逐一列出 180 个切点的样本数量。
- 方向层在四组中统一。R1 分簇使用已知前缀坐标，先分簇再执行各方法的聚合。稠密配对实验仅改变方向基准。Legacy 受统一首轮和方向层约束。R20 冻结的域对应关系仅用于事后评估，summary.json 内复用旧评估代码中的 rotation 字段名，在 HAR 中含义为标签偏移域。
- 各组共用 seed 42。单次测量的耗时会随环境及初始化变化。原始窗口文件不含独立时间戳或录制段编号。请勿将精确半窗匹配为零解读为录制会话独立或受试者外泛化。
