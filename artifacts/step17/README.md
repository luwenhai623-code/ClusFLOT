# ClusFLOT · Step 17

[实验报告](report.md) · [静态](static.csv) · [突变](abrupt.csv) · [渐进](gradual.csv) · [42 组逐次结果](per_run.csv) · [1,680 轮记录](rounds.csv) · [一致性检查](integrity.json)

本归档保留 Step 16 冻结清单、两组原始复用记录和训练机回执，另含 Step 17 的 40 组 CUDA 记录。结果目录按“场景-种子-方法”命名，单组包含 config.json、rounds.csv、clients.jsonl 和 summary.json。源数据压缩包与软件环境需另备。

## 离线复算

Python 3.11 及以上，仅需标准库。先在解压后的根目录执行以下命令，原始输出不会被覆盖。

```sh
python verify_bundle.py
python report17.py --out replay
```

报告脚本从每位受试者的测试正确数和测试样本数重新计算指标。它校验全部轮次的训练预算，核对每轮的检测窗口、报警、迁移与 EMD 计数，比较各种子下前缀起点和漂移前的逐人测试结果。复用文件的 SHA-256 保存在 results/reused_files.json，两个训练阶段的源码与划分回执见 results/worker_audit.json 和 results/step17_worker.json。保留原始文件换行符以便校验。

表格使用 0–1 的准确率和报警率，字段名含 pp 的差值以百分点表示。*_sd 是种子间样本标准差，单种子不计算。*_moves 只计算实际变动的人次。无检测器的事件字段为空。可用轨迹表中的 key 和 round 回查每次运行的原始记录。

## 数据门槛

本次 HAR 仅允许使用 har_split_clean.json，SHA-256 为 `634a02ad6637be1aa72c0980a21512c2099b9b92a85da31c5576791096656e46`。每人每类按官方行序留出 2 个交界窗口。control/har_split.json 只作为审计用阳性对照，不是训练入口。原始 UCI HAR 外层 ZIP 的 SHA-256 为 `c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031`。

以下 DATA.zip 代表原始外层 ZIP，其中应含 UCI HAR Dataset.zip。环境版本见 requirements-day4-cuda.txt 及训练机回执。数据验证和阶段检查无需训练。

```sh
python runtime/clean.py DATA.zip
python audit_replay.py DATA.zip
python check_schedule.py DATA.zip --output replay-schedule.csv
```

check_schedule.py 重建 5 个渐进阶段的标签映射，验证未换窗、每人映射数量和嵌套性。gradual_counts.csv 记录每人每侧各阶段的样本数及变更掩码摘要。原始 30 名受试者的各活动划分数见 subject_activity.csv。

## 重跑 40 组新实验

训练入口在本目录的 run17.py，matrix.py 定义 42 组清单并排除 2 个复用组。保留旧源码仅用于复现共同内核以及检查文件指纹。请勿用 runtime 中的历史命令行入口运行本次实验。

```sh
python run17.py DATA.zip --output new-results
python attach_reuse.py new-results
python report17.py --results new-results --out new-report
```

训练入口检查 RTX 5060 Ti、PyTorch 2.9.1+cu128、POT 0.9.7.post1 和冻结清单，禁用 CPU 回退。按组顺序运行，完成一组即保存结果和可单独回传的 ZIP。重复执行时会跳过已完成组。仅测试单组可用 --only static-42-HeteroFL。attach_reuse.py 只向新结果目录补入两组已冻结日志及收据，也会检查已有文件是否一致。不同硬件、软件或数值路径可能改变训练结果和耗时。

## 复核要点

- 30 名受试者每轮均参加训练。协议种子固定为 42，初始化与本地批次种子按 42、43、44 配对。三个场景均在同一训练机运行，统计过程不参与模型选择。
- R1 统一采用前缀，MSCFL 从 R2 开始训练与生成 L1 掩码，R4 开始具备汉明比较条件。SubFLOT 在 R1 仅上行求解，之后每轮独立下行和上行，总 EMD 为 60 + 39 × 120 = 4,740。
- 三个单全局基线中 HeteroFL、FedRolex 使用交叉熵，SubFLOT 保留代理融合与标准 SAR。MSCFL 也使用交叉熵。Prefix 和 Unified 使用同样的代理融合系数、漂移重置与迁移感知 SAR。配置中的 sar_lambda 表示公共配置值，effective_sar_lambda 和客户端实际 sar_weight 字段区分适用范围。
- 静态情形仍保留预先指定的 9 人名单用于核验，标签始终不切换。实际改簇人次以连续两轮的持久簇编号计算，初次分配不计。在 MSCFL 中，部分未报警者可能因整体重聚类而改簇。
- 公共前缀分簇协议保留历史可执行依赖。所有训练结果按日志公布，不依据性能筛选随机种子或变体。
