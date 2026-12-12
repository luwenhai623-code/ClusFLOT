# Step 23 复核说明

[汇总报告](report.md) · [分表目录](tables/) · [完整性台账](integrity.json) · [验证选参](selection_step23.json) · [新轨迹](results/) · [历史对照](frozen/results/)

## 无需 GPU 的复算

使用 Python 3.11。进入解压后的 `step23` 目录或仓库的 `artifacts/step23`，执行以下命令。复算只需标准库和打包文件，不联系外网，也不读取原始数据集。

```sh
python -B verify_bundle.py
```

脚本先核对根目录 `SHA256SUMS` 的文件清单、字节哈希和父归档哈希，再在临时目录由日志重建表格、报告与完整性台账，逐字节比较。CSV 和 JSONL 保留原始行尾，请关闭 Git 的行尾转换或使用 Release ZIP。若 Python 主次版本与复算环境不同，标准库的浮点求和或文本编码差异可能影响逐字节校验。

- `checks/unit.json` 列出本地单测。安装 PyTorch、POT、NumPy 和 SciPy 后可用 `python -B -m unittest discover -s . -p "test_*.py" -v` 重跑。模型路径测试只用合成输入。36 项单测中有 2 项额外使用外部原始数据压缩包进行加载和样本归属重放。运行完整单测时，将环境变量 `CLUSFLOT_DATA` 指向存有 `uci-har.zip` 和 `cifar-10-python.tar.gz` 的本地目录。缺少它们会跳过这两项，其余 34 项可独立运行。解压后复测时通过该变量指定原始数据，不将其写入发布包。
- `checks/recompute.json` 记录解压候选包后复算的目标文件哈希。封包脚本在加入该凭据后再次解压最终 ZIP 并复查全部数据与单测。ZIP 外部另附 SHA-256。
- `frozen/` 仅包含本轮依赖的旧文件，以 [Step 21–22](https://github.com/luwenhai623-code/ClusFLOT/tree/cd68e8645547f6b65218b421d2c0dfb192930eb2/artifacts/step21_22) 完整清单为父凭据。父清单还有本包未使用的文件，复算时由 `report23.verify_inputs` 逐一核验实际引用的子集。原始信号、图像与设备 UUID 不入包。
- `results` 下每条训练轨迹保留原始 `config.json`、`clients.jsonl`、`rounds.csv`、`summary.json`。额外的 `bench-*` 目录只含固定快照计时凭据。表格中同一条轨迹可以用于多个对照，按目录计数时只计一次。分叉前的日志按分支保留。
- `selection_step23.json` 与 `results/selection/selection_step23.json` 完全一致。外层 HAR 使用 7,954 个训练窗、1,985 个独立测试窗。验证只在原训练窗的允许列表内使用 6,164 个拟合窗、1,430 个验证窗，另 360 窗隔离。四点网格按三个重复 R21–40 全员验证 Post 宏均值最大选择，相同取小值。23B–D 的 HAR λ=0 和 CIFAR λ=0.01 为预先指定值。独立重复的检测门限直接读取 `locks/operating.json`。

## 从头运行

GPU 复跑只允许同一台冻结机器，环境和设备摘要在 `frozen/common21.py` 校验。版本见 `frozen/requirements-day4-cuda.txt`。在**新目录**下复制本包的脚本、`locks`、`frozen`、`reference23.json`，保留旧对照，使用空的新 `results` 目录。原始 UCI-HAR ZIP 和 CIFAR-10 Python 数据包路径由执行者提供。主脚本会校验分配锁、算法内核、验证凭据与历史复演，遇到不一致立即停止。为防止复用其他运行产生的日志，请勿在归档内直接重训。

```sh
python -B -u validate23.py --har HAR_ZIP
python -B -u retrain23.py --har HAR_ZIP --cifar CIFAR_TAR_GZ
```

原始执行中，`wait23.py` 等待验证完成，并在工作站用父归档生成参考指纹和分配向量。传输收据见 `transport23.json`。离线包已包含这些输入，复跑时无需调用该排队脚本。

`run23.py` 在 CIFAR rep3 开始训练前因 JSON 数字键和字符串键排序不同而中止。已完成的 106 条轨迹保持原始哈希。`resume23.py` 使用同一分配器，要求原始 JSON 字节、解析后的对象和逐图归属字节都一致，再单独执行两个 CIFAR 独立重复，共 12 条。完整重跑入口 `retrain23.py` 自动选用对应加载器。

`results/main.stdout.log` 保留首次测试进程至最后一个成功重复为止的标准输出。包含私人目录的异常堆栈不在公开包内，原因与修复过程见上文。每条轨迹的逐轮、逐客户端原始文件均未改写。

训练机为每条轨迹生成临时 ZIP 以便传输。校验并取回各目录下原始文件后再在工作目录运行报告和打包脚本。服务器耗时只在原设备上测量，复算时保留原值。新计时会受系统负载影响。重跑统计前应保留原始归档独立副本。

## 实验索引

|目录后缀|处理方式|
|---|---|
|`val00 / val01 / val10 / val100`|验证 λ 为 0、0.01、0.1、1，每个方法三个重复|
|`zero / zstatic`、`chosen / cstatic`|SubFLOT 的零正则与按需补跑的验证选中值，前 20 轮共享。Hybrid 的 chosen 仅在选中非零值时补跑突变|
|`dense-base`|HAR λ=0 稠密下行、上行和方向坐标，R1 上传及分簇与 Unified 核验|
|`min_nonsrc_matched / min_nonsrc_all`|R21 固定方向法迁出名单或全部报警者迁出，R22 起两者均用非源簇最小残差|
|`cross / margin`|R21 聚合后分叉，R22 起全部跨簇或仅低间隔跨簇需要确认，0.05 仅为探索值|
|`wave / wave_cross / wave_margin`|从 R1 启用指定规则，R16 与 R26 依次切换四人和五人|
|`warm`|CIFAR 首轮 30 人，R2–40 与旧部分参与轨迹逐轮共用 18 人名单|
|`base`、`eqcomposite / eqdirection / eqresidual`|rep3、rep4 的独立重复和锁定门限对照|

`mech23.py` 在内存中给已校验的接收内核应用局部策略变更。三种通道方案均复用原模型和客户端训练代码。原归档只有 R20 状态、共享日志及 R21 决策输入的哈希。R21 终态由同一 R20 快照、同一批上传复演两次得到，另校验历史原始日志至 R21 及方向法 R22 整行。分叉不使用评估标签。域映射、正确到达、误迁等评价在离线脚本中计算。
