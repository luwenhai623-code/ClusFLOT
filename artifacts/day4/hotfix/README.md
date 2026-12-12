# CIFAR-10 历史诊断 · Step 3–15

本目录补齐 Day 4 开发期间的诊断记录，各阶段改变了模型、初始化、场景或训练轮数。复现实验请按每个目录的配置运行，比较冻结后的方法请查阅 [Day 4 收官结果](../final-cifar/README.md)。

| 阶段 | 主要检查 | 记录 |
| --- | --- | --- |
| 3 | 仅分类头首轮聚类 | [诊断](step3/label-head-only/diagnostic.json) · [目录](step3/label-head-only/) |
| 4 | 移除 BN 与调整融合系数 | [诊断](step4/label-no-bn-alpha07/diagnostic.json) · [目录](step4/label-no-bn-alpha07/) |
| 5 | 单射匹配与稀疏回写 | [诊断](step5/sparse-ota/diagnostic.json) · [目录](step5/sparse-ota/) |
| 6 | 稀疏聚合验证 | [诊断](step6/sparse-validation/diagnostic.json) · [目录](step6/sparse-validation/) |
| 7 | 双端公共前缀 | [诊断](step7/common-prefix/diagnostic.md) · [目录](step7/common-prefix/) |
| 8 | 组内去均值与预热 | [诊断](step8/centered-warmup/diagnostic.md) · [目录](step8/centered-warmup/) |
| 9 | 分层去均值 | [诊断](step9/layerwise-warmup/diagnostic.md) · [目录](step9/layerwise-warmup/) |
| 10 | 分类头偏置与均方根缩放 | [诊断](step10/bias-rms-warmup/diagnostic.md) · [目录](step10/bias-rms-warmup/) |
| 11 | GroupNorm 健康度检查 | [诊断](step11/groupnorm-health/diagnostic.md) · [目录](step11/groupnorm-health/) |
| 12 | 首轮 Embedding C 对照 | [诊断](step12/groupnorm-r1-40/report.md) · [目录](step12/groupnorm-r1-40/) |
| 13 | 旋转域漂移与分类头消融 | [诊断](step13/groupnorm-drift-head/report.md) · [目录](step13/groupnorm-drift-head/) |
| 14 | 活跃坐标与首层方向 | [诊断](step14/active-direction/report.md) · [目录](step14/active-direction/) |
| 15 | 簇均值方向 | [诊断](step15/cluster-mean-direction/report.md) · [目录](step15/cluster-mean-direction/) |

Step 3–6 保留当时的配置、逐轮和逐客户端日志及诊断 JSON。Step 7–15 另存各阶段的源码快照、校验信息与诊断文档。Step 1 和 Step 2 已在此前发布。

公开副本将本机 SSH 别名替换为通用占位名 clusflot-gpu，将一处 Windows 用户目录替换为 %USERPROFILE%，并把该控制台日志转为 UTF-8。相关副本的校验引用已同步更新。[变更清单](PUBLICATION.json) 保留原始摘要和公开摘要。训练源码 ZIP、配置、轮次表、逐客户端记录和单次汇总保持原始字节。
