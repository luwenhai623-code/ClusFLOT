"""Build the Step12 report from the audited four fixed experiment cells."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
result = json.loads((ROOT / 'comparison.json').read_text())
integrity = json.loads((ROOT / 'integrity.json').read_text())
lines = [
    '# Step 12：GroupNorm + R1 Embedding C 的 40 轮对照', '',
    '两个场景各完成 ClusFLOT 与 HeteroFL 的 40 轮、seed=42 实验，共 160 个联邦轮次、4,800 条客户端轮记录。以下报告固定 R40，不择取最佳轮次。', '',
    '**结论：本次 seed=42 的 Feature-static 在 Pre/Post 均领先；Label-static 的 Pre 更高，但 Post 落后，未实现双场景训练后准确率同时领先。**', '',
    '## R40 宏平均准确率', '',
    '| 场景 | Clus Pre | Hetero Pre | Pre 差值 | Clus Post | Hetero Post | Post 差值 |',
    '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
]
for scenario, data in result['scenarios'].items():
    c, h = [data['methods'][m]['r40_overall'] for m in ('clusflot', 'heterofl')]
    margin = data['r40_clusflot_minus_heterofl']
    lines.append(f"| {scenario} | {100*c['macro_pre']:.4f}% | {100*h['macro_pre']:.4f}% | {margin['macro_pre_pp']:+.4f} pp | {100*c['macro_post']:.4f}% | {100*h['macro_post']:.4f}% | {margin['macro_post_pp']:+.4f} pp |")
lines += ['', 'Pre 是该轮下发模型的本地测试准确率，Post 是本地训练后的测试准确率。宏平均对 30 个客户端等权，不按测试样本数加权。差值始终为 ClusFLOT 减 HeteroFL。', '',
          '## 全程静态误触发与迁移', '',
          '| 场景（ClusFLOT） | 触发事件 | 全客户端轮次 | 事件率 | 可检测轮次 | 可检测事件率 | 跨簇迁移事件 |',
          '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
for scenario, data in result['scenarios'].items():
    d = data['methods']['clusflot']['detector']
    lines.append(f"| {scenario} | {d['trigger_events']} | {d['total_client_rounds']} | {100*d['trigger_event_rate_all_client_rounds']:.4f}% | {d['eligible_opportunities']} | {100*d['trigger_event_rate_per_eligible_opportunity']:.4f}% | {d['migration_events']} |")
lines += ['', '两个场景没有注入数据漂移，所以所有检测触发均计入静态误触发事件。主口径分母为 40×30=1200；辅助口径只统计已有阈值且 migration_age≥3 的客户端轮次。按事件计数，同一客户端可多次出现，不等同于触发过的客户端比例。R1 首次分簇不算跨簇迁移。HeteroFL 没有漂移检测器，检测率为不适用，不能用其零触发与 ClusFLOT 作检测精度比较。', '']
for scenario, data in result['scenarios'].items():
    d = data['methods']['clusflot']['detector']
    lines.append(f"{scenario} 触发记录 `[轮次, 次数]`：`{d['rounds_with_flags']}`。")
    lines.append('')
lines += ['## 四档剪枝率的 R40 表现', '',
          '| 场景 | rho | 客户端数 | Clus Pre | Hetero Pre | Clus Post | Hetero Post | Post 差值 | Clus 全程触发/客户端轮次 |',
          '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |']
for scenario, data in result['scenarios'].items():
    for rho in ('0.0', '0.25', '0.5', '0.75'):
        c, h = [data['methods'][m]['r40_by_rho'][rho] for m in ('clusflot', 'heterofl')]
        assert c['clients'] == h['clients']
        lines.append(f"| {scenario} | {rho} | {c['clients']} | {100*c['macro_pre']:.4f}% | {100*h['macro_pre']:.4f}% | {100*c['macro_post']:.4f}% | {100*h['macro_post']:.4f}% | {100*(c['macro_post']-h['macro_post']):+.4f} pp | {c['trigger_events_40rounds']}/{c['client_rounds']} |")
lines += ['', '`rho.csv` 另含各档本地训练前后变化（Post−Pre）、CE/SAR 损失、迁移次数、检测资格分母及 R39 Post→R40 Pre 变化。', '',
          '## 配置与 R1 复核', '',
          '共同设置为 CIFAR10CNN 四层卷积 32→64→128→256，每层卷积后使用 GroupNorm(1,C,affine=False)，N=30，剪枝率计数 8/8/7/7，seed=42，local_epochs=3，batch_size=128，SGD lr=0.01、momentum=0.9、weight_decay=5e-4。两个方法使用相同数据划分、初始化权重及 BF16 autocast/FP32 参数精度。Feature 为 0°/90°/180° 三域，Label 为 Dirichlet beta=0.3。', '',
          'ClusFLOT 使用 Sparse OTA、常规 alpha=0.7、重置 alpha=0.9、SAR lambda=0.01、R1 Embedding C。第一轮按前缀下发，C 由按 rho 居中并 L2 归一化的 conv1 公共前缀更新，以及全局居中并 L2 归一化的完整参考维度的 classifier 更新拼接（上传和实际下发锚点使用同一 Sparse OT 映射，未观测权重坐标置零）；执行一次 Ward 后立即按簇 Sparse OTA 聚合，不再等待 R5，也不复制统一聚合模型作为三个簇模型。R2 起沿用原缓存、检测和迁移流程，未调整阈值窗口或相对噪声地板。R1 的初始得分仍进入原有检测历史，首个可检测轮次为 R6。', '',
          'HeteroFL 保留固定前缀切片与样本加权坐标聚合，alpha=1、无 SAR；这是方法自身差异。共同训练预算一致，没有为其添加 ClusFLOT 专用的正则或融合。GroupNorm 没有可学习参数或运行统计，初始化 Conv/Linear 参数哈希相同不代表与历史无归一化模型的前向架构相同。', '',
          '| 场景 | R1 与 Step11 完全匹配的客户端 | 输入哈希一致 | C 簇编号一致 |',
          '| --- | ---: | ---: | ---: |']
for scenario, data in integrity['scenarios'].items():
    replay = data['step11_r1_C_replay']
    fields = replay['matches_by_field']
    lines.append(f"| {scenario} | {replay['fully_matching_clients']}/30 | {fields.get('input_sha256', 0)}/30 | {fields.get('cluster_candidate_c', 0)}/30 |")
    if replay['mismatched_fields_by_client']:
        lines.append(f"\n该场景 R1 不一致字段：`{replay['mismatched_fields_by_client']}`。\n")
lines += ['', 'R1 复核还包括每个客户端的 Pre/Post、去除 Step11 梯度遥测后的训练记录和原始/居中/单位化更新范数。旧 R1 辅助门槛已按本次用户要求取消；未据这些门槛重新调参。', '',
          '## 完整性、限制与文件', '',
          '47 项测试通过，包含 R1 C 向量和 Step11 的逐位一致性、只执行一次 Ward、复用聚合所需的 OT、实际簇内聚合与 R2 缓存下发。GPU 四组原始日志均完成 40 轮，审计重放检测窗口、冷却、重置和 EMD 计数，并核对训练样本数、优化步数、准确率分子分母及逐轮通信统计。', '',
          '这是整套 ClusFLOT 方法与 HeteroFL 的单个 seed 固定配置比较；聚类、聚合、alpha、SAR 均存在方法差异，不能把对照收益单独归因于 R1 Embedding C 或 GroupNorm。两个场景均未注入漂移，也不能据此评估漂移召回、检测延迟或迁移正确率。正差值只能说明本次运行领先，不能作为多种子统计显著性或跨数据集稳健性的证据。没有追加调参、删除未达预期的轮次或以最佳轮次替代 R40。日志中的 FLOPs 仍只计 Conv/Linear，不包含 GroupNorm，不能作为完整训练 FLOPs。', '',
          '- `comparison.json` / `summary.csv`：总体结果与方法差值。',
          '- `rho.csv`：四档剪枝率的完整 R40 结果。',
          '- `integrity.json`：公平性、R1 复核、160 轮与 4,800 条客户端记录审计。',
          '- `<scenario>/<method>/seed-42/`：原始 config、rounds.csv、clients.jsonl、summary。',
          '- `reproducibility/`：实际运行源码、Step11 差异、测试、命令、控制台日志和审计脚本。',
          '- `raw-log-sha256.json`：16 个原始结果文件的哈希。', '']
(ROOT / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
hashes = {}
for scenario, data in result['scenarios'].items():
    for method in data['methods']:
        for name in ('config.json', 'rounds.csv', 'clients.jsonl', 'summary.json'):
            path = ROOT / scenario / method / 'seed-42' / name
            hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
(ROOT / 'raw-log-sha256.json').write_text(json.dumps(hashes, indent=2) + '\n')
print('Wrote report.md and hashes for 16 original result files')
