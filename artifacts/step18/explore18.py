"""Self-contained comparison page. Static data, native radio controls, no external assets."""
from html import escape
from matrix18 import DATA, ARMS

NAMES={'full':'Unified · Full','prefix':'Clustered-Prefix','dense':'DenseOT','no-sar':'w/o SAR',
       'constant':'Constant SAR','none':'No Mig & No Reset','mig':'Mig-Only','reset':'Reset-Only'}
COLORS={'full':'#007565','prefix':'#2751a3','dense':'#ad4a24','no-sar':'#ad4a24','constant':'#2751a3',
        'none':'#596875','mig':'#2751a3','reset':'#ad4a24'}
PANELS={'a':('A　通道映射',('prefix','dense','full')),
        'b':('B　SAR 正则',('no-sar','constant','full')),
        'c':('C　漂移响应',('none','mig','reset','full'))}
GROUPS={'shift_post':'漂移组 9 人','control_post':'对照组 21 人','all_post':'全体 30 人','narrow_post':'窄端 7 人'}
DATASETS={'har':'UCI-HAR','cifar':'CIFAR-10'}
STYLE="""
*{box-sizing:border-box}body{background:#f3f6f8;color:#172c40;margin:0;font:15px/1.65 system-ui,"PingFang SC",sans-serif;
font-variant-numeric:tabular-nums}main{max-width:1280px;margin:auto;padding:32px 22px}h1{font-size:clamp(23px,3.6vw,36px);line-height:1.3;letter-spacing:-.4px;margin:8px 0}
h2,h3{margin:0 0 9px}h2{font-size:21px}h3{font-size:17px}p{margin:7px 0 14px;color:#425769}header{margin-bottom:24px}
.kicker{font-size:12px;letter-spacing:1.6px;color:#00665c;font-weight:750}section{background:white;border:1px solid #dde6ea;border-radius:12px;padding:18px;margin:16px 0}
button,label{cursor:pointer}label{background:#edf2f6;display:inline-block;padding:6px 13px;border-radius:6px;margin:4px 4px 4px 0;font-size:14px}
input{opacity:0;position:absolute;width:1px;height:1px}input:checked+label{background:#193e56;color:white}input:focus-visible+label{outline:3px solid #ff9730}
.panel,.plot{display:none}.legend{display:flex;gap:8px 24px;flex-wrap:wrap;margin:17px 0 8px;font-size:13px;font-weight:600}
.charts{grid-template-columns:1fr 1fr;gap:16px}figure{margin:0;min-width:0;padding-top:9px}figcaption{font-weight:650}
svg{width:100%;height:auto;display:block}svg text{font-size:12px;fill:#526579}circle:hover{r:5px}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:right;white-space:nowrap;padding:8px 7px;border-bottom:1px solid #e3e9ee}
thead th{font-weight:600;color:#53677c;background:#f5f8fa}th:first-child{text-align:left;position:sticky;left:0;background:white}
tbody th{font-weight:550}tbody tr.full,tbody tr.full th{background:#e4f4ef;color:#04594b;font-weight:730}
tbody tr:hover,tbody tr:hover th{background:#fef5db}small{color:#526579}a{color:#056758}
@media(max-width:820px){.charts{grid-template-columns:1fr}main{padding:14px}section{padding:12px}}
@media print{body{background:white}main{padding:0}section{break-inside:avoid}table{font-size:9px}td,th{padding:4px 3px}.scroll{overflow:visible}}
"""


def graph(d,arm_list,field,index):
    label=DATASETS[d]+' · '+GROUPS[field]+' · Post'
    x=lambda t:44+(t-1)*13
    y=lambda a:239-220*a
    items=[f'<figure><figcaption>{escape(label)}</figcaption>',
           f'<svg viewBox="0 0 572 276" role="img" aria-label="{escape(label)}"><title>{escape(label)}</title>',
           f'<rect x="{x(20.5)}" y="19" width="253.5" height="220" fill="#f4f7fa"/>']
    for t in (1,5,10,15,20,25,30,35,40):
        items.append(f'<text x="{x(t)}" y="260" text-anchor="middle">R{t}</text>')
    for v in range(0,101,20):
        h=y(v/100)
        items.append(f'<path stroke="#dbe4eb" d="M44 {h}H551"/><text x="38" y="{h+4}" text-anchor="end">{v}%</text>')
    items.append(f'<path d="M{x(20.5)} 19V239" stroke="#546576" stroke-dasharray="3 4"/><text x="{x(21)+3}" y="13">R21 漂移</text>')
    for a in arm_list:
        values=[v[field] for v in index[d+'-'+a]]
        coords=' '.join(f'{x(t)},{y(v):.2f}' for t,v in enumerate(values,1))
        dash={'none':'3 3','reset':'7 3','dense':'5 3','no-sar':'7 3'}.get(a,'none')
        color=COLORS[a]
        items.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.3" stroke-linejoin="round" stroke-dasharray="{dash}"/>')
        for t,v in enumerate(values,1):
            tip=escape(f'{NAMES[a]} · R{t} · {v:.2%}')
            items.append(f'<circle cx="{x(t)}" cy="{y(v):.2f}" r="2" fill="{color}"><title>{tip}</title></circle>')
    items.append('</svg></figure>')
    return ''.join(items)


def table(d,stats):
    headers=['方案','漂移组<br>21–25','漂移组<br>21–40','漂移组<br>40','对照组<br>40','全体<br>40',
             '窄端<br>40','窄端<br>22–40','波动<br>pp','前期报警<br>/ 机会','对照报警<br>/ 机会','EMD']
    fields=['r21_25_shift','r21_40_shift','r40_shift','r40_control','r40_all','narrow_r40','narrow_r22_40']
    parts=[f'<section><h2>{DATASETS[d]}　消融汇总</h2><div class="scroll"><table><thead><tr>']
    parts.extend(f'<th scope="col">{h}</th>' for h in headers)
    parts.append('</tr></thead><tbody>')
    for arm in ARMS:
        r=stats[d+'-'+arm]
        parts.append(f'<tr class="{arm}"><th scope="row">{escape(NAMES[arm])}</th>')
        cells=[f'{r[f]:.2%}' for f in fields]+[f"{r['narrow_mad_pp']:.2f}"]+[
            f"{r[t+'_alarms']}/{r[t+'_eligible']}" for t in ('before','control')]+[str(r['total_emd'])]
        parts.extend(f'<td>{val}</td>' for val in cells)
        parts.append('</tr>')
    parts.append('</tbody></table></div></section>')
    return ''.join(parts)


def controls(name,options):
    return ''.join(f'<input type="radio" id="{k}" name="{name}" {"checked" if j==0 else ""}><label for="{k}">{v}</label>'
                   for j,(k,v) in enumerate(options.items()))


def document(stats,curves):
    selectors=''.join('#'+a+':checked~.panel-'+a+'{display:block}' for a in PANELS)
    selectors+=''.join('#'+f+':checked~.panel .plot-'+f+'{display:grid}' for f in GROUPS)
    index={k:[r for r in curves if r['key']==k] for k in stats}
    content=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
             '<title>ClusFLOT · Step 18 双数据集消融</title><style>',STYLE,selectors,'</style><main>',
             '<header><div class="kicker">CLUSFLOT　/　STEP 18　·　SEED 42</div><h1>突变漂移下的准确率与波动</h1>',
             '<p>每个数据集 30 位客户端。第 21 轮起，9 人改变分布，21 人保留原分布。两张图显示各组本地训练后的宏平均准确率。</p></header>',
             '<section><h2>逐轮对照</h2>',controls('contrast',{k:x[0] for k,x in PANELS.items()}),'<br>',controls('cohort',GROUPS)]
    for panel,(_,arms) in PANELS.items():
        content.append(f'<div class="panel panel-{panel}"><div class="legend">')
        content.extend(f'<span style="color:{COLORS[a]}">● {escape(NAMES[a])}</span>' for a in arms)
        content.append('</div>')
        for field in GROUPS:
            content.append(f'<div class="plot charts plot-{field}">')
            content.extend(graph(d,arms,field,index) for d in DATA)
            content.append('</div>')
        content.append('</div>')
    content.append('<small>悬停数据点查看数值。Full 为单射下行、Sparse OTA、迁移门控 SAR、定向迁移与代理重置的共同参照。</small></section>')
    content.append('<p>窄端为 ρ = 0.75 的 7 人。波动按每人 R22–40 的相邻轮绝对差计算，单位为百分点。曲线展示组均值，可能掩盖个体波动。前期报警覆盖 R1–20 全体，后期报警只计 R21–40 对照组。</p>')
    content.extend(table(d,stats) for d in DATA)
    content.append('<p>单种子描述性结果。<a href="report.md">实验口径</a>　<a href="contrasts.csv">配对差值</a>　<a href="narrow_clients.csv">窄端逐人明细</a></p></main></html>')
    return ''.join(content)
