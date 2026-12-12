"""Build an offline CIFAR-10 audit viewer from the two audited Step 19 CSVs."""

from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import math

ROOT = Path(__file__).resolve().parent
METHODS = ("clusflot", "prefix", "mscfl", "heterofl", "fedrolex", "subflot")
ENDPOINTS = ("r40_all", "r40_shift", "r40_control", "r21_25_shift", "r21_40_shift")
COHORTS = ("all", "shift", "control")
SCORES = tuple(f"{s}_{p}" for s in ("post", "pre") for p in ENDPOINTS)
CURVES = tuple(f"{s}_{g}" for s in ("post", "pre") for g in COHORTS)
EXTRA = ("gain_all_pp", "gain_shift_pp", "gain_control_pp", "narrow_r40", "narrow_r22_40",
         "narrow_mad_pp", "emd", "server_s", "p95_s", "peak_s")
EVENTS = ("before_alarms", "before_eligible", "control_alarms", "control_eligible",
          "reclusters", "moves", "hits_r21", "already_r21", "correct_r21", "moved_wrong_r21",
          "stayed_wrong_r21", "missed_r21", "departed_r21", "ambiguous_r21")


def records(directory):
    units = {}
    for name, fields in [("units", SCORES + EXTRA + EVENTS), ("rounds", CURVES)]:
        with (directory / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            required = {"rep", "method", *fields}
            if name == "rounds":
                required.add("round")
            missing = required.difference(reader.fieldnames or [])
            if missing:
                raise ValueError(f"{name}.csv missing {sorted(missing)}")
            for row in reader:
                rep = int(row["rep"].removeprefix("rep"))
                method = row["method"]
                key = f"{rep}/{method}"
                if rep not in range(3) or method not in METHODS:
                    raise ValueError(f"Unexpected replicate or method {key}")
                values = {}
                for field in fields:
                    if field in EVENTS and method not in ("mscfl", "prefix", "clusflot"):
                        continue
                    value = float(row[field])
                    if not math.isfinite(value):
                        raise ValueError(f"{key} {field} is not finite")
                    if field in SCORES + CURVES + ("narrow_r40", "narrow_r22_40") and not 0 <= value <= 1:
                        raise ValueError(f"{key} {field} should be in [0,1]")
                    values[field] = value
                if name == "units":
                    if key in units:
                        raise ValueError(f"Duplicate unit {key}")
                    units[key] = {**values, "series": [None] * 40}
                else:
                    t = int(row["round"])
                    if t not in range(1, 41) or units[key]["series"][t-1] is not None:
                        raise ValueError(f"Bad or duplicate round {key} R{t}")
                    units[key]["series"][t-1] = values
    if len(units) != 18 or any(None in u["series"] for u in units.values()):
        raise ValueError("Expected 18 units with 40 complete rounds each")
    return units


HTML = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>ClusFLOT · CIFAR-10 配对重复审计</title>
<style>
*{box-sizing:border-box}
:root{--fg:#182e3c;--muted:#526775;--subtle:#647789;--line:#dce5e9;--teal:#006f67;--warm:#a8401a;--pale:#f4f8f9}
body{margin:0;background:var(--pale);color:var(--fg);font:14px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1250px;padding:24px 30px 40px;margin:auto}
header,.spread,.controls,.buttons,.brand,nav{display:flex;align-items:center;flex-wrap:wrap;gap:10px}
header,.spread{justify-content:space-between}
header{border-bottom:1px solid var(--line);padding-bottom:15px}
.brand{font-size:16px;font-weight:720;letter-spacing:.1px}
.brand small{font-size:12px;letter-spacing:1.5px;border-left:1px solid #c5d2d7;padding-left:12px;color:var(--teal)}
nav{font-size:13px;gap:18px}
a{color:var(--teal);text-underline-offset:4px}
h1,h2,p{margin:0}
h1{font-size:clamp(24px,3.2vw,36px);letter-spacing:-.7px;line-height:1.25;margin:25px 0 9px}
h2{font-size:19px;font-weight:700;line-height:1.45}
p,small{color:var(--muted)}
p{margin-top:6px}
small,.help{font-size:12px}
.controls{margin:19px 0 0;gap:12px 25px}
fieldset{display:flex;align-items:center;min-width:0;margin:0;padding:0;border:0;gap:12px}
legend{float:left;margin:0;padding:0;font-weight:600;font-size:13px}
.buttons{background:#e4ecef;padding:3px;gap:2px;border-radius:9px}
input[type=radio]{opacity:0;width:1px;height:1px;position:absolute}
input[type=radio]+span{cursor:pointer;display:block;color:#405965;padding:5px 15px;border-radius:6px;font-size:13px;font-weight:600}
input[type=radio]:checked+span{color:white;background:#1c4052}
input[type=radio]:focus-visible+span,select:focus-visible,button:focus-visible{outline:3px solid #ce761a;outline-offset:1px}
section{background:#fff;border:1px solid var(--line);border-radius:14px;padding:20px 23px;margin:17px auto;box-shadow:0 2px 4px #16384903}
.num{font:600 12px ui-monospace,monospace;color:var(--teal);vertical-align:2px;margin-right:10px}
.context{font-size:13px;color:var(--muted)}
select{font:inherit;font-size:13px;color:var(--fg);background:white;border-radius:7px;border:1px solid #c0d1d9;padding:7px}
.plotWrap{display:grid;grid-template-columns:minmax(0,1fr) 245px;gap:24px;align-items:center;margin:13px 0}
#plot{width:100%;display:block;cursor:crosshair;touch-action:pan-y}
#plot text{font-size:12px;fill:#536c7a}
#plot .tick{font-weight:700;fill:#046c63}
#readout{border-left:1px solid var(--line);padding-left:20px}
#readout .spread{border-bottom:1px solid var(--line);margin-bottom:8px;padding-bottom:8px}
#readout small{font-size:12px}
#focusRound{font-size:19px;letter-spacing:-.3px}
button{font:inherit}
.series{width:100%;cursor:pointer;display:flex;gap:7px;align-items:center;padding:7px 3px;background:none;border:none;color:var(--fg);text-align:left;font-size:13px}
.series[aria-pressed=false]{color:#7f8d96;text-decoration:line-through}
.series b{margin-left:auto}
.series:hover,.series:focus-visible{background:#edf5f6;border-radius:5px}
.track{display:flex;align-items:center;gap:9px;color:var(--muted);font-size:12px;margin:3px 0}
#round{accent-color:var(--teal);cursor:pointer;width:100%;min-width:0}
#legend{padding-bottom:4px}
.scroll{overflow-x:auto;margin-top:14px}
table{width:100%;border-collapse:separate;border-spacing:0;white-space:nowrap;font-size:13px}
th,td{text-align:right;padding:10px 9px;border-bottom:1px solid #e8edef;line-height:1.55;background:white}
th:first-child,td:first-child{position:sticky;left:0;text-align:left;z-index:1}
thead th{background:var(--pale);color:#465f6d;font-weight:570;font-size:12px}
tr:last-child>*{border-bottom:0}
tbody th{font-weight:570}
tbody tr:hover>*{background:#f4f8fa}
tbody tr:first-child>*{background:#edf8f5}
td small{font-size:11px;display:block;color:#647989}
td strong{font-weight:560}
.pos{color:var(--teal)}
.neg{color:var(--warm)}
.tip{font-size:12px;color:var(--muted);margin-top:13px}
#pairRows{padding:16px 0 0;display:grid;gap:14px}
.pair{display:grid;grid-template-columns:210px minmax(90px,1fr) 195px;align-items:center;gap:18px}
.pair b{font-weight:580}
.pair span{font-size:13px}
.pair .reading{text-align:right;line-height:1.5}
.reading small{display:block}
.rail{position:relative;height:22px;background:linear-gradient(90deg,#fff3eb 50%,#e9f5f3 50%);border-radius:4px}
.rail:after{content:"";position:absolute;left:50%;height:100%;width:1px;background:#82949e}
.bar{position:absolute;top:4px;bottom:4px;border-radius:3px}
.bar.pos{background:#007f74}.bar.neg{background:#c0582a}
.repDot{position:absolute;top:6px;width:10px;height:10px;transform:translateX(-50%);background:white;border-radius:50%;border:2px solid #193749;z-index:1}
.axis{display:flex;justify-content:space-between;color:var(--muted);font-size:11px}
aside{padding:8px 2px;font-size:13px;color:var(--muted)}
aside strong{color:var(--fg)}
noscript{color:var(--warm)}
@media(max-width:950px){
 main{padding:15px}
 section{padding:16px}
 .plotWrap{grid-template-columns:minmax(0,1fr);gap:10px}
 #readout{border:0;padding:0}
 #legend{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));column-gap:16px}
}
@media(max-width:710px){
 nav{font-size:12px;gap:13px}
 .brand{font-size:14px}
 section{padding:13px;margin:14px auto;border-radius:11px}
 main{padding:12px}
 h2{font-size:17px}
 p{font-size:13px}
 .controls{gap:8px}
 fieldset{width:100%;justify-content:space-between;gap:4px}
 input[type=radio]+span{padding:6px 10px;font-size:12px}
 .pair{grid-template-columns:1fr auto;gap:5px}
 .pair .rail{grid-row:2;grid-column:1 / -1}
 .axis{grid-column:1 / -1}
 .pair .reading{font-size:13px}
 .pair span{font-size:12px}
 .num{margin-right:5px}
 th,td{padding:8px 6px}
 tbody th{font-size:12px}
}
@media(max-width:560px){
 #legend{display:block}
 #legend .series{padding:4px}
 .brand small{font-size:10px}
 .pair b{font-size:12px}
 #pairRows{gap:10px}
 .pair .reading small{font-size:11px}
}
@media print{
 @page{size:landscape;margin:10mm}body{background:white}main{padding:0}section{break-inside:avoid;margin:9px 0;box-shadow:none;padding:10px}
 nav,.controls,.track,.help{display:none}
 .plotWrap{grid-template-columns:minmax(0,1fr) 215px}
 #legend{display:block}
 .scroll{overflow:visible}
 table,th,td,thead th,td small{font-size:10px;padding:4px}
 .rail,.bar{print-color-adjust:exact;-webkit-print-color-adjust:exact}
}
</style>
</head>
<body><main>
<header>
 <div class="brand"><svg aria-hidden="true" width="30" height="30" viewBox="0 0 30 30"><rect width="30" height="30" rx="8" fill="#087268"/><path d="M8 21l6-12 8 10Z" fill="none" stroke="#acded8" stroke-width="1.5"/><g fill="#fff"><circle cx="8" cy="21" r="2.6"/><circle cx="14" cy="9" r="2.6"/><circle cx="22" cy="19" r="2.6"/></g></svg>ClusFLOT <small>STEP 19</small></div>
 <nav><a href="units.csv" download>逐组数据 CSV ↓</a><a href="rounds.csv" download>逐轮数据 CSV ↓</a></nav>
</header>
<h1>CIFAR-10 旋转域漂移的配对比较</h1>
<p>6 种方法，每种方法重复 3 次。30 名客户端每轮全部参与，R21 起每个旋转域各有 3 人切换至下一域。</p>
<noscript>交互图需要启用 JavaScript。可直接读取顶部两份 CSV。</noscript>
<div class="controls">
 <fieldset><legend>配对重复</legend>
 <div class="buttons">
  <label><input type="radio" name="rep" value="mean" checked><span>三次均值</span></label>
  <label><input type="radio" name="rep" value="0"><span>rep0</span></label>
  <label><input type="radio" name="rep" value="1"><span>rep1</span></label>
  <label><input type="radio" name="rep" value="2"><span>rep2</span></label>
 </div></fieldset>
 <fieldset><legend>评估时点</legend>
 <div class="buttons">
  <label><input type="radio" name="phase" value="post" checked><span>Post · 本地训练后</span></label>
  <label><input type="radio" name="phase" value="pre"><span>Pre · 本地训练前</span></label>
 </div></fieldset>
</div>
<section>
 <div class="spread"><h2><span class="num">01</span>逐轮宏平均准确率</h2>
 <select id="cohort" aria-label="查看人群">
  <option value="shift">漂移组 · 9 人</option><option value="all">全体 · 30 人</option><option value="control">对照组 · 21 人</option>
 </select></div>
 <p id="scope" class="context"></p>
 <div class="plotWrap"><div>
 <svg id="plot" role="img" aria-label="40 轮准确率曲线"></svg>
 <div class="track"><span>R1</span><input type="range" min="1" max="40" step="1" value="40" id="round" aria-label="选定轮次"><span>R40</span></div>
 </div><div id="readout"><div class="spread"><b id="focusRound">R40</b><small id="focusStage"></small></div><div id="legend"></div></div></div>
 <div class="help">移动指针、轻触曲线或拖动滑块查看各轮数值。点击方法名称可隐藏或恢复该曲线，不影响下方表格。</div>
</section>
<section>
 <div class="spread"><h2><span class="num">02</span>配对差值</h2>
 <select id="change" aria-label="差值指标">
  <option value="r40_shift">R40 漂移组</option><option value="r40_all">R40 全体</option><option value="r40_control">R40 对照组</option>
  <option value="r21_25_shift">R21–25 漂移组</option><option value="r21_40_shift">R21–40 漂移组</option>
 </select></div>
 <p id="pairCaption" class="context"></p>
 <div id="pairRows"></div>
 <p class="tip">左项减右项，单位为百分点（pp）。正值表示左项准确率更高。Unified 和 Prefix 分别代表 ClusFLOT-Unified 和 Clustered-Prefix。</p>
 <div id="paired" class="scroll"></div>
</section>
<section>
 <div class="spread"><h2><span class="num">03</span>准确率与本地训练变化</h2><span id="accTitle" class="context"></span></div>
 <div id="scores" class="scroll"></div>
 <div id="gains" class="scroll"></div>
 <p class="tip">变化量取每轮 Post 减 Pre，再对 R21–40 等权平均。MSCFL 的 Pre 评估完整下发模型，Post 评估端侧剪枝并训练后的模型。</p>
</section>
<section>
 <div class="spread"><h2><span class="num">04</span>窄端表现与服务器开销</h2><span id="costTitle" class="context"></span></div>
 <div id="costs" class="scroll"></div>
 <p class="tip">窄端波动取 R22–40 各人相邻轮准确率差的绝对值，再对 7 人和 18 对相邻轮等权平均。服务器耗时为下发与接收处理耗时之和，每次重复各取 R21–25 的 5 个耗时，以线性插值计算 p95，再取这 5 轮的最大耗时作为峰值。</p>
</section>
<section>
 <div class="spread"><h2><span class="num">05</span>报警与迁移</h2><span class="context" id="eventTitle"></span></div>
 <div id="alarms" class="scroll"></div>
 <div id="destinations" class="scroll"></div>
 <p class="tip">只列具备检测器的方法。机会数仅计可检测的客户端轮次。MSCFL 的一次报警可引发全局重聚类，未报警者也可能改簇。初始化不计为改簇。</p>
 <p class="tip">用 R20 的簇与旋转域列联表确定最优一一匹配，并在漂移前冻结。并列时按字典序选取。已在目标、正确到达、实际迁错、报警留错、未报未动五项合计 9 人。误移出是已在目标者的子集。若有多个最优目标，或目标域未成为该簇内的唯一众数，归入歧义列。</p>
</section>
<aside>
 <strong>统计单位为配对重复，n = 3。</strong> 同一重复内，六种方法共用数据划分、宽度档位、初始权重与漂移名单。rep0、rep1、rep2 的训练种子分别为 42、43、44。第 2、3 次重复分别重抽各项分配。
 <p>均值视图中的准确率、变化与开销表给出均值 ± 样本标准差，下方小字为最小至最大值。差值先在同一次重复内计算，再跨重复汇总。连续轮次和同一客户端的多次观测不作为独立重复。</p>
</aside>
</main>
<script>
"use strict";
const data = __PAYLOAD__;
const keys = ["clusflot","prefix","mscfl","heterofl","fedrolex","subflot"];
const names = ["ClusFLOT-Unified","Clustered-Prefix","MSCFL","HeteroFL","FedRolex","SubFLOT"];
const short = ["Unified","Prefix",...names.slice(2)];
const color=["#006e65","#395bc3","#b15315","#8e479f","#586e7f","#a03754"];
const dash=["","","7 3","3 3","9 4 2 4","2 5"];
const pairs=[[0,2],[0,1],[0,3],[1,2]];
const endpoints=["r40_all","r40_shift","r40_control","r21_25_shift","r21_40_shift"];
const labels=["R40 全体","R40 漂移组","R40 对照组","R21–25 漂移组","R21–40 漂移组"];
const $=id=>document.getElementById(id);
const avg=v=>v.reduce((a,b)=>a+b,0)/v.length;
const sd=v=>Math.sqrt(v.reduce((s,x)=>s+(x-avg(v))**2,0)/(v.length-1));
const fmt=(x,n=2,sign=false)=>((sign&&x>0&&+x.toFixed(n)!==0)?"+":"")+((+x.toFixed(n)===0?0:x).toFixed(n)).replace("-","−");
const signClass=x=>+x.toFixed(2)===0?"":x>0?"pos":"neg";
const allReps=[0,1,2];
let reps=allReps,phase="post",cursor=40,selected=new Set(keys);
const unit=(r,i)=>data[r+"/"+keys[i]];
const col=(i,name,mult=1)=>reps.map(r=>unit(r,i)[name]*mult);
const repName=()=>reps.length===3?"三次均值":"rep"+reps[0]+" · seed "+(42+reps[0]);
const timeName=()=>phase==="post"?"Post":"Pre";
const icon=i=>'<svg width="21" height="10" aria-hidden="true"><path d="M1 5H20" stroke="'+color[i]+'" stroke-width="2.6" stroke-dasharray="'+(dash[i]||'none')+'"/></svg>';
const method=i=>'<th scope="row">'+icon(i)+' '+names[i]+'</th>';
function reading(values,precision=2,sign=false){
 const a=avg(values),n=precision;
 const v=fmt(a,n,sign);
 return '<strong class="'+(sign?signClass(a):'')+'">'+v+'</strong>'+
 (values.length===1?'':' ± '+fmt(sd(values),n)+'<small>'+fmt(Math.min(...values),n,sign)+' 至 '+fmt(Math.max(...values),n,sign)+'</small>');
}
function table(id,head,lines){
 $(id).innerHTML='<table><thead><tr>'+head.map(x=>'<th scope="col">'+x+'</th>').join('')+
 '</tr></thead><tbody>'+lines.map(x=>'<tr>'+x+'</tr>').join('')+'</tbody></table>';
}
function line(i,cells){return method(i)+cells.map(v=>'<td>'+v+'</td>').join('')}
function showTables(){
 $("accTitle").textContent=repName()+" · "+timeName()+" · %";
 table("scores",["方法",...labels],keys.map((_,i)=>line(i,endpoints.map(p=>reading(col(i,phase+"_"+p,100))))));
 table("gains",["R21–40 · Post − Pre","全体 (pp)","漂移组 (pp)","对照组 (pp)"],
  keys.map((_,i)=>line(i,["all","shift","control"].map(p=>reading(col(i,"gain_"+p+"_pp"),2,true)))));
 $("costTitle").textContent=repName()+" · 窄端 ρ = 0.75 · 7 人 · Post";
 table("costs",["方法","窄端 R40<br>%","窄端 R22–40<br>%","相邻波动<br>pp","EMD<br>次","平均<br>秒/轮","R21–25<br>p95 秒","R21–25<br>峰值秒"],
  keys.map((_,i)=>line(i,[reading(col(i,"narrow_r40",100)),reading(col(i,"narrow_r22_40",100)),
   reading(col(i,"narrow_mad_pp")),reading(col(i,"emd"),reps.length===1?0:1),
   ...["server_s","p95_s","peak_s"].map(p=>reading(col(i,p),3))])));
 const runs=reps.flatMap(r=>[0,1,2].map(i=>[r,i,unit(r,i)]));
 $("eventTitle").textContent="逐次列出 · "+(reps.length===3?"每次 9 人":"rep"+reps[0]+" · 9 人");
 function eventLines(fields){
  return runs.map(([r,i,u])=>'<th scope="row">rep'+r+' · '+short[i]+'</th>'+
   fields.map(x=>'<td>'+x.split('/').map(p=>u[p]).join(' / ')+'</td>').join(''));
 }
 table("alarms",["重复 · 方法","R1–20 全体<br>报警 / 机会","R21–40 对照<br>报警 / 机会","全局重聚类<br>次","个人改簇<br>人次","R21 漂移组<br>检出人数"],
  eventLines(["before_alarms/before_eligible","control_alarms/control_eligible","reclusters","moves","hits_r21"]));
 table("destinations",["R21 去向 · 人","已在目标","正确到达","实际迁错","报警留错","未报未动","其中误移出","目标有歧义"],
  eventLines(["already_r21","correct_r21","moved_wrong_r21","stayed_wrong_r21","missed_r21","departed_r21","ambiguous_r21"]));
}
function showPairs(){
 const metric=$("change").value;
 const p=phase+"_"+metric;
 const paired=pairs.map(([l,r])=>allReps.map(k=>100*(unit(k,l)[p]-unit(k,r)[p])));
 const leftRight=i=>short[pairs[i][0]]+' − '+short[pairs[i][1]];
 const sets=paired.map(row=>reps.map(r=>row[r]));
 const bound=Math.max(1,Math.ceil(Math.max(...paired.flat().map(Math.abs))));
 const pos=x=>(50*x/bound+50)+'%';
 $("pairCaption").textContent=repName()+" · "+timeName()+" · "+labels[endpoints.indexOf(metric)]+
  (reps.length===3?"。条形为三次差值的均值，圆点为各次差值。":"。条形为当前重复内的差值。");
 $("pairRows").innerHTML=sets.map((v,i)=>{
  const m=avg(v);
  const dots=v.length===1?"":v.map((x,r)=>'<i class="repDot" style="left:'+pos(x)+'" title="rep'+r+'　'+fmt(x,2,true)+' pp"></i>').join("");
  return '<div class="pair"><b>'+leftRight(i)+'</b><div class="rail" aria-hidden="true"><div class="bar '+
    (m>=0?'pos':'neg')+'" style="left:'+pos(Math.min(0,m))+';width:'+Math.abs(m)*50/bound+'%"></div>'+dots+
    '</div><span class="reading">'+reading(v,2,true)+'</span></div>';
 }).join("")+'<div class="pair"><div></div><div class="axis"><span>−'+bound+' pp</span><span>0</span><span>+'+bound+' pp</span></div></div>';
 table("paired",["配对差值 (pp)",...reps.map(r=>"rep"+r)],
  sets.map((v,i)=>'<th scope="row">'+leftRight(i)+'</th>'+v.map(x=>'<td class="'+signClass(x)+'">'+fmt(x,2,true)+'</td>').join('')));
}
let curves=[],axes=null;
function markRound(t){
 cursor=Math.max(1,Math.min(40,t));
 $("round").value=cursor;
 $("focusRound").textContent='R'+cursor;
 $("focusStage").textContent=cursor<21?"切换前":cursor===21?"切换首轮":"切换后第 "+(cursor-20)+" 轮";
 const {x,y,h}=axes,xx=x(cursor);
 let parts='<path d="M'+xx+' 26V'+(h-35)+'" stroke="#546873" stroke-width="1.2" stroke-dasharray="3 3"/>';
 curves.forEach((v,i)=>{
  if(selected.has(keys[i])){
    parts+='<circle cx="'+xx+'" cy="'+y(v[cursor-1])+'" r="3.8" fill="'+color[i]+'" stroke="white" stroke-width="1.35"/>';
  }
  $("read"+i).textContent=fmt(v[cursor-1])+"%";
 });
 $("cross").innerHTML=parts;
}
function draw(){
 const field=phase+"_"+$("cohort").value;
 curves=keys.map((_,i)=>Array.from({length:40},(_,t)=>avg(reps.map(r=>unit(r,i).series[t][field]))*100));
 const root=$("plot"), w=Math.max(260,Math.floor(root.getBoundingClientRect().width)), h=w<540?242:318;
 const inset=37, length=w-inset-14, ceil=Math.max(20,Math.ceil(Math.max(...curves.flat())/10)*10);
 const x=t=>inset+(t-1)*length/39, y=a=>h-35-(h-62)*a/ceil;
 axes={x,y,w,h};
 root.setAttribute("viewBox","0 0 "+w+" "+h);
 const boundary=x(20.5);
 let html='<rect x="'+boundary+'" width="'+(w-14-boundary)+'" y="27" height="'+(h-62)+'" fill="#f0f8f7"/>';
 for(let a=0;a<=ceil;a+=10){
  html+='<path d="M'+inset+' '+y(a)+'H'+x(40)+'" stroke="#dae4e8"/><text text-anchor="end" x="'+(inset-6)+'" y="'+(y(a)+4)+'">'+a+'%</text>';
 }
 for(const t of w<510?[1,10,20,30,40]:[1,5,10,15,20,25,30,35,40]){
  html+='<text text-anchor="middle" y="'+(h-11)+'" x="'+x(t)+'">R'+t+'</text>';
 }
 html+='<path d="M'+boundary+' 20V'+(h-35)+'" stroke="#4c958f" stroke-width="1.1" stroke-dasharray="5 3"/><text class="tick" y="14" x="'+(boundary+4)+'">R21 域切换</text>';
 for(let i=keys.length-1;i>=0;i--){
  if(!selected.has(keys[i]))continue;
  const coords=curves[i].map((a,j)=>x(j+1)+','+y(a)).join(' ');
  html+='<polyline fill="none" stroke="'+color[i]+'" stroke-width="'+(i<2?2.6:1.85)+'" stroke-dasharray="'+(dash[i]||'none')+'" points="'+coords+'" stroke-linejoin="round"><title>'+names[i]+'</title></polyline>';
 }
 root.innerHTML=html+'<g id="cross"></g>';
 const group={all:"全体 30 人",shift:"按漂移名单追踪 9 人，含切换前的观测",control:"未漂移的 21 人"}[$("cohort").value];
 $("scope").textContent=repName()+" · "+timeName()+" · "+group;
 markRound(cursor);
}
function refresh(){
 const r=document.querySelector('input[name=rep]:checked').value;
 reps=r==="mean"?allReps:[Number(r)];
 phase=document.querySelector('input[name=phase]:checked').value;
 draw();showPairs();showTables();
}
$("legend").innerHTML=keys.map((k,i)=>'<button type="button" aria-pressed="true" class="series" id="show'+i+'">'+icon(i)+names[i]+'<b id="read'+i+'"></b></button>').join('');
keys.forEach((k,i)=>$("show"+i).addEventListener("click",()=>{
 if(selected.has(k)){
  if(selected.size===1)selected=new Set(keys);else selected.delete(k);
 }else selected.add(k);
 keys.forEach((q,j)=>$("show"+j).setAttribute("aria-pressed",String(selected.has(q))));
 draw();
}));
document.querySelectorAll("input[type=radio]").forEach(el=>el.addEventListener("change",refresh));
$("cohort").addEventListener("change",draw);
$("change").addEventListener("change",showPairs);
$("round").addEventListener("input",ev=>markRound(+ev.target.value));
const pick=ev=>{
 const rect=$("plot").getBoundingClientRect();
 const px=(ev.clientX-rect.left)*axes.w/rect.width;
 markRound(Math.round(1+39*(px-axes.x(1))/(axes.x(40)-axes.x(1))));
};
$("plot").addEventListener("pointermove",pick);
$("plot").addEventListener("pointerdown",pick);
window.addEventListener("resize",draw);
refresh();
</script></body></html>'''


def build(directory):
    encoded = json.dumps(records(directory), separators=(",", ":"), allow_nan=False, sort_keys=True)
    (directory / "explore.html").write_text(HTML.replace("__PAYLOAD__", encoded), encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT, help="Folder containing units.csv and rounds.csv")
    folder = parser.parse_args().out
    build(folder)
    print("Wrote", folder / "explore.html")
