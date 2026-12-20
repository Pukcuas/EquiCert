"""Regenerate printable tables and the offline comparison browser from the saved data."""
from pathlib import Path
from collections import defaultdict
import csv,math,json,hashlib,statistics,zipfile
R=Path(__file__).resolve().parent
O=R/'results'
E=R.parent
Q=E/'revision-evidence-20261205'
B=E/'foldbench-20261206-budget'
F=E/'foldbench-20261206-frontier'
D=E/'foldbench-20261208-comparison'
def read(s):
    f=s if isinstance(s,Path) else O/(s+'.csv')
    with f.open() as fp:return list(csv.DictReader(fp))
def num(x,d=2):
    if x in (None,''):return '—'
    return ('%.*f'%(d,float(x))).rstrip('0').rstrip('.') if d else str(int(x))
def add(t):doc.extend([t,""])
def tab(header,body):
    def line(l):return '| '+' | '.join(map(str,l))+' |'
    doc.append(line(header))
    doc.append(line(['---']+['---:']*(len(header)-1)))
    for l in body:
        assert len(l)==len(header),l
        doc.append(line(l))
    doc.append("")
doc=[]
groups={'mmlu':'MMLU','platinum':'Platinum','chaos':'ChaosNLI','challenge23':'LLMJudge',
        'trec19-mean':'DL19','trec20-loosen':'DL20','trec22-loosen':'DL22','trec23-loosen':'DL23',
        'summeval-s46-s5':'摘要 4.6→5','summeval-s5-s55':'摘要 5→5.5','wmt23-ende':'英→德','wmt23-zhen':'中→英'}
methods={'uniform':'随机','old_bits':'旧正误分歧','answers':'答案分歧','avg':'TACL · 均分','var':'TACL · 方差',
    'rho':'TACL · Spearman','tau_c':'TACL · τ-c','lcmd':'JMLR · LCMD','maxdist':'MaxDist','tiny':'ICML · Tiny',
    'apw':'EACL · APW 硬标签','lure':'NeurIPS 25 · 熵抽样','fisher':'ACL · Fisher',
    'bestsample':'EMNLP · BestSample','anneal':'EMNLP · 退火','mrmr_mid':'NeurIPS 26 · MID','mrmr_miq':'NeurIPS 26 · MIQ',
    'active_width':'未决宽度','candidate':'内部候选','no_direction':'无方向','focus_forecast':'历史预测',
    'pack':'预测增量规划','pack_width':'半宽度规划（冻结）'}
main='pack_width'
summary=read('summary')
agg={(r['source'],r['method'],int(r['budget'])):r for r in summary}
def get(g,m=main,b=50):return agg[g,m,b]
def total(r,k):return sum(float(x[k]) for x in r)
oracles=defaultdict(list)
for r in read('oracle'):oracles[r['source'],int(r['budget'])].append(r)
for g,b in oracles:
    assert all(r['solved']=='1' for r in oracles[g,b])
    assert int(get(g,b=b)['boards'])==len(oracles[g,b])
    for m in methods:
        if (g,m,b) in agg:
            assert float(get(g,m,b)['yes'])<=total(oracles[g,b],'upper')+1e-6
add("# 同一份复评预算下的选题比较")
add("[研究问题和结论](研究记录.md)　[可筛选的离线表](对比表.html)　[公式](理论推导.md)　[来源和复现](复现与出处.md)")
add("四个预算档分别向上取整，主预算 50%。三次运行先在同一任务内平均，再在来源内累计。不同来源不求总分。确认指最坏补全依然反超，已决还包括能排除反超的配对。空白用 — 标记。下表各方法均按本项目的规则回放。")
add("## 表 1　固定题单成本与真实可达范围")
t=[]
for g,label in groups.items():
    r=get(g)
    o=oracles[g,50]
    t.append([label,r['boards'],r['paid']+'/'+r['n'],r['eligible'],r['flips'],num(r['yes']),num(r['decided']),int(total(o,'individual')),int(total(o,'upper'))])
tab(['来源','子任务','付费/总行','候选','真反超','冻结确认↑','已决↑','逐对上限','共享最优'],t)
add("逐对上限允许各对选不同题。共享最优用全量新结果事后求解，仅用于诊断。不同来源每行涉及的系统数量不同。一行在同一任务内计一次，不在来源间换算实际人时。")
add('## 表 2　主结果与跨评审迁移')
for title,srcs in [('A　问答、推理和检索',list(groups)[:6]),('B　阈值放宽、换评审和翻译',list(groups)[6:])]:
    add("### "+title)
    best={g:max(float(r['yes']) for r in summary if r['source']==g and r['budget']=='50') for g in srcs}
    data=[]
    for m,label in methods.items():
        row=[label]
        for g in srcs:
            r=agg.get((g,m,50))
            if not r:row.append('—');continue
            y=float(r['yes'])
            row.append('**'+num(y)+'**' if y==best[g] and y>0 else num(y))
        data.append(row)
    tab(['方法 · 确认对数↑']+[groups[g] for g in srcs],data)
add("加粗为本表同列非零最高均值，含并列。APW 限 600 行以内。作者程序、公式重现和输入改动见复现说明。方法行不等于独立论文数。多数文献方法的目标是选代表题或估分，主表只比较把这些题单交给共同验证器后的结果。")
add("## 表 3　预算曲线与随机抽样校准")
t=[]
for g,label in groups.items():
    cells=[]
    for b in (20,50,75,90):
        r=get(g,b=b)
        o=oracles.get((g,b))
        cells.append(num(r['yes'])+' / '+(str(int(total(o,'upper'))) if o else '—'))
    e=oracles[g,50][0]['uniform_exact']
    t.append([label]+cells+[(format(float(e),'.6g') if e else '—')])
tab(['冻结 / 共享最优','20%','50%','75%','90%','50% 随机精确期望'],t)
add('未求解的上限保留横线。随机精确期望只针对无撤题的九组改版，保留了三种子均值之外的信息。')
add("## 表 4　全榜估分与确认数")
t=[]
for m,label in methods.items():
    v=[label]
    for g in ('mmlu','platinum','trec20-loosen'):
        r=get(g,m)
        v+=[num(r['avg_tau'],3),num(r['avg_mae'],4),num(r['yes'])]
    t.append(v)
tab(['三列一组','M τ↑','MAE↓','确认↑','P τ↑','MAE↓','确认↑','DL20 τ↑','MAE↓','确认↑'],t)
add("M 和 P 分别是 MMLU 与 Platinum。共同估分器用旧均分加已购行新旧分差的均值。τ-b 与每个模型的平均绝对误差按子任务和种子等权。带权或回归估计器另见 summary.csv 中 native 列。")
add("## 表 5　同一验证器下，选题机制值多少")
controls=read("controls")
t=[]
for m,label in [('sieve_uniform','可行筛查 + 随机'),('sieve_answers','可行筛查 + 答案分歧'),('sieve_avg','可行筛查 + 均分'),('sieve_var','可行筛查 + 方差'),('horizon_screen','可行筛查 + 旧预测权重'),('score_only','去掉整份规划'),('original','完整冻结策略')]:
    t.append([label]+[num(total([x for x in controls if x['method']==m and x['source']==g],'yes')/3) for g in list(groups)[:8]])
tab(['方法']+list(groups.values())[:8],t)
add("探索性实验。每批根据尚可购买的行和剩余宽度排除在当前预算已不可能确认的配对，优先选择能影响剩余配对的题。若无可用题，仍按原顺序补足。horizon_screen 使用旧项目的加权规则。交叉判定实验另见研究记录。")
add("## 表 6　不确定性与阈值")
t=[]
for x in read('bootstrap'):
    if x['budget']!='50' or x['opponent'] not in ('answers','active_width','avg','focus_forecast','pack','tiny'):continue
    t.append([groups[x['source']]+' 对 '+methods[x['opponent']],num(x['delta_pp']),'['+num(x['lo'])+', '+num(x['hi'])+']',x['wins']+'/'+x['ties']+'/'+x['losses'],num(x['macro_delta_pp']),x['defined']])
tab(['冻结减对照','百分点','95% 配对区间','胜/平/负','正例任务等权差','有效重采样'],t)
add("先平均种子，以完整子任务为单位成对有放回重采样 5,000 次。每次用总确认差除以总真反超数。Platinum 有 2 次分母为零，仅该比率记缺失。区间未做多重比较校正。每个种子和同榜模型对都不当作独立研究样本。")
s=read("sensitivity")
t=[]
for g,label in groups.items():
    v=[label]
    for u in ('5','10','20'):
        z=[r for r in s if r['source']==g and r['margin']==u and r['method']==main]
        v+=[num(total(z,'yes')/3)+' / '+num(total(z,'flips')/3)]
    t.append(v)
tab(['冻结确认 / 真反超','0.5 个百分点','1 个百分点','2 个百分点'],t)
add("两端同时改变门槛，重新生成合格配对，并对依赖门槛的选题器重新选题。这些列的分母会变，无法解读为同一批正例上的效果。")
add("## 表 7　有限标签，判完全部配对所需行数↓")
tasks={'dl20':'DL20','dl21':'DL21','judgebench23':'LLMJudge 等级','sem16-en':'16 英','sem17-en':'17 英','sem17-en-aligned':'17 英重对齐','sem17-ar':'17 阿'}
stops=read('stops')
t=[]
for m in dict.fromkeys(r['method'] for r in stops):
    t.append([m]+[num(statistics.mean(int(x['paid']) for x in stops if x['board']==g and x['method']==m)) for g in tasks])
prior=read(F/'finite-grade/results/跨任务比较.csv')
t.append(['事后最小']+[next(x['all_pairs_minimum_feasible'] for x in prior if x['board']==g and x['direction']=='fine-coarse') for g in tasks])
tab(['方法']+list(tasks.values()),t)
add("id_static 是旧队列。其余行共用动态过滤，先跳过对任何未决配对都无影响的行。固定 ID、总宽度和乘积期望用固定行号打破并列，各跑一次。其余按三种子平均。重对齐和原始 2017 英语存在重叠。事后最小引自旧归档的全体正反结论求解。")
t=[]
for g,label in tasks.items():
    p,q=[x for x in read('relevance') if x['board']==g]
    t.append([label,p['n'],p['at_zero']+'/'+p['flips'],p['variable'],p['hardest'],p['universal'],q['hardest'],q['universal']])
tab(['来源','行数','正向零费/真实','原始可变','正向最难单对','正向静态最少','反向最难单对','反向静态最少'],t)
add("正向把细等级合并，反向要求细分。最难单对是自适应最坏成本的下界。静态最少要求事先选定后对所有相容结果正确。实际回放允许提前停。")
add("## 表 8　失败、并列与遗漏风险")
add("WMT23 双向半预算与摘要两次半预算都无解。TACL 平均分在 DL20 同分，旧的无方向方法更高。SemEval 2016 英文最少的是 TACL 一致性代码版。有限等级 DL20 和 DL21 只有一条待查，选择器没有区分度。个别子任务没有合格配对，仍计入成本。")
add("[逐种子结果](results/seeds.csv)　[汇总](results/summary.csv)　[阈值](results/sensitivity.csv)　[机制](results/controls.csv)　[停止题单](results/stops.csv)　[校验记录](results/rechecked.csv)")
(R/'对比表.md').write_text('\n'.join(doc))

page="""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>评分改版后的复评证据</title>
<style>
*{box-sizing:border-box}body{font:15px/1.56 system-ui,'PingFang SC',sans-serif;color:#192e42;background:#f7f7f3;margin:0}
main{max-width:1190px;margin:auto;padding:35px 4%}h1{font-size:clamp(25px,3vw,38px);letter-spacing:-.03em;margin:5px 0}
header{border-top:4px solid #15334a;padding-top:16px}small,label,footer,p{color:#53687a}small{letter-spacing:.1em}
section{display:flex;flex-wrap:wrap;gap:18px;margin:20px 0}select{font:inherit;color:#192e42;padding:7px 15px;background:white;border:1px solid #bbc6cd;border-radius:5px}
label{display:grid;gap:4px;font-size:14px}#stats{background:#102f48;color:#fff;display:grid;grid-template-columns:repeat(auto-fit,minmax(125px,1fr));gap:10px;padding:16px 20px}
b{font-size:24px;display:block}em{font-style:normal;color:#98d9c4}
.wrap{overflow:auto;border:1px solid #d2dbe0;max-height:65vh}table{width:100%;border-collapse:separate;border-spacing:0;font:14px/1.35 system-ui;font-variant-numeric:tabular-nums;background:white}
th,td{padding:10px 12px;border-bottom:1px solid #e1e7ea;white-space:nowrap;text-align:right}th{position:sticky;top:0;background:#e9eef1;z-index:1}td:first-child,th:first-child{text-align:left}
tr.focus td{background:#d8f1e9;color:#145241;font-weight:650}tr:hover td{background:#f7efd6}.bar{display:inline-block;vertical-align:middle;width:68px;background:#e8efef;margin-right:12px;text-align:left}.fill{display:block;height:6px;background:#308e80}
footer{font-size:13px;margin-top:14px}a{color:#136558}@media print{.wrap{overflow:visible;max-height:none}main{padding:0}td,th{font-size:11px;padding:5px}}
</style><main><header><small>ACL2027　 /　 实验档案　 /　 2026.12</small><h1>评分改版后，有限复评能确认多少反超？</h1>
<p>选择任务和预算，比较同一验证器下的实际题单。绿色行始终为事先冻结的方法。</p></header>
<section><label>任务来源<select id="src"></select></label><label>复评预算<select id="budget"><option>20%</option><option selected>50%</option><option>75%</option><option>90%</option></select></label>
<label>排序依据<select id="sort"><option value="yes">确认反超数 ↓</option><option value="decided">已决数 ↓</option><option value="avg_tau">排名相关 ↓</option><option value="avg_mae">估分误差 ↑</option></select></label></section>
<div id="stats" aria-live="polite"></div><p id="notice"></p>
<div class="wrap"><table><thead><tr><th>方法</th><th>确认数</th><th>确认率</th><th>三次标准差</th><th>已决数</th><th>τ-b</th><th>MAE</th><th>正例任务等权 %</th></tr></thead><tbody id="tb"></tbody></table></div>
<footer>同口径迁移，保留未决和零反超任务。逐任务向上取整，先平均三个种子再汇总。上限仅用于事后核验。τ-b 与 MAE 来自共同估分器。APW 仅在不超过 600 行的任务运行。<br>
<a href="对比表.md">分组表格</a>　<a href="研究记录.md">研究记录</a>　<a href="results/summary.csv">全部数据</a>　<a href="理论推导.md">证书推导</a></footer></main>
<script>
const [groups,names,data,limits]=DATA_HERE;
const el=id=>document.getElementById(id), fmt=(x,d=2)=>x===''||x==null?'—':String(+Number(x).toFixed(d));
for(let [id,name] of Object.entries(groups))el('src').add(new Option(name,id));
function update(){
 const g=el('src').value,b=parseInt(el('budget').value),key=el('sort').value;
 const rows=data.filter(r=>r.source===g&&+r.budget===b);
 rows.sort((x,y)=>x[key]===''?1:y[key]===''?-1:(+x[key]-y[key])*(key==='avg_mae'?1:-1));
 const p=rows.find(r=>r.method==='pack_width'),u=limits[g+'_'+b];
 el('stats').innerHTML=[['复评行数',p.paid+' / '+p.n],['真实反超',p.flips],['冻结确认',fmt(p.yes)],['逐对可达',fmt(u?.[0])],['共享最优',fmt(u?.[1])]].map(([l,v])=>'<div><em>'+l+'</em><b>'+v+'</b></div>').join('');
 el('notice').textContent=u&&u[1]===0?'即使提前看到全部新评分，此预算下也无法确认任何反超。':p.boards+' 个任务中有 '+p.positive_boards+' 个出现真实反超。旧榜合格配对共 '+p.eligible+' 对。'+(!u?'此预算尚未求解共享上限。':'');
 el('tb').innerHTML=rows.map(r=>'<tr class="'+(r===p?'focus':'')+'"><td>'+names[r.method]+'</td><td>'+fmt(r.yes)+'</td><td><span class="bar"><i class="fill" style="width:'+r.micro_pct+'%"></i></span>'+fmt(r.micro_pct)+'%</td><td>'+fmt(r.sd)+'</td><td>'+fmt(r.decided)+'</td><td>'+fmt(r.avg_tau,3)+'</td><td>'+fmt(r.avg_mae,4)+'</td><td>'+fmt(r.macro_pct)+'</td></tr>').join('');
}
for(let x of document.querySelectorAll('select'))x.addEventListener('change',update);update()
</script></html>"""
limits={g+'_'+str(b):[int(total(v,'individual')),int(total(v,'upper'))] for (g,b),v in oracles.items()}
(R/'对比表.html').write_text(page.replace('DATA_HERE',json.dumps([groups,methods,summary,limits],ensure_ascii=False)))
# Compact, private, local replay bundle, preserving all original sibling import paths.
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
inputs=set()
for folder,patterns in [
  (Q,['audit_new.py','prepared/*.npz']),
  (B,['experiment.py','selection.py','gain.py','results/shared-oracle-final.csv']),
  (E/'foldbench-20261206-baselines',['policies.py','fisher.py','run.py']),
  (F,['common.py','frontier.py','run_frontier.py','external_eval.py','data/trec19.npz','data/trec20.npz',
      'syn-regrade/data/*.npz','syn-regrade/sources/*-used.jsonl.gz','syn-regrade/sources/*-receipt.json','syn-regrade/复现.md',
      'finite-grade/verify.py','finite-grade/data/*.npz','finite-grade/results/跨任务比较.csv','results/oracle-trec19-mean.csv','results/oracle-trec20-loosen.csv']),
  (D,['近年顶会论文与引用.md','protocol.json','run_emnlp.py','run_published.py','run_summ_eval.py','sources/li_xiong/*','sources/mrmr_eval/*',
       'results/*queries.csv','results/factorial-stop.csv','holdout-data/draws.jsonl.gz','holdout-data/source.json'])]:
    for pattern in patterns:
        matches=[p for p in folder.glob(pattern) if p.is_file() and not p.name.startswith('.')]
        assert matches,(folder,pattern)
        inputs.update(matches)
(R/'input-sha256.json').write_text(json.dumps({str(p.relative_to(E)):sha(p) for p in sorted(inputs)},indent=2,ensure_ascii=False))
files=sorted(p for p in R.rglob('*') if p.is_file() and not p.name.startswith('.') and '__pycache__' not in p.parts
             and p.suffix not in ('.zip','.sha256','.partial') and p.name!='manifest.sha256')
(R/'manifest.sha256').write_text(''.join(sha(p)+'  '+str(p.relative_to(R))+'\n' for p in files))
with zipfile.ZipFile(R/'重放包.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
    for path in sorted([*inputs,*files,R/'manifest.sha256']):
        z.write(path,path.relative_to(E.parent))
with zipfile.ZipFile(R/'重放包.zip') as z:
    assert z.testzip() is None
    print(len(files),'output files',len(inputs),'inputs',len(z.namelist()),'zip entries')
