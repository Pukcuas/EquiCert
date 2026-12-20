"""Build a filterable workbook with numeric cells and a locally replayable data package."""
import csv, statistics as st, json, re, zipfile, hashlib, shutil
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape
R=Path(__file__).resolve().parent
B=R.parent/'foldbench-20261212-comparison'
D=B/'results'
def read(n,d=D):
    with (d/(n+'.csv')).open() as f:return list(csv.DictReader(f))
def totals(rows,k,levels=3,average=False):
    ret=[]
    for i in range(levels):
        x=[float(r[k]) for r in rows if int(r['seed'])==i and r[k]!='']
        if x:ret.append(st.mean(x) if average else sum(x))
    return ret
def four(x):
    return [] if not x else [st.mean(x),st.stdev(x) if len(x)>1 else None,min(x),max(x)]
def asnum(s):
    if s=='':return None
    try:return int(s)
    except ValueError:
        try:return float(s)
        except ValueError:return s
def sheet(header,records,tag=None):
    return [header]+[[asnum(row[x]) for x in header] for row in records]
def flat(n,d=D):
    r=read(n,d);return sheet([x for x in r[0] if x not in ('ids','perm','live_sha256')],r)
seeds=read('seeds')
bucket=defaultdict(list)
for x in seeds:bucket[x['source'],x['method'],int(x['budget'])].append(x)
metrics={'yes':'确认数','recall':'确认率 %','decided':'已决数','resolved':'已决率 %','tau':'共同 τ-b','mae':'共同 MAE','native_tau':'适配 τ-b','native_mae':'适配 MAE'}
intervals=[];master=[]
for r in read('summary'):
    g,m,b=r['source'],r['method'],int(r['budget'])
    subset=bucket[g,m,b]
    assert len(subset)==3*int(r['boards'])
    for k,label in metrics.items():
        if k in ('recall','resolved'):
            den='flips' if k=='recall' else 'eligible'
            vals=[v*100/int(r[den]) for v in totals(subset,'yes' if k=='recall' else 'decided')]
        else:vals=totals(subset,k,average=k not in ('yes','decided'))
        if not vals:continue
        a=four(vals)
        field={'recall':'micro_pct','tau':'avg_tau','mae':'avg_mae'}.get(k,k)
        if field in r and r[field] and k in ('yes','tau','mae','decided','recall'):
            assert abs(a[0]-float(r[field]))<1e-6
        intervals.append([g,m,b,label,*a,*vals,int(r['boards']),int(r['flips']),int(r['paid'])])
        if b==50 and k=='yes':
            master.append([g,m,int(r['boards']),int(r['paid']),int(r['flips']),*a,float(r['micro_pct']),
                 float(r['decided']),float(r['avg_tau']),float(r['avg_mae'])])
assert len(master)==274
intro=[['使用说明','范围及口径'],['研究对象','固定回答改版后的实际反超。旧、新两端须严格超过 1 个百分点。'],
['主面板','在同一任务内共用题单。50% 预算按任务向上取整。按来源汇总，不合成跨来源总排名。'],
['蓝底行','原冻结策略 pack_width。该颜色与是否第一无关。'],
['波动范围','每个来源、选择器和预算分别计算 3 种子结果均值、样本标准差、最小值与最大值。'],
['不同分母','确认率以真实反超为分母。已决率以合格配对为分母。所有百分比按 0 到 100 记数。'],
['评分','τ-b 与 MAE 先在同一种子下对任务等权平均。适配指选择器自带或迁移估计器。'],
['区间','95% CI 为按完整任务配对重采样的百分位区间。单个来源只有一个任务时不推断跨任务区间。'],
['证据','bits 给出旧正误及逻辑推论，full 还给相同回答的匿名分组。bitcap 和 fullcap 是事后上限。'],
['存储实验','Side bits 不含已有正误和公共元数据。first、largest 为掩码大小与完整编码二者取小。'],
['位置','PDF 第 1 页是主对比，第 3 页是成对区间，第 4 页列出涨跌的来源，第 7 页比较压缩方法。']]
tabs={'说明':intro,
'半预算主表':[['来源','方法','任务数','实付行','真实反超','确认均值','标准差','最小值','最大值','确认率 %','已决均值','τ-b','MAE']]+master,
'各指标波动':[['来源','方法','预算 %','指标','均值','标准差','最小值','最大值','种子 0','种子 1','种子 2','任务数','真实反超','付费行']]+intervals,
'配对区间':flat('bootstrap'),'档案差异区间':flat('paired',R),'正误上限':flat('integer_proof'),'完整上限':flat('full_proof',R),
'存储量与确认数':flat('archive_size',R),'顺序复测':flat('mask_orders',R),'预测消融':flat('one_sided',R),'敏感性':flat('sensitivity'),'早停成本':flat('stops'),'逐种子结果':flat('seeds')}
with (R/'all_intervals.csv').open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(tabs['各指标波动'])
def col(n):
    s=''
    while n:n,r=divmod(n-1,26);s=chr(65+r)+s
    return s
ns='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
rels='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
pkg='http://schemas.openxmlformats.org/package/2006/relationships'
types='application/vnd.openxmlformats-officedocument.spreadsheetml.'
xlsx=R/'ACL2027_metrics.xlsx'
with zipfile.ZipFile(xlsx,'w',zipfile.ZIP_DEFLATED) as z:
    z.writestr('_rels/.rels',f'<Relationships xmlns="{pkg}"><Relationship Id="rId1" Type="{rels}/officeDocument" Target="xl/workbook.xml"/></Relationships>')
    overrides={'workbook':'sheet','styles':'styles'}
    wb='';rb=''
    for i,(name,table) in enumerate(tabs.items(),1):
        c=len(table[0]);nr=len(table);region=f'A1:{col(c)}{nr}'
        path=f'worksheets/sheet{i}'
        overrides[path]='worksheet'
        wb+=f'<sheet name="{name}" sheetId="{i}" r:id="rId{i}"/>'
        rb+=f'<Relationship Id="rId{i}" Type="{rels}/worksheet" Target="{path}.xml"/>'
        cols=[]
        for j,l in enumerate(table[0],1):
            w=104 if name=='说明' and j==2 else 22 if name=='说明' else max(13,min(53,max(len(str(r[j-1])) if isinstance(r[j-1],str) else 10 for r in table)+3),len(l)*1.85+2)
            cols.append(f'<col min="{j}" max="{j}" width="{w}" customWidth="1"/>')
        rows=[]
        for idx,row in enumerate(table,1):
            assert len(row)==c
            highlight='pack_width' in row or (name=='存储量与确认数' and 'full' in row)
            cells=[]
            for j,v in enumerate(row,1):
                if v is None:continue
                loc=col(j)+str(idx)
                fmt=(1 if idx==1 else (4 if highlight else 2) if isinstance(v,float) else (3 if highlight else 0))
                if isinstance(v,str):cells.append(f'<c r="{loc}" t="inlineStr" s="{fmt}"><is><t>{escape(v)}</t></is></c>')
                else:cells.append(f'<c r="{loc}" s="{fmt}"><v>{v}</v></c>')
            rows.append(f'<row r="{idx}" ht="{25 if idx==1 else 18}" customHeight="1">'+''.join(cells)+'</row>')
        auto='' if name=='说明' else f'<autoFilter ref="{region}"/>'
        z.writestr(f'xl/{path}.xml',f'<worksheet xmlns="{ns}"><dimension ref="{region}"/><sheetViews><sheetView workbookViewId="0"><pane xSplit="1" ySplit="1" topLeftCell="B2" activePane="bottomRight" state="frozen"/></sheetView></sheetViews><cols>'+''.join(cols)+'</cols><sheetData>'+''.join(rows)+'</sheetData>'+auto+'</worksheet>')
    z.writestr('xl/workbook.xml',f'<workbook xmlns="{ns}" xmlns:r="{rels}"><bookViews><workbookView/></bookViews><sheets>{wb}</sheets></workbook>')
    z.writestr('xl/_rels/workbook.xml.rels',f'<Relationships xmlns="{pkg}">'+rb+f'<Relationship Id="rId{len(tabs)+1}" Type="{rels}/styles" Target="styles.xml"/></Relationships>')
    z.writestr('[Content_Types].xml','<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>'+''.join(f'<Override PartName="/xl/{k}.xml" ContentType="{types}{v}+xml"/>' for k,v in overrides.items())+'</Types>')
    formats=''.join(f'<xf xfId="0" numFmtId="{num}" fontId="{font}" fillId="{fill}" borderId="0" applyFill="1" applyFont="1" applyNumberFormat="1"/>' for num,font,fill in [(0,0,0),(0,1,2),(164,0,0),(0,0,3),(164,0,3)])
    z.writestr('xl/styles.xml',f'<styleSheet xmlns="{ns}"><numFmts count="1"><numFmt numFmtId="164" formatCode="0.0000"/></numFmts><fonts count="2"><font><sz val="11"/><name val="Calibri"/></font><font><b/><sz val="11"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font></fonts><fills count="4"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill><fill><patternFill patternType="solid"><fgColor rgb="FF1E527B"/></patternFill></fill><fill><patternFill patternType="solid"><fgColor rgb="FFE7F1FB"/></patternFill></fill></fills><borders count="1"><border/></borders><cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs><cellXfs count="5">{formats}</cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>')
with zipfile.ZipFile(xlsx) as z:
    assert z.testzip() is None
    for n in z.namelist():
        root=ET.fromstring(z.read(n))
        if n.startswith('xl/worksheets/'):
            index=int(re.search(r'sheet(\d+)\.xml',n).group(1))-1
            table=list(tabs.values())[index]
            assert len(root.find('{'+ns+'}sheetData'))==len(table)
print('XLSX',len(tabs),'sheets',len(intervals),'intervals')
for x in ['ACL2027_tables.pdf','ACL2027_tables.tex','ACL2027_metrics.xlsx']:
    new=R.parents[1]/x
    if not new.exists() or new.read_bytes()==(R/x).read_bytes():shutil.copyfile(R/x,new)
files=sorted(p for p in R.iterdir() if p.is_file() and p.suffix in ('.py','.pdf','.tex','.csv','.md','.xlsx','.npz'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
(R/'manifest.sha256').write_text(''.join(digest(p)+'  '+p.name+'\n' for p in files))
with zipfile.ZipFile(R/'ACL2027_tables_replay.zip','w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
    if (B/'重放包.zip').exists():
        with zipfile.ZipFile(B/'重放包.zip') as src:
            for name in src.namelist():z.writestr(name,src.read(name))
    else:
        for name in json.loads((B/'input-sha256.json').read_text()):
            p=B.parent/name
            z.write(p,p.relative_to(R.parents[1]))
        for p in B.rglob('*'):
            if p.is_file() and p.suffix not in ('.pyc','.zip') and not p.name.startswith('.'):
                z.write(p,p.relative_to(R.parents[1]))
    for p in files+[R/'manifest.sha256']:z.write(p,p.relative_to(R.parents[1]))
with zipfile.ZipFile(R/'ACL2027_tables_replay.zip') as z:
    assert z.testzip() is None
    print(len(z.namelist()),'entries')
