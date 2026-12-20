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
from itertools import chain
def combined(file):
    return read(file,R)+read(file+'_external',R)
def rawtable(rows):
    return sheet([k for k in rows[0] if k not in ('ids','order','prediction','live_sha256')],rows)
routes=combined('routes')+read('routes_heavy',R)+read('routes_apw',R)
index=defaultdict(list)
for r in routes:index[r['source'],r['method'],int(r['budget'])].append(r)
main=[['source','method','budget','boards','paid','flips','eligible']+[k+'_'+t for k in ['yes','decided','mae_pp'] for t in ['mean','sd','min','max']]]
for (s,m,p),v in sorted(index.items()):
    z=[s,m,p,len(v)//3]+[int(totals(v,k)[0]) for k in ['paid','flips','eligible']]
    z+=four(totals(v,'yes'))+four(totals(v,'decided'))+four([x*100 for x in totals(v,'mae',average=True)])
    main.append(z)
bytask=[]
for s in ('mmlu','platinum','chaos'):
    f=read('integer_proof')
    for r in f:
        if r['source']!=s:continue
        b=r['board']
        q=[t for t in read('onecap',R) if t['board']==b][0]; f0=[t for t in read('full_proof',R.parent/'foldbench-20261213-tables') if t['board']==b][0]
        out=dict(source=s,board=b,flips=r['flips'],paid=r['n'])
        out['n']=r['n'];out['paid']=int(f0['paid'])
        for tag,limit,method in [('bits',r['feasible'],'pack_bits'),('one',q['feasible'],'pack_unanimous'),('full',f0['certified'],'pack_width')]:
            counts=[int(t['yes']) for t in index[s,method,50] if t['board']==b]
            assert len(counts)==3 and max(counts)<=int(limit)
            out[tag+'_achieved']=st.mean(counts);out[tag+'_cap']=limit
        bytask.append(out)
ab=[]
for s in ('mmlu','platinum','chaos'):
    rows=[r for r in bytask if r['source']==s]
    for r in rows:
        if not int(r['flips']):continue
        for m in ('one','full'):
            rest=[v for v in rows if v!=r]
            ab.append(dict(source=s,omitted=r['board'],variant=m,remaining_flips=sum(int(t['flips']) for t in rest),
               achieved=sum(float(t[m+'_achieved']) for t in rest),old_ceiling=sum(int(t['bits_cap']) for t in rest),
               delta=sum(float(t[m+'_achieved'])-int(t['bits_cap']) for t in rest)))
for name,items in [('caps_by_task',bytask),('leave_out',ab)]:
    with (R/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
with (R/'metrics.csv').open('w',newline='') as f:csv.writer(f).writerows(main)
tabs={
 '说明':[['项目','查看方式','口径'],
 ['指标','主表见方法汇总，按 source 和 budget 筛选。yes 为确认反超，decided 含确定排除。','越多越好'],
 ['预算','小数向上取整。每道题的所有系统新分同时付费。','20 / 50 / 75 / 90'],
 ['误差','汇总表 mae_pp 是百分点。原始明细的 mae 为比例，乘 100 即百分点。','越小越好'],
 ['波动','方法汇总按种子加总或均值，再计算三个种子的标准差和范围。置信区间按任务重采样。','不拆分模型对'],
 ['档案','pack_bits 只用旧分，pack_unanimous 每个待定旧分组一位，pack_width 读取完整同答关系。','蓝底为冻结方法'],
 ['上限','逐任务上限要求一份共享题单。individual_cost 允许各对单独选题，二者都使用事后真值。','不可部署'],
 ['迁移','新 WANLI 全集与分层重合，逻辑题 fixed 是子集。不要把它们汇总为独立任务。','详见说明文档']],
 '方法汇总':main,'逐任务上限':rawtable(bytask),'移除单任务':rawtable(ab),'交叉效应':flat('mechanism',R),
 '配对区间':flat('intervals',R),'逐对实例':flat('witness',R),'逐对最少题数':flat('individual_cost',R),
 '编码字节':rawtable(combined('size')),'覆盖同答':rawtable(combined('coverage')),'信息消融':rawtable(combined('caps')),
 '判定成本':rawtable(combined('times')),'估分回归':flat('predictor_summary',R),'IRT':flat('tiny_summary',R),
 '有限等级':flat('finite_more_summary',R),'逻辑修订':flat('summary',R/'logic'),
 '译文多样性':rawtable(list(chain.from_iterable(read(prefix+'-wmt23-'+lang,R) for prefix in ['extras','diversity'] for lang in ['ende','zhen']))),
 '逐种子':rawtable(routes)}
if (R/'acquire_summary.csv').exists():tabs['主动学习']=flat('acquire_summary',R)
def col(n):
    s=''
    while n:n,r=divmod(n-1,26);s=chr(65+r)+s
    return s
ns='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
rels='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
pkg='http://schemas.openxmlformats.org/package/2006/relationships'
types='application/vnd.openxmlformats-officedocument.spreadsheetml.'
xlsx=R/'ACL2027_depth.xlsx'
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

print('XLSX',len(tabs),'sheets',len(routes),'runs')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for suf in ['.pdf','.tex','.xlsx']:
    p=R/('ACL2027_depth'+suf)
    dest=R.parents[1]/p.name
    if dest.exists() and digest(dest)!=digest(p):
        prev=R/('revision-'+digest(dest)[:10]+suf)
        if not prev.exists():shutil.copyfile(dest,prev)
    shutil.copyfile(p,dest)
