"""Read-only with respect to all experimental CSVs. Produce a standalone LaTeX table supplement."""
from pathlib import Path
import csv,statistics as st, math,collections,sys,json
R=Path(__file__).resolve().parent
D=R.parent/'foldbench-20261212-comparison'/'results'
F=R.parent/'foldbench-20261206-frontier'/'finite-grade'/'results'
def read(name,base=D):
    with (base/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def local(name):return read(name,R)
def floatval(x):return float(x) if x not in (None,"") else None
def rr(x,k=2):return '---' if x is None else f'{x:.{k}f}'
def sign(x):return f'{x:+.2f}' if abs(x)>.000001 else '0.00'
def span(a,b):return r'[{0}, {1}]'.format(rr(float(a)),rr(float(b)))
def nfmt(x):return f'{int(x):,}'
def ms(x,d=2):
    x=list(x)
    if len(x)==1:return str(int(x[0]))
    return rr(st.mean(x),d)+r'\,{\color{muted}\scriptsize$\pm$'+rr(st.stdev(x),d)+'}'
def rng(v,d=0):return '['+rr(min(v),d)+', '+rr(max(v),d)+']'
def cut(a,g):return [r for r in a if r['source']==g]
def agg(items,k="yes",by="seed",avg=False):
    bucket=collections.defaultdict(list)
    for x in items:
        if x.get(k) not in (None,""):bucket[x[by]].append(float(x[k]))
    return [(st.mean if avg else sum)(v) for _,v in sorted(bucket.items())]
def total(items,k):return sum(int(r[k]) for r in items)
def at(a,**keys):return [r for r in a if all(r[k]==str(v) for k,v in keys.items())]
M,P,N,L,D19,D20,D22,D23,S1,S2,W1,W2=G=('mmlu','platinum','chaos','challenge23','trec19-mean','trec20-loosen','trec22-loosen','trec23-loosen','summeval-s46-s5','summeval-s5-s55','wmt23-ende','wmt23-zhen')
names=dict(zip(G,['MMLU-Redux','PlatinumBench','ChaosNLI','LLMJudge','TREC DL19','TREC DL20','TREC DL22','TREC DL23','SummEval 4.6--5','SummEval 5--5.5','WMT EN--DE','WMT ZH--EN']))
A='pack_width'
methods=dict(zip(('uniform','old_bits','answers','maxdist','avg','var','rho','tau_c','lcmd','tiny','apw','bestsample','anneal','mrmr_mid','mrmr_miq','lure','fisher','active_width','candidate','no_direction','focus_forecast','pack',A),
['Uniform','Old-score disagreement','Answer disagreement','MaxDist','Mean (TACL 25)','Variance (TACL 25)',r'Consistency $\rho$ (TACL 25)',r'Consistency $\tau_c$ (code)','LCMD (JMLR 23)','Tiny (ICML 24)','APW-hard (EACL 24)','BestSample (EMNLP 25)','Annealing (EMNLP 25)','MID (NeurIPS 26)','MIQ (NeurIPS 26)','Entropy / LURE (NeurIPS 25)','Fisher (ACL 21)','Unresolved width','Directional score','No direction','Forecast','Predicted-gain plan','Ours (frozen)']))
labels={'uniform':'Reference rules','avg':'Published selection rules adapted to the available archive','fisher':'Feedback-based reference','active_width':'Internal controls','pack_width':'Frozen method'}
def rlabel(m):return methods.get(m,m)
data={(r['source'],r['method'],int(r['budget'])):r for r in read('summary')}
def stat(g,m=A,b=50):return data[g,m,b]
def val(g,m=A,b=50,k='yes'):return floatval(data.get((g,m,b),{}).get(k))
def ns(g,m,b=50):return [val(g,m,b,'yes_s'+str(i)) for i in range(3)]
def counts(g,m,b=50,d=1):return '---' if val(g,m,b) is None else ms(ns(g,m,b),d)
def asint(g,m=A,b=50,k='flips'):return int(val(g,m,b,k))
oracle=read('oracle')
def ceiling(g,b=50,k='upper'):
    x=at(oracle,source=g,budget=b)
    return total(x,k) if x else None
def sds(v):return [a for a in v if a is not None]
out=[]
def add(s=''):out.append(s)
add(r"""\documentclass[10pt,a4paper]{article}
\usepackage[margin=19mm,top=16mm,bottom=17mm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{times,amsmath,amssymb,graphicx,booktabs}
\usepackage[table]{xcolor}
\usepackage{microtype}
\definecolor{ink}{HTML}{182334}
\definecolor{accent}{HTML}{1E527B}
\definecolor{frozen}{HTML}{E7F1FB}
\definecolor{muted}{HTML}{465A6D}
\definecolor{soft}{HTML}{F1F5F6}
\definecolor{teal}{HTML}{116653}
\definecolor{warn}{HTML}{93442D}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0pt}
\setlength{\aboverulesep}{1.4pt}\setlength{\belowrulesep}{1.4pt}
\newcommand{\best}[1]{{\bfseries #1}}
\newcommand{\runner}[1]{\underline{#1}}
\newcommand{\up}{$\uparrow$}
\newcommand{\dn}{$\downarrow$}
\newcommand{\hd}[1]{\textbf{#1}}
\newcommand{\stamp}[1]{{\color{accent}\rmfamily\bfseries\fontsize{8.2}{10}\selectfont #1}}
\newcommand{\flag}[1]{{\color{teal}\bfseries #1}}
\newcommand{\fail}[1]{{\color{warn}#1}}
\newcommand{\sectionline}[3]{\stamp{EVALUATION AFTER A GRADING CHANGE}\hfill\stamp{#1\hspace{10pt}/\hspace{10pt}#2}\par
\vspace{4pt}\hrule height .8pt\vspace{7pt}{\fontsize{16}{18}\selectfont\bfseries #3\par}\vspace{8pt}}
\newcommand{\note}[1]{\par\vspace{4pt}{\fontsize{9.3}{11.3}\selectfont #1\par}}
\newcommand{\entry}[1]{\par\vspace{6pt}{\fontsize{9.5}{11.7}\selectfont #1\par}}
\newcommand{\captext}[3]{\note{\textbf{Table #1. #2} #3}}
\newcommand{\grp}[2]{\multicolumn{#1}{l}{\color{accent}\itshape #2}\\}
\newsavebox{\tblbox}
\begin{document}
\color{ink}
""")
page_no=0;tn=0
def page(short,name):
    global page_no
    if page_no:add(r'\vfill\clearpage')
    page_no+=1
    add(r'\sectionline{'+short+'}{'+f'{page_no:02d}'+'}{'+name+'}')
def line(a):return ' & '.join(map(str,a))+r' \\'
def grouped(s,n):return r'\multicolumn{'+str(n)+r'}{c}{\textbf{'+s+'}}'
def tab(head,body,title,note='',spans=None,size=8.7,stretch=1.05,sep=3.6,align=None):
    global tn
    tn+=1
    n=len(head)
    colspec=align or 'l'+'r'*(n-1)
    seq=[r'\toprule']
    if spans:
        start=2;rules=[]
        for label,count in spans:
            rules.append(r'\cmidrule(lr){'+str(start)+'-'+str(start+count-1)+'}')
            start+=count
        assert start==n+1,(tn,head,spans)
        seq.extend([line(['']+[grouped(label,k) for label,k in spans]),''.join(rules)])
    seq.extend([line([r'\hd{'+s+'}' for s in head]),r'\midrule'])
    for i,row in enumerate(body):
        if type(row)==str:
            if i:seq.append(r'\midrule[.35pt]')
            if row:seq.append(r'\grp{'+str(n)+'}{'+row+'}')
        else:
            style=''
            if isinstance(row,tuple):style,row=row
            assert len(row)==n,(tn,row,head)
            if style:
                row=list(row);row[0]=r'\textbf{'+row[0]+'}'
                style=r'\rowcolor{'+style+'}'
            seq.append(style+line(row))
    seq.append(r'\bottomrule')
    add('% Table '+str(tn))
    size=round(size*{1:1.09,2:1.035,3:1.20,4:1.05,5:1.2,6:1.014,7:1.09,8:1.12,9:1.09}[page_no],2);add(r'\begingroup\fontsize{'+str(size)+'}{'+str(round(size*1.14,2))+r'}\selectfont\setlength{\tabcolsep}{'+str(sep)+r'pt}\renewcommand{\arraystretch}{'+str(stretch)+r'}')
    # Same source is used whether the natural width fits or requires shrinkage.
    add(r'\def\bodyrows{%')
    add('\n'.join(seq)+'%')
    add('}')
    add(r'\sbox{\tblbox}{\begin{tabular}{'+colspec+r'}\bodyrows\end{tabular}}%')
    add(r'\typeout{TABLE-WIDTH '+str(tn)+r' = \the\wd\tblbox / \the\linewidth}%')
    add(r'\noindent\ifdim\wd\tblbox>\linewidth\resizebox{\linewidth}{!}{\usebox{\tblbox}}\else\advance\tabcolsep by \dimexpr(\linewidth-\wd\tblbox-0.05pt)/'+str(2*n)+r'\relax\begin{tabular}{'+colspec+r'}\bodyrows\end{tabular}\fi\par\endgroup')
    add(r'\captext{'+str(tn)+'}{'+title+'}{'+note+'}')
def gap(n=14):add(r'\par\vspace{'+str(n)+'pt plus 3pt minus 2pt}')
def txt(x):add(r'\entry{'+x+'}')
def rank_rows(entries,dirs,group=True,primary=A):
    best=[]
    for j,desc in enumerate(dirs):
        allx=sorted(set(round(vals[j][0],9) for m,vals in entries if vals[j][0] is not None),reverse=desc)
        best.append(allx[:2] if len(allx)>=2 else [])
    out=[]
    for m,vs in entries:
        if group and m in labels:out.append(labels[m])
        row=[rlabel(m)]
        for j,(val0,cell) in enumerate(vs):
            if val0!=None and round(val0,9) in best[j]:
                first=best[j][0]==round(val0,9)
                a,sep,b=cell.partition(r'\,')
                if first or abs(val0)>1e-12:
                    cell=(r'\best{' if first else r'\runner{')+a+'}'+sep+b
            row.append(cell)
        out.append(('frozen',row) if m==primary else row)
    return out

page('MAIN RESULTS','How many reversals can a half-budget review certify?')
entries=[]
for m in methods:
    cells=[]
    for g in (M,P):
        cells.extend([(val(g,m),counts(g,m)),(val(g,m,k='micro_pct'),rr(val(g,m,k='micro_pct'))),
             (val(g,m,k='decided'),rr(100*val(g,m,k='decided')/val(g,m,k='eligible'),1)),
             (val(g,m,k='avg_tau'),rr(val(g,m,k='avg_tau'),3))])
    entries.append((m,cells))
tab(['Method']+['Rev.\\up','Rec.\\up','Dec.\\up',r'$\tau_b$\up']*2,rank_rows(entries,[True]*8),
    'Review effectiveness and ranking fidelity at 50\\% cost.',
    r'Rev. is the mean number of confirmed reversals $\pm$ sample SD over three ordering or sampling seeds. Rec. is recall among true reversals (\%). Dec. includes positive and negative decisions (\%). $\tau_b$ uses a common score estimator. \textbf{Bold} and \underline{underline} mark the two highest distinct unrounded means, including ties. Blue marks the frozen method. Zero means are not underlined. All methods use the same verifier.',
    [('MMLU-Redux ($F=94$)',4),('PlatinumBench ($F=104$)',4)],size=8.45,sep=3.0)
gap(13)
rows1=[]
for g in G:
    if g in (L,S1):rows1.append('')
    r=stat(g)
    rows1.append([names[g],r['positive_boards']+'/'+r['boards'],nfmt(r['paid'])+' / '+nfmt(r['n']),nfmt(r['eligible']),r['flips'],rr(float(r['yes']),0),rr(float(r['decided']),0),ceiling(g,k='individual'),ceiling(g)])
tab(['Source','Tasks$^+$','Paid / all','Pairs','$F$','Rev.','Dec.','Separate','Shared'],rows1,
    'The same review fraction can impose different ceilings.',
    r'Tasks$^+$ counts tasks with a reversal over all tasks. One paid row reveals all systems on a fixed item. $F$ counts strict reversals with a margin above 1 percentage point in both directions. Separate allows different purchases for each pair. Shared optimizes a single set per task after seeing every new grade. Dec. here is a count. Both translation panels were held out from policy selection.',size=8.8,stretch=1.1)
txt(r'\textbf{Reading the gap.} On MMLU, all 94 reversals can be certified individually, yet only 92 fit in one shared schedule per task. On both WMT panels, the cheapest positive certificate already costs more than half the panel.')
page('TRANSFER','Transfer across tasks and grading rules')
def suite(cols,description,blurb):
    mat=[(m,[(val(g,m,b),counts(g,m,b)) for g,b,_ in cols]) for m in methods]
    tab(['Method']+[z for _,_,z in cols],rank_rows(mat,[True]*len(cols)),description,blurb,size=8.0,stretch=1.025,sep=2.75)
suite([(g,50,s) for g,s in zip((N,L,D19,D20,D22,D23),['Chaos','Judge','DL19','DL20','DL22','DL23'])],
      'Confirmed reversals at 50\\% cost on inference and retrieval.',
      r'Each value is a three-seed mean $\pm$ SD. ChaosNLI has two reversals. Judge is LLMJudge. DL19 uses new judgments. DL20, DL22 and DL23 relax the relevance threshold. LLMJudge and DL23 may share queries. APW-hard requires at most 600 rows. A dash denotes an inapplicable run.')
gap(11)
suite([(g,b,s) for g,b,s in [(S1,90,'4.6--5'),(S2,90,'5--5.5'),(W1,75,'EN--DE 75'),(W1,90,'EN--DE 90'),(W2,75,'ZH--EN 75'),(W2,90,'ZH--EN 90')]],
      'Higher budgets for judge upgrades and translation.',
      r'The two SummEval columns use 90\% of 100 articles with six ratings per system. WMT uses 75\% or 90\% of aligned segments. All four panels have a zero positive ceiling at the primary 50\% budget. All secondary comparisons keep the original policy fixed. Scores are replay outcomes under our protocol.',)
page('UNCERTAINTY','Paired differences and run-to-run variation')
ci={(x['source'],x['opponent'],int(x['budget'])):x for x in read('bootstrap')}
rows=[]
for m in methods:
    if m==A:continue
    if m in labels:rows.append(labels[m])
    arr=[rlabel(m)]
    for g in (M,P):
        u=ci[g,m,50]
        lo,hi=float(u['lo']),float(u['hi'])
        delta=sign(float(u['delta_pp']))
        if lo>0:delta=r'\flag{'+delta+'}'
        if hi<0:delta=r'\fail{'+delta+'}'
        arr+=[delta,span(lo,hi),'/'.join(u[z] for z in ('wins','ties','losses')),sign(float(u['macro_delta_pp']))]
    rows.append(arr)
tab(['Ours minus']+[r'$\Delta$','95\\% CI','W/T/L','Macro']*2,rows,'Paired uncertainty in confirmation recall, in percentage points.',
    r'Each draw resamples entire tasks after averaging seeds within a task. The interval uses the 2.5th and 97.5th percentiles. MMLU has 5,000 valid draws. Platinum has 4,998, as two draws have no positives. W/T/L compares task means. Macro gives each positive task equal weight. Green indicates an interval strictly above zero. Intervals are descriptive, without multiplicity correction.',
    [('MMLU-Redux (57 subjects)',4),('PlatinumBench (14 tasks)',4)],size=8.1,sep=2.8)
gap(14)
rs=[]
for m in ('uniform','answers','avg','var','tiny','anneal','mrmr_miq','focus_forecast','no_direction','pack',A):
    x=[rlabel(m)]
    for g in (M,P):
        s=ns(g,m)
        x+=[int(t) for t in s]+[ms(s,2)]
    rs.append(('frozen',x) if m==A else x)
tab(['Selector']+['0','1','2','Mean $\\pm$ SD']*2,rs,'Individual seed counts at the primary endpoint.',
    r'These are seeds for selection, sampling or tie-breaking on existing grades. They do not represent independent training runs. A zero SD concerns these three runs only. Training uncertainty and variation across future benchmarks are not estimated.',
    [('MMLU-Redux',4),('PlatinumBench',4)],size=8.8,stretch=1.08)
txt(r'\textbf{A matched comparison.} Relative to answer disagreement, the frozen plan gains 10.99 points on MMLU and 13.46 on Platinum. The latter interval includes zero. Most tasks lack a reversal or yield identical counts. A stable result across seeds can still be sensitive to the choice of tasks.')

page('ATTRIBUTION','What does retaining answer equality buy?')
ab=read('archive_factorial')
integers=read('integer_proof')
bounds={r['board']:int(r['certified']) for r in local('full_proof')}
t=[];scores={}
def task(b):
    return b.split('-',1)[1].replace('_',' ').replace('mnli m','MNLI-m').replace('squad','SQuAD').replace('hotpotqa','HotpotQA').replace('gsm8k','GSM8K').replace('drop','DROP').replace('tab fact','TabFact').replace('svamp','SVAMP').title().replace('Squad','SQuAD').replace('Hotpotqa','HotpotQA').replace('Gsm8K','GSM8K').replace('Drop','DROP').replace('Tabfact','TabFact').replace('Svamp','SVAMP').replace('Mnli-M','MNLI-m')
for g in (M,P,N):
    t.append(names[g]+' / '+str(asint(g,k='positive_boards'))+' positive tasks out of '+str(asint(g,k='boards')))
    scores[g]=[]
    for r in cut(integers,g):
        n=int(r['flips']);b=r['board']
        if not n:continue
        v=[int(r['full'+str(u)]) for u in range(3)]
        old=agg(at(ab,board=b,planner='bits',verifier='bits'))
        B=int(r['upper']);f=st.mean(v);gap0=f-B
        scores[g].append((n,st.mean(old),B,f,bounds[b]))
        disp=(r'\flag{+'+str(int(gap0))+'}' if gap0>0 else (r'\fail{'+str(int(gap0))+'}' if gap0<0 else '0'))
        t.append([task(b),r['budget'],n,ms(old,1),B,ms(v,1),bounds[b],disp])
    s=[sum(c) for c in zip(*scores[g])]
    t.append(('soft',['All positive tasks',sum(int(x['budget']) for x in cut(integers,g) if int(x['flips'])),int(s[0]),rr(s[1]),int(s[2]),rr(s[3]),int(s[4]),f'{s[3]-s[2]:+.0f}']))
tab(['Task','Paid','$F$','Bits','$B^*$','Full','$E^*$','Full $- B^*$'],t,'Every task with at least one true reversal, at 50\\% cost.',
  r'Bits uses old correctness plus equality implied by the old grading rule. Full also uses the true answer partition. Each runs the same planner. $B^*$ and $E^*$ are hindsight optima with the corresponding information at verification. A positive last column exceeds every valid bits-only schedule on that task. Negative values identify missed opportunities. Subtotals exclude tasks with no reversals.',size=8.45,stretch=1.03)
gap(12)
sens=[]
paired=local('paired')
for g in (M,P):
    sens.append(names[g]+' / '+str(asint(g,k='positive_boards'))+' tasks with reversals')
    for x,y,label in [('full','bits','Full vs. Bits'),('full','bitcap','Full vs. $B^*$'),('fullcap','bitcap','$E^*$ vs. $B^*$'),('unanimous','bits','Flag vs. Bits'),('unanimous','bitcap','Flag vs. $B^*$')]:
        z=at(paired,source=g,test=x,base=y)[0]
        sens.append([label,sign(float(z['pp'])),span(z['low'],z['high']),sign(float(z['macro'])),
            '/'.join(z[j] for j in ('w','t','l')),span(z['omit_lo'],z['omit_hi'])])
tab(['Comparison','Micro','95\\% CI','Macro','W/T/L','Leave-one-out'],sens,
    'Sensitivity to task composition, in percentage points.',
    r'Micro pools reversals. Macro gives each positive task equal weight. The paired interval uses all tasks as in Table 5. Win counts and omissions use positive tasks. Flag stores one unanimity bit per unresolved block (Table 17). Without Virology, Full certifies 64 versus 68 for $B^*$.',size=8.8)
gap(11)
cross=[]
for key in ['bits','full']:
    v=['Old correctness' if key=='bits' else 'Answer groups']
    for g in (M,P):
        for verifier in ('bits','full'):
            v.append(ms(agg(at(ab,source=g,planner=key,verifier=verifier))))
    cross.append(v)
tab(['Planner sees']+['Bits verifier','Full verifier']*2,cross,'The same purchases, scored twice.',
    r'The verifier does not infer the missing archive from the planner’s choice of items. Each horizontal contrast fixes all purchased rows. Each vertical contrast fixes all verification rules.'.replace('’',"'"),[('MMLU-Redux',2),('PlatinumBench',2)],size=8.9)
page('CONTROLS','Ablations, margins and failed improvements')
controls=read('controls')
gg=[M,P,L,D19,D20,D22,D23]
c=['A. Preserve the verifier and vary only acquisition']
for method,label in [('sieve_uniform','Feasible first, random'),('sieve_answers','Feasible first, disagreement'),('sieve_avg','Feasible first, low mean'),('sieve_var','Feasible first, high variance'),('horizon_screen','Feasible first, forecast weight'),('score_only','Without joint planning'),('original','Ours (frozen)')]:
    line1=[label]+[ms(agg(at(controls,method=method,source=g)),1) for g in gg]
    c.append(('frozen',line1) if method=='original' else line1)
c+=['B. Preserve the frozen schedule and remove all cross-system equality from the verifier']
c+=[['Independent unknown scores']+[ms(agg(at(controls,method='same_queue_no_equality',source=g)),1) for g in gg]]
tab(['Variant','MMLU','Platinum','Judge','DL19','DL20','DL22','DL23'],c,
    'Ablations at 50\\% cost.',
    r'The feasibility screen keeps pairs whose best remaining changes could close their deficit. The last row deliberately removes even implied equality. Table 9 uses the stronger bits-only reference. Without joint planning, performance drops by one on MMLU and four on Platinum but improves by one on DL23.',size=8.5)
gap(13)
margins=read('sensitivity')
q=[]
for g in G:
    one=[names[g]]
    for mar in ('5','10','20'):
        z=at(margins,source=g,margin=mar)
        one+=[int(agg(at(z,method=A),'flips')[0]),ms(agg(at(z,method='answers')),1),ms(agg(at(z,method=A)),1)]
    q.append(one)
tab(['Source']+['$F$','Disagr.','Ours']*3,q,'Both strict margins change together.',
    r'The candidate set and true reversals change at each threshold. Every margin-dependent rule is rerun, using the same 50\% budget. Disagr. is answer disagreement, with the same verification rules as Ours.',
    [(r'0.5 pp',3),(r'1 pp',3),(r'2 pp',3)],size=8.2,sep=2.45)
gap(12)
sided=local('one_sided')
q=[]
for g in (D20,D22,D23,W1,W2):
    z=at(sided,board=g)
    t0=z[0]
    d=100*(1-int(t0['variable'])/int(t0['previously_counted']))
    item=[names[g],rr(d,1)]
    for b in (20,50,75,90):
        item+=[ms(agg(at(z,budget=b,method=m)),1) for m in ['focus_forecast','live_only']]
    q.append(item)
tab(['Source','Fixed \\%']+['Forecast','Live']*4,q,'A narrower correction model can harm performance.',
    r'Fixed is the percentage of different-output item--pair entries whose score gap cannot change. Live excludes these entries when forecasting revisions. The narrower forecast loses 12 reversals on DL20 and five on DL23 at the primary budget. We retain the original method.',[('Rule',1)]+[(str(i)+r'\%',2) for i in (20,50,75,90)],size=8.2,sep=2.3)
gap(11)
sour=local('one_sided')
src=read('mqm_no_source')
rev={x['board']:x for x in read('mqm_no_source_oracle')}
rows=[]
for g in (W1,W2):
    v=at(src,board=g,method=A)
    o=rev[g]
    rows.append([names[g],v[0]['old_changes']+' / '+v[0]['new_changes'],str(asint(g))+' / '+o['flips'],str(min(int(x['minimum']) for x in at(read('individual'),board=g,budget=50)))+' / '+o['min_first'],
        stat(g)['paid'],o['upper'],ms(agg(at(v,budget=90)),1)])
tab(['WMT panel','Edits','True','First cost','50\\% paid','Cap','90\\% Rev.'],rows,
    'Removing source-issue spans.',
    'Edits count old / new grade changes. True and First cost report the original / filtered results. The last two columns use filtered labels. Both half-budget caps remain zero.',size=8.7)
page('BUDGETS','Which conclusions survive a budget change?')
mat=[]
for m in methods:
    mat.append((m,[(val(g,m,b),counts(g,m,b)) for g in (M,P) for b in (20,50,75,90)]))
tab(['Method']+[str(b)+'\\%' for b in (20,50,75,90)]*2,rank_rows(mat,[True]*8),
    'Confirmation count by budget, averaged across the same three seeds.',
    r'Each cell uses a separately budgeted run. Adaptive plans need not be prefixes of a longer plan. The primary comparison stays at 50\%. Ties at saturation provide no evidence of superiority.',
    [('MMLU-Redux ($F=94$)',4),('PlatinumBench ($F=104$)',4)],size=8.1,sep=2.5)
gap(13)
q=[]
for g in G:
    rec=[names[g],asint(g)]
    for b in (20,50,75,90):
        o=ceiling(g,b)
        rec.append(counts(g,A,b)+' / '+(str(o) if o is not None else '---'))
    q.append(rec)
tab(['Source','$F$','20\\%','50\\%','75\\%','90\\%'],q,
    'Frozen confirmations / oracle ceiling for a single shared schedule.',
    'An uncomputed ceiling is marked with a dash. At 75\\% cost, four ZH--EN reversals can each be certified separately. A single common schedule can certify at most one.',size=8.55,stretch=1.13)
gap(14)
rows=[]
for g in [L,D19,D20,D22,D23,W1,W2]:
    a=at(oracle,source=g,budget=50)[0]
    rows.append([names[g],a['n'],a['paid'],a['min_first'],a['individual'],a['upper'],format(float(a['uniform_exact']),'.6f')])
tab(['Panel','Rows','Budget','First','Separate','Shared','Random expectation'],rows,
    'Feasibility and exact uniform-sampling expectation.',
    'First is the minimum number of purchases needed for even one positive certificate after seeing all grades. The final column counts favorable combinations exactly before division. Expectations can be positive even if all three random runs observed zero.',size=8.6)

page('ARCHIVE DESIGN','Can a smaller archive preserve the benefit?')
sz=local('archive_size');mo=local('mask_orders');per=local('permutations')
q=[]
mode_labels={'bits':'Old correctness','unanimous':'Unanimity flag','first':'First group','largest':'Largest group','full':'Full partition','best_old':'Highest old score','worst_old':'Lowest old score'}
for g in [M,P,N]:
    q.append(names[g]+' / '+nfmt(stat(g)['n'])+' rows')
    ref=sum(agg(at(sz,source=g,mode='full'),'bits'))
    for mode in ('bits','unanimous','first','largest','full'):
        z=at(sz,source=g,mode=mode)
        r=[mode_labels[mode],rr(total(z,'bits')/total(z,'n')),nfmt(total(z,'bytes')//3),
             rr(100*total(z,'bits')/ref,1),ms(agg(z)),ms(agg(z,'same_schedule')),ms(agg(z,'full_after')),ms(agg(z,'decided'),1)]
        q.append(('frozen',r) if mode=='full' else r)
tab(['Archive','Bits/row','Bytes','Size \\%','Own','Fixed plan','Full check','Decided'],q,
    'Side information above the old scores, at 50\\% review cost.',
    r'Size compares payload bits with the full code. Bytes include per-task byte padding, excluding the common metadata and file headers. Own plans and verifies with the same archive. Fixed plan keeps the full-archive schedule. Full check reuses each compact schedule with the full verifier. These are exploratory variants. The full partition is the registered reference.',size=8.7,stretch=1.1,sep=3.1)
gap(14)
orders=[]
for m in ['first','largest','best_old','worst_old','full']:
    info=[mode_labels[m]]
    for g in (M,P):
        z=cut(per,g) if m=='full' else at(mo,mode=m,source=g)
        dist=agg(z,by='seed' if m=='full' else 'order')
        assert len(dist)==20
        info+=[ms(dist),rng(dist),str(sum(x>total(cut(integers,g),'upper') for x in dist))+'/20']
    orders.append(('frozen',info) if m=='full' else info)
tab(['Group retained']+['Mean $\\pm$ SD','Range','$>B^*$']*2,orders,
    'Twenty permutations of the public system order.',
    r'The item tie-break stays at seed 0. $>B^*$ counts runs above the old-correctness optimum. The first-group result of 84 on MMLU in the original order falls to 80.15 on average. No variant here replaces the frozen result. Permutations test stability and do not add independent datasets.',[('MMLU-Redux',3),('PlatinumBench',3)],size=9,stretch=1.13)
gap(14)
test=[]
for b in G:
    z=cut(per,b)
    dist=agg(z)
    test.append((names[b],asint(b,k='yes'),rng(dist),rng(agg(z,'decided'))))
hh=[list(test[i]+test[i+6]) for i in range(6)]
tab(['Source','Rev.','Range','Dec. range']*2,hh,'Full-archive stability under the same order permutations.',
    'Rev. uses the original system order. The two ranges summarize confirmations and all decisions across twenty orders. Equal counts need not imply identical purchase sequences.',size=8.55,stretch=1.12,align='lrrrlrrr')
txt(r'\textbf{Encoding rule.} Split a row by old correctness. Skip blocks whose equality is already implied by the old grading rule. For other blocks, store either one unanimity bit, one membership mask, or the index of the anonymous partition. Use the exact code whenever it fits in the mask budget. Unrecorded equalities are treated as unknown.')
txt(r'\textbf{Practical implication.} The unanimity flag uses under one third of a bit per original row on average. On Platinum, this raises mean confirmations from 20 to 31.33. The bits-only ceiling is 26. The effect is conditional on the stored metadata and the fixed payment protocol.')
page('STOPPING','How early can every pair be decided?')
stops=read('stops')
tasks=['dl20','dl21','judgebench23','sem16-en','sem17-en','sem17-en-aligned','sem17-ar']
ts=['DL20','DL21','Judge','EN16','EN17','EN17-R','AR17']
ord_names=dict(zip(('id_static','id_active','random_active','diversity','avg','var','rho','tau_c','lcmd','maxdist','hara','sqrt_disagreement','picker','width','product'),['ID without skipping','ID with skipping','Random','Output diversity','Mean','Variance',r'Consistency $\rho$',r'Consistency $\tau_c$','LCMD','MaxDist','Hara loss difference','Root disagreement','Model Picker','Total width','Expected product drop']))
mat=[]
for m,title in ord_names.items():
    z=at(stops,method=m)
    cells=[]
    for t in tasks:
        x=[int(r['paid']) for r in at(z,board=t)]
        cells.append((st.mean(x),ms(x,1)))
    mat.append((title,cells))
outrows=rank_rows(mat,[False]*len(tasks),False,'')
prior=at(read('跨任务比较',F),direction='fine-coarse')
outrows.extend(['',('soft',['Hindsight minimum']+[at(prior,board=t)[0]['all_pairs_minimum_feasible'] for t in tasks])])
tab(['Selector']+ts,outrows,'Rows purchased until all positive and negative decisions are fixed. Lower is better.',
    r'Only the first rule omits dynamic skipping. ID, width and product use fixed ties and yield a single count. Other rules show three-seed means $\pm$ SD. The hindsight row is excluded from ranking. EN17-R realigns the English archive and overlaps EN17. AR17 contains only one eligible pair, with no reversal.',size=8.4,stretch=1.1)
gap(14)
q=[]
rels=read('relevance')
for tag,name in zip(tasks,ts):
    r,s=at(rels,board=tag)
    q.append([name,nfmt(r['n']),r['m'],r['flips'],r['at_zero'],r['variable'],r['hardest'],r['universal'],s['at_zero'],nfmt(s['hardest']),nfmt(s['universal'])])
tab(['Panel','Rows','Sys.','$F$','Free','Variable','Hard','Static','Free','Hard','Static'],q,
    'The direction of the grading change controls the information requirement.',
    r'Free counts positives certified at zero cost. Variable counts rows whose score difference can change for any eligible pair. Hard is the largest single-pair worst-case cost. Static is the exact size of a fixed set sufficient for every admissible completion. The two directions can have different eligible pairs.',[('Panel',3),('Fine to coarse',4),('Coarse to fine',3)],size=8.6,stretch=1.14)
gap(14)
q=[]
for tag,name in zip(tasks[3:],ts[3:]):
    z=at(stops,board=tag)
    static,active,width,prod=[int(at(z,method=m)[0]['paid']) for m in ['id_static','id_active','width','product']]
    q.append([name,static,active,width,prod,static-active,active-width,rr(100*(1-width/active),1)])
tab(['Panel','Static ID','Live ID','Width','Product','Skip gain','Order gain','Order \\%'],q,
    'Separate skipping from prioritization.',
    r'Skip gain holds the ID order fixed. Order gain compares width and ID with identical eligibility checks. On EN16, 360 of 379 saved rows result from skipping. The remaining 19 represent 19.6\% of the 97-row live baseline.',size=8.8)
gap(11)
q=[]
for b in sorted(set(r['board'] for r in local('subset_levels'))):
    z=at(local('subset_levels'),board=b);last=z[-1];p=z[-2]
    u=at(local('full_proof'),board=b)[0]
    q.append([task(b),u['real'],u['single'],u['certified'],p['survived'],last['pairs'],last['survived']])
tab(['Task','$F$','Separate','Witness','Live at $k^*$','Next size','Live above'],q,
    'Independent integer certificate for the three nontrivial full-archive ceilings.',
    r'$k^*$ is the number of reversals in a feasible solution. Candidate subsets that fail a necessary weighted capacity bound eliminate all their supersets. No larger set survives. On the other 71 tasks, a replayable schedule already reaches the separate-pair bound.',size=8.7)
page('COMPARABILITY','What does each method observe and optimize?')
q=[
'Reference selectors',
['Uniform','None','No','Random order','Common'],
['Old-score disagreement','Bits','No','Count unequal old grades','Common'],
['Answer disagreement','Output groups','No','Count distinct answers by pair','Common'],
['MaxDist','Bits','No','Farthest old-score vector','Common'],
'Published criteria transferred to the archived panel',
['Mean / Variance','Bits','No','Low mean or high variance','Author functions'],
[r'Consistency $\rho$ / $\tau_c$','Bits','No','Local vs. global system order','Formula / code'],
['LCMD','Bits','No','Farthest point in a heavy cluster','Linear features'],
['Tiny','Bits','No','K-means representatives','Correctness only'],
['APW-hard','Bits','No','Correlation medoids','Hard scores'],
['BestSample / Annealing','Bits','No','Preserve old system means','Author scripts'],
['MID / MIQ','Bits','No','Relevance vs. redundancy','Author package'],
['Entropy / LURE','Bits','No','Sampling by old score entropy','Proxy replaced'],
['Fisher','Bits','Yes','2PL information after calibration','Shared batch'],
'Internal controls and the registered policy',
['Width / directional controls','Bounds','Yes','Resolve remaining uncertainty','Common'],
['Forecast','Bounds, bits','Yes','Concentrate on likely reversals','Common'],
['Predicted-gain plan','Groups, bits','Yes','Plan sets by estimated gain','Common'],
('frozen',['Ours (frozen)','Groups, bits','Yes','Plan sets by half width','Common'])]
tab(['Selector family','Old input','Feedback','Selection target','Implementation'],q,
    'Information and evaluation alignment.',
    r'Feedback means that paid new grades can change subsequent purchases. All rows use the same verifier and per-task cost. APW-hard is restricted to at most 600 items. A transferred selector is evaluated under the revision protocol. Original leaderboard scores cannot be compared directly.',size=8.5,sep=3.3,stretch=1.11,align='llcll')
gap(14)
dd=read('seeds')
buckets=collections.defaultdict(list)
for x in dd:
    if x['budget']=='50':buckets[x['source'],x['method']].append(x)
rows=[]
for m in ('tiny','apw','bestsample','anneal','mrmr_mid','mrmr_miq','lure'):
    arr=[rlabel(m)]
    for g in (M,P):
        z=buckets[g,m]
        for key in ['avg_tau','native_tau','avg_mae','native_mae']:
            arr.append(rr(val(g,m,k=key),3 if 'tau' in key else 4))
    rows.append(arr)
tab(['Method']+['C $\\tau$','N $\\tau$','C MAE','N MAE']*2,rows,
    'Common (C) and selector-specific (N) score estimators at half budget.',
    r'Common adds the mean audited correction to each old score. N uses cluster weights, an unweighted selected mean, the released regression model, or LURE weights as applicable. Both use the same paid rows. Mean absolute error uses a 0--1 scale. Kendall $\tau_b$ is averaged over defined tasks and seeds only.',[('MMLU-Redux',4),('PlatinumBench',4)],size=8.6,stretch=1.09)
gap(14)
rows=[]
for g in (M,P,N,L,D19,D20,D22,D23,S1,S2,W1,W2):
    z=buckets[g,A]
    yy=agg(z)
    tau=agg(z,'tau',avg=True)
    mae=agg(z,'mae',avg=True)
    rows.append([names[g],ms(yy),ms(tau,3),rng(tau,3),ms(mae,4),rng(mae,4)])
tab(['Source','Rev.','$\\tau_b$','Run range','MAE','Run range'],rows,
    'Frozen score estimates by source, mean $\\pm$ SD and observed range.',
    r'For each seed, we average rank correlation and absolute error across tasks, but sum confirmations. The three-seed ranges are descriptive. An accurate rank estimate alone cannot authorize a reversal.',size=8.25,sep=2.8)
add(r'\vfill\end{document}')
assert page_no==9
print(page_no,tn)
(R/'ACL2027_tables.tex').write_text('\n'.join(out)+'\n')
