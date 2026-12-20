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
    size=round(size*[0,1.135,1.18,1.21,1.20,1.22,1.16,1.17][page_no],2);add(r'\begingroup\fontsize{'+str(size)+'}{'+str(round(size*1.14,2))+r'}\selectfont\setlength{\tabcolsep}{'+str(sep)+r'pt}\renewcommand{\arraystretch}{'+str(stretch)+r'}')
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


W='wanli';gg=[M,P,N,W];names[W]='WANLI'
def combine(s):return local(s)+local(s+'_external')
runs=combine('routes')+local('routes_heavy')+local('routes_apw')
cross=combine('cross')+local('cross_heavy')
index=collections.defaultdict(list)
for r in runs:index[r['source'],r['method'],int(r['budget'])].append(r)
def valcell(v,d=1):
    return (None,'---') if not v else (st.mean(v),ms(v,d))
def get(g,m=A,p=50,k='yes',d=1):
    return valcell(agg(index[g,m,p],k),d)
def mean(g,m=A,p=50,k='yes'):
    return rr(get(g,m,p,k)[0],2)
def tex(x):return x.replace('_',r'\_')
methods.update(vma='VMA (ML 24)',sqrt_vma='Root disagreement',qbc_entropy='QBC entropy',qbc_margin='QBC margin',sawade='Sawade transfer',amc='AMC transfer',
 selector_fixed=r'Selector, $\epsilon=.46$ (AISTATS 25)',tiny_irt_d2='Tiny IRT, 2D (MAP)',tiny_irt_d5='Tiny IRT, 5D (MAP)',pack_unanimous='One flag',pack_bits='Scores only',proxy_nll='Proxy NLL',proxy_pe='Predictive entropy',proxy_ce='Multi-system CE',apw_logit='APW, logit',apw_prob='APW, probability')
labels.update(qbc_entropy='Vote and model-selection rules, applied to answer groups',pack_bits='Our planner and verifier with reduced archives')
lst='uniform old_bits answers maxdist avg var rho tau_c lcmd tiny tiny_irt_d2 tiny_irt_d5 apw bestsample anneal mrmr_mid mrmr_miq lure fisher qbc_entropy qbc_margin vma sqrt_vma sawade amc selector_fixed active_width candidate no_direction focus_forecast pack pack_bits pack_unanimous pack_width'.split()
def pct(a,b):return rr(100*a/b,1)+r'\%' if b else '---'
page('SAME COST','What can a shared half-budget review establish?')
entries=[(m,[get(g,m,50,k,1) for g in gg[:3] for k in ('yes','decided')]) for m in lst]
tab(['Selection rule']+['Pos. '+r'\up','All '+r'\up']*3,rank_rows(entries,[True]*6),
'Positive certificates and total decisions at 50\\% cost.',
r'Entries are sums over tasks, then means $\pm$ sample SD over three tie seeds. Pos.\ counts verified reversals, All includes definitive exclusions. Both ranking gaps must exceed one percentage point. Bold and underline denote the top two distinct means within a column. A tie at zero has no special meaning.',
[('MMLU-Redux (94 / 4,360)',2),('Platinum (104 / 2,389)',2),('ChaosNLI (2 / 23)',2)],size=8.55,stretch=1.07,sep=2.1)
txt(r'\textbf{Reading the comparison.} Every fully supported rule uses the same post-query test and pays once per row for all systems. A rule need not use every public field. Scores only and One flag restrict both selection and verification. APW-hard includes the three larger NLI panels. Dashes mark missing coverage. The selector assumes a single correct class, which the open-answer suite does not guarantee.')
txt(r'\textbf{Trade-off.} The frozen planner leads on Platinum positives. The predicted-gain variant finds one more MMLU reversal. Several simple rules settle more total comparisons. Results describe transfers to this protocol, with no claim of matching a published leaderboard.')
page('IDENTIFICATION','When the information in the archive changes the answer')
g3=gg[:3]
cost=local('individual_cost')
zname=dict(bits='Scores',unanimous='One flag',full='Equality')
opt={'bits':read('integer_proof'),'unanimous':local('onecap'),'full':read('full_proof',R.parent/'foldbench-20261213-tables')}
body=[]
for g in g3:
    body.append(names[g])
    for z,m in zip(zname,['pack_bits','pack_unanimous',A]):
        co=at(cost,source=g,view=z,flip=1);rows=cut(opt[z],g)
        achieved=get(g,m)[0]
        cap=total(rows,'certified' if z=='full' else 'feasible')
        body.append(('frozen' if z=='full' else '',[zname[z],len(co),rr(st.median(int(r['earliest']) for r in co),1),
            sum(2*int(r['earliest'])<=int(r['n'])+1 for r in co),cap,get(g,m,50,'yes',2)[1],pct(achieved,cap)]))
tab(['Public archive','True','Median cost','Separate','Shared','Achieved','Of shared'],body,
'Single-pair feasibility and the exact shared-list ceiling.',
r'The median counts rows on the best possible list for each positive pair. Separate lets each pair choose its own half. Shared requires one common half per task. Both assume hindsight. Integer witnesses and subset exclusions verify the shared optima. The online method observes only purchased rows.',size=9.45,stretch=1.05)
gap(12)
body=[]
for method,z in [('pack_bits','bits'),('pack_unanimous','unanimous'),(A,'full')]:
    row=[zname[z]]+[ms(agg(at(cross,source=g,budget=50,method=method,verifier=t)),2) for g in [M,P] for t in zname]
    body.append(('frozen' if method==A else '',row))
tab(['Planner']+list(zname.values())*2,body,'Replay the identical paid rows under three verifiers.',
r'Columns show positive certificates. Off-diagonal entries isolate information flow and may require a richer planner than the verifier can afford. A richer verifier cannot lose on fixed rows. Reoptimizing the rows can change that ordering.',[('MMLU-Redux',3),('PlatinumBench',3)],size=9,stretch=1.15)
gap(12)
ci=local('intervals')
body=[]
for g in [M,P]:
    body.append(names[g])
    for alt in ['pack_bits','qbc_margin' if g==M else 'qbc_entropy','answers','focus_forecast','upgrade','replan']:
        v=at(ci,source=g,budget=50,metric='yes',base=alt)[0]
        body.append([{'upgrade':'Verifier alone','replan':'Replan after upgrade'}.get(alt,rlabel(alt)),sign(float(v['change'])),sign(float(v['micro'])),span(v['left'],v['right']),sign(float(v['macro'])),' / '.join(v[k] for k in ('wins','ties','losses'))])
tab(['Contrast','Count','Micro pp','Paired 95\\% CI','Macro pp','W / T / L'],body,'How concentrated are the gains?',
r'First four rows per family subtract the named control from the frozen method. Last two decompose the gain over scores. Resample tasks 5,000 times after averaging seeds. Macro and wins condition on nonzero positives. Intervals are descriptive and unadjusted for multiple comparisons.',size=9.1,stretch=1.04)
txt(r'\textbf{A concrete limit.} On Platinum-DROP the 405B model originally trails its 70B counterpart by 25 of 250 rows, then leads by 5 of 209 retained rows. Its best possible scores-only proof needs 174 reviews. Equality lowers that minimum to 56. The online list proves the reversal with 125 reviews.')
page('STORAGE','How many bits must an evaluator keep?')
size=combine('size');cov=combine('coverage');caps=combine('caps')
body=[]
for g in gg:
    z=cut(size,g)
    getsize=lambda key:total(z,key)
    body.append([names[g],nfmt(getsize('rows')),nfmt(getsize('flags')),rr(getsize('flags')/getsize('rows'),3),
        *[nfmt(getsize(key)) for key in ['bytes_flat','bytes_zlib','bytes_card','bytes_packet']],pct(getsize('bytes_flat')-getsize('bytes_packet'),getsize('bytes_flat'))])
tab(['Suite','Rows','Flags','Bits/row','Flat','zlib','By count','Packet','Saved'],body,'A much smaller public record can recover the exact equality partition.',
r'First three numbers describe the one-flag design. The last five concern lossless coding and use bytes, rounded up per task. Flat ranks each partition under the public answer limit. By count transmits the number of groups, then a restricted-growth rank. Packet pays two mode bits per nonempty task. Saved is relative to Flat. zlib uses canonical one-byte group labels. All decoded equalities were checked.',size=9.4,stretch=1.2,sep=3)
gap(15)
body=[]
for code,display in [('pair','Closest pair'),('triple','Up to three systems'),('eligible','Eligible endpoints'),('unanimous','Whole block'),('full','Complete equality')]:
    row=[display]
    for g in gg:
        d=at(cov,source=g,method=code);z=at(caps,source=g,method=code)
        row += [pct(total(d,'recovered'),total(d,'possible')),rr(st.mean(agg(z,'decided' if g==W else 'yes')),2)]
    body.append(('frozen' if code=='unanimous' else '',row))
tab(['Flag target']+['Edges','Pos.']*3+['Edges','All'],body,'Which subgroup should a single bit describe?',
r'Edges are the fraction of recoverable same-answer pairs beyond old scores, counted across rows. First four designs share the same bit count. Each method replans and verifies at 50\\% paid cost. Complete equality has a higher storage allowance. WANLI has no positives on its full board.'.replace('50\\\\%','50\\%'),[(names[g],2) for g in gg],size=9.2,stretch=1.12,sep=2.8)
gap(14)
body=[]
for q in [25,50,75]:
    body.append(str(q)+r'\% of original fixed-width payload, with a floor of one flag per ambiguous block')
    for tag,desc in [('index','File order'),('shuffle','Fixed random order'),('edges','Eligible edges per bit'),('weighted','Margin-weighted edges per bit')]:
        x=[desc]
        for g in [M,P]:
            sub=at(cov,source=g,method=tag+str(q));z=at(caps,source=g,method=tag+str(q))
            x+=[nfmt(total(sub,'used')),pct(total(sub,'recovered'),total(sub,'possible')),ms(agg(z),2)]
        body.append(('soft' if tag=='edges' else '',x))
tab(['Allocation']+['Bits','Edges','Pos.']*2,body,'What to transmit after the first flag.',
r'Each non-unanimous block can receive a conditional rank that omits the all-equal case. The decoder can reconstruct the order from public information. Extra edge coverage need not yield extra positive certificates. The random order has a fixed archive seed and three query seeds.',[('MMLU-Redux',3),('PlatinumBench',3)],size=9,stretch=1.1,sep=2.5)
txt(r'\textbf{Scope.} Only the extra message sent to the auditor is counted. An authorized custodian still retains the submissions and computes new grades when a row is purchased. Neither the original submissions nor privacy guarantees can be recovered from these byte counts.')

page('EXTERNAL CHECKS','What transfers to previously unused questions?')
body=[]
for g,label in [(W,'All WANLI'),('wanli-0','Entailment'),('wanli-1','Neutral'),('wanli-2','Contradiction')]:
    r=index[g,A,50][0]
    row=[label,nfmt(r['n']),r['paid'],r['flips'],r['eligible']]
    for m in ['pack_bits','pack_unanimous',A]:
        row+=[mean(g,m),mean(g,m,50,'decided')]
    body.append(('frozen' if g==W else '',row))
tab(['Original target','Rows','Paid','True','Pairs']+['Pos.','All']*3,body,'New WANLI inference, with every prespecified stratum retained.',
r'Five frozen NLI systems, 4,835 unique fixed inputs, 165 text changes excluded. The shift from intended generation label to human gold simulates a grading change. The full board has no true reversal. The three strata reuse its rows and are descriptive.',[('Panel',4),('Scores',2),('One flag',2),('Equality',2)],size=9,stretch=1.16,sep=2.7)
gap(14)
body=[]
for m in ['uniform','old_bits','answers','var','bestsample','anneal','mrmr_mid','mrmr_miq','tiny_irt_d2','apw','apw_prob','apw_logit','proxy_ce','qbc_margin','vma','selector_fixed','pack_bits','pack_unanimous',A]:
    vals=[get(W,m,p,'decided',2) for p in [20,50,75,90]]
    vals+=[valcell([100*v for v in agg(index[W,m,50],'mae',avg=True)],2)]
    body.append((m,vals))
tab(['Selection rule','20\\%','50\\%','75\\%','90\\%','MAE (pp)'],rank_rows(body,[True]*4+[False],False),
'Definitive exclusions among eight eligible WANLI directions.',
r'MAE uses the same difference estimator at half budget. Many policies tie on exclusions. The old-score disagreement rule in this table still receives the full verifier. The Scores only ablation withholds equality from both stages.',size=9.3,stretch=1.03)
gap(14)
logic=read('summary',R/'logic')
body=[]
for b in ['folio','malls','folio-fixed','malls-fixed','folio-resolved']:
    rr0=at(logic,board=b,budget=50)
    r=rr0[0]
    body.append([b.upper().replace('-',' '),r['n'],r['eligible'],r['flips']]+[int(float(at(logic,board=b,budget=q,archive=z)[0]['decided_mean'])) for q in [50,75] for z in zname])
tab(['Logic set','Rows','Pairs','True']+list(zname.values())*2,body,'Independent reference corrections for three frozen formalization systems.',
r'FOLIO has no eligible pair on the original roster. MALLS retains 49 of 100 rows. Fixed restricts the panel to retained rows before comparing old scores. Resolved omits one FOLIO solver ambiguity. These sensitivity views overlap.',[('Panel',3),('Decisions at 50\\%',3),('Decisions at 75\\%',3)],size=8.8,stretch=1.12)
txt(r'\textbf{Boundary of the transfer claim.} The primary external boards test exclusion and the cost of getting a decision. They cannot measure recall on reversals. A positive-case test still requires an independent board with meaningful old leads and actual reversals.')
page('TARGET MISMATCH','Score prediction and proof can favor different rows')
pred=local('predictor_summary')
body=[]
for planner in ['uniform',A]:
    body.append('Uniform random review' if planner=='uniform' else 'Frozen certificate planner')
    for key,desc in [('sample_mean','Sample mean'),('rsl','Random-Sampling-Learn'),('rsl_drop_self','RSL, remove target'),('aipw','AIPW'),('aipw_drop_self','AIPW, remove target'),('common','Difference estimator')]:
        row=[desc]
        for g in gg:
            r=at(pred,source=g,planner=planner,method=key,budget=50)[0]
            row+=[ms([100*float(r['mae_s'+str(i)]) for i in range(3)],2)]
        body.append(('soft' if key=='aipw' else '',row))
tab(['Estimator']+[names[g] for g in gg],body,'Mean absolute error in percentage points at 50\\% cost.',
r'Each estimator reuses the identical paid rows within each group. The random rows yield 0 / 0 / 0 positive certificates on the first three suites. The frozen rows yield 82 / 43 / 2. RSL and AIPW follow Zhang et al. (NeurIPS 2025) in a same-model, changed-scoring transfer. Adaptive sampling changes the statistical interpretation of AIPW.',size=9.1,stretch=1.1,sep=2.8)
gap(15)
body=[]
for m in ['apw_prob','apw_logit','proxy_pe','proxy_nll','proxy_ce','tiny_irt_d2','tiny_irt_d5','answers',A]:
    row=[rlabel(m)]
    for p in [50,90]:
        z=index[N,m,p]
        nm=agg(z,'native_mae',avg=True)
        row+=[mean(N,m,p),mean(N,m,p,'decided'),rr(100*st.mean(nm),3) if nm else '---',rr(100*st.mean(agg(z,'mae',avg=True)),3)]
    body.append(('frozen' if m==A else '',row))
tab(['Rule']+['Pos.','All','Native','Common']*2,body,'Probability-aware rules on the three ChaosNLI tasks.',
r'Native and common columns show MAE in points. APW uses raw probabilities in the release and logit correlations in the paper. The proxy is fixed to Mobile. For the two-way task, two entailment probabilities are renormalized. A dash denotes no native estimator.',[('50\\% cost',4),('90\\% cost',4)],size=9.25,stretch=1.09)
gap(14)
body=[]
for g in gg:
    z=at(local('tiny_summary'),source=g,budget=50,method='tiny_irt_d2')[0]
    body.append([names[g],z['paid'],rr(float(z['avg_pad_total']),1),rr(float(z['positive_weights']),1),rr(float(z['yes_before_fill'])),rr(float(z['yes']))])
tab(['Suite','Paid','Fillers','Positive weight','Before fill','After fill'],body,'Why high-budget anchor selection can degenerate.',
r'Correctness vectors repeat when the historical roster is small. IRT parameters use a local Gaussian MAP fit. Repeated representatives are merged, then unused budget is filled by the public tie order. Only anchors with positive weight affect the native estimate. All purchased rows count toward proof.',size=9.3,stretch=1.15)
txt(r'\textbf{Reporting rule.} Reweighting scores cannot turn an unresolved interval into a guaranteed comparison. Likewise, a short certificate does not imply an accurate estimate of every system score.')
page('COST AND TRANSFER','How early can the review stop?')
times=combine('times')
body=[]
for g in gg:
    body.append(names[g])
    for z in zname:
        q=at(times,source=g,planner=z,verifier=z)
        row=[zname[z],int(agg(q,'n')[0]),ms(agg(q,'to90'),1),ms(agg(q,'to100'),1)]
        plus=agg(q,'flips')[0]
        row+=[rr(st.mean(agg(q,'plus_sum'))/plus) if plus else '---']
        body.append(('frozen' if z=='full' else '',row))
tab(['Archive','Rows','90\\% decided','100\\% decided','Per positive'],body,
'First paid prefix that resolves the required share of pairs.',
r'Each planner is told the cap is the entire task. Stop at the first sufficient prefix. Sum costs over tasks before computing seed variation. Per positive averages the prefix for a true reversal across positive pairs. It is descriptive, since a reviewer cannot observe all true positives in advance.',size=9.05,stretch=1.03)
gap(10)
fin=local('finite_more_runs')
methods.update(id_active='File order',random_active='Random',diversity='Disagreement',sqrt_disagreement='Root disagreement',width='Interval width',product='Product',selector_vote='Selector, vote-tuned')
body=[]
for m in list(local('finite_more_summary')[0])[2:]:
    body.append((m,[valcell([float(r['paid']) for r in at(fin,board=b,method=m)],1) for b in ['sem16-en','sem17-en','sem17-ar','sem17-en-aligned']]))
tab(['Selection rule','2016 EN','2017 EN','2017 AR','2017 EN aligned'],rank_rows(body,[False]*4,False,'product'),
'Finite-grade transfer, paid rows to resolve all comparisons.',
r'The 2017 English views overlap. The three remaining tasks need 1, 1 and 0 rows under every policy. Vote-tuned Selector uses only public pseudo-labels. Two-model entropy ties are resolved by a common order. Lower is better.',size=8.5,stretch=1.01)
gap(10)
body=[]
s=read('summary')
for m,desc in [('diversity_unigram','Unigram Dice'),('diversity_lm_int8','MiniLM, ARM INT8'),('var','Variance'),(A,'Frozen planner')]:
    row=[desc]
    for p in [50,75,90]:
        if m.startswith('diversity'):
            d=at(sum([local(('extras-' if m=='diversity_unigram' else 'diversity-')+g) for g in [W1,W2]],[]),budget=p)
            row+=[rr(st.mean(agg(d,k))) for k in ['yes','decided']]
        else:
            row+=[rr(sum(float(at(s,source=g,budget=p,method=m)[0][k]) for g in [W1,W2])) for k in ['yes','decided']]
    body.append(('frozen' if m==A else '',row))
tab(['WMT23 rule']+['Pos.','All']*3,body,'Changed translation grading, 10 positives among 153 directions.',
r'Two language pairs. Human scores can differ for identical text, so this panel uses no equality shortcut. MiniLM uses the published model in a quantized runtime.',[('50\\%',2),('75\\%',2),('90\\%',2)],size=8.6,stretch=1.0)
page('ROBUSTNESS','What survives a stronger baseline or a missing task?')
body=[]
for g in [M,P]:
    body.append(names[g])
    for m in ['answers','qbc_entropy','qbc_margin','pack_bits','pack_unanimous','pack',A]:
        row=[rlabel(m)]+[get(g,m,p,'yes',1)[1] for p in [20,50,75,90]]
        body.append(('frozen' if m==A else '',row))
tab(['Selector','20\\%','50\\%','75\\%','90\\%'],body,'Confirmed reversals at different review budgets.',
r'Sample SD reflects seed variation, including tie-breaking. Scores only and One flag use reduced information at both stages. The main comparison was fixed at 50\\%. Other budgets test where the archive matters.'.replace('50\\\\%','50\\%'),size=9,stretch=1.07)
gap(14)
body=[]
for g in [M,P]:
    hist={r['board']:int(r['feasible']) for r in at(opt['bits'],source=g)}
    for m in ['pack_unanimous',A]:
        rows=index[g,m,50]
        delta={b:st.mean(int(r['yes']) for r in at(rows,board=b))-h for b,h in hist.items()}
        total_d=sum(delta.values())
        largest=max(delta,key=delta.get)
        label=names[g]+' / '+('flag' if m=='pack_unanimous' else 'full')
        body.append([label,rr(total_d),rr(total_d-max(delta.values())),rr(total_d-min(delta.values())),tex(largest.split('-',1)[1])])
tab(['Archive vs. score ceiling','All','Omit min','Omit max','Most influential'],body,'How many more positives than a prescient scores-only planner?',
r'Each omission removes the same task from both sides. The full archive exceeds the old ceiling on MMLU in aggregate. Omitting virology reverses that comparison. On Platinum either richer archive still exceeds the old ceiling under every single-task omission.',size=9,stretch=1.14)
gap(14)
acq=local('acquire')
body=[]
for m,title in [('uniform','Random'),('cluster_score','Score clustering'),('uncertainty','Predictive variance'),('aea_ppo','Acquisition PPO'),(A,'Frozen planner')]:
    row=[title]
    for p in [20,50,75,90]:
        x=at(acq,method=m,budget=p)
        assert len(x)==171
        row.append(ms(agg(x,'yes'),1))
    z=at(acq,method=m,budget=50)
    row+=[rr(st.mean(agg(z,'decided'))),rr(100*st.mean(agg(z,'native_mae',avg=True)))]
    body.append(('frozen' if m==A else '',row))
tab(['Selection rule','20\\%','50\\%','75\\%','90\\%','All','NP MAE'],body,'Learning to acquire rows on the historical MMLU matrix.',
r'A small neural process (NP) and a PPO policy were trained using historical scores only. One action purchases all systems on a row. NP MAE averages absolute system-score error in percentage points. Every row of this table uses the same neural estimator and the full verifier. This is an adaptation of Li et al. (ICML 2025).',[('Positives, 94 total',4),('Half budget',2)],size=8.75,stretch=1.12,sep=2.7)
txt(r'\textbf{Source of uncertainty.} The model roster and item pool are shared across grading versions. The train/test distinction in this comparison is the scoring version. There is no independent question split in this panel. Random acquisition and clustering are paired controls, already present on page 1.')
txt(r'\textbf{Interpretation.} The archive affects what is logically identifiable. A scheduling rule affects how quickly this information is used. The score predictor is evaluated separately. Neither the hindsight ceiling nor the most favorable post hoc choice of scheduler is an online result.')
add(r'\end{document}')
(R/'ACL2027_depth.tex').write_text('\n'.join(out)+'\n')
print(page_no,tn)
