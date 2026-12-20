"""Vector figures from the archived tables; no generated or interpolated measurements."""
import argparse
import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def draw(root):
    results=root/"results"
    measurements=defaultdict(list)
    with gzip.open(results/"pure-disagreement.csv.gz","rt") as f:
        for r in csv.DictReader(f):
            b=r["board"]
            group=("platinum" if b.startswith("platinum-") else
                   "subjects-filter" if b.startswith("subject-mmlu-filter-") else
                   "subjects-repair" if b.startswith("subject-mmlu-repair-") else b)
            measurements[group,r["method"]].append(100*int(r["first"])/int(r["n"]))
    joint={r["board"]:r for r in csv.DictReader((results/"joint-optima.csv").open()) if r["operation"]=="min_all"}
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
        "axes.spines.right":False,"axes.spines.left":False,"axes.labelcolor":"#292d32",
        "xtick.color":"#41474f","ytick.color":"#22272a","svg.fonttype":"none",
        "svg.hashsalt":"foldbench-rank-audit-20261205","pdf.fonttype":42})
    fig,(left,right)=plt.subplots(1,2,figsize=(11,3.9),gridspec_kw={"width_ratios":[1.5,1.]})
    fig.subplots_adjust(left=.19,right=.98,bottom=.23,top=.72,wspace=.68)
    colors={"uniform":"#7c818b","weighted_old_bits":"#c15328","weighted_text":"#53559a","width":"#007e80"}
    labels={"uniform":"Uniform","weighted_old_bits":"Old correctness disagreement",
            "weighted_text":"Answer disagreement","width":"Allowed score range"}
    markers={"uniform":"o","weighted_old_bits":"D","weighted_text":"^","width":"o"}
    groups=[("platinum","PlatinumBench (held out)"),("nq301","NQ301"),("subjects-filter","MMLU, drop flagged"),("subjects-repair","MMLU, repair keys")]
    for y,(group,label) in enumerate(groups[::-1]):
        vals={m:sum(measurements[group,m])/len(measurements[group,m]) for m in colors}
        left.plot([min(vals[m] for m in colors),max(vals[m] for m in colors)],[y,y],color="#c8cccf",lw=2,zorder=1)
        for method,offset in [("uniform",0),("width",.13),("weighted_text",0),("weighted_old_bits",-.13)]:
            left.scatter(vals[method],y+offset,s=42,marker=markers[method],color=colors[method],edgecolor="white",linewidth=.7,zorder=2)
    left.set(yticks=range(4),yticklabels=[v[1] for v in groups[::-1]],xlim=(0,100),ylim=(-.5,3.6),
             xticks=[0,25,50,75,100],xlabel="Questions reviewed at first certificate (%)")
    left.set_title("One shared order per leaderboard",loc="left",fontweight="bold",pad=15)
    handles=[Line2D([],[],linestyle="",marker=markers[m],markersize=5,color=col,label=labels[m]) for m,col in colors.items()]
    left.legend(handles=handles,loc="lower left",bbox_to_anchor=(-.03,1.18),ncol=2,frameon=False,handletextpad=.1,columnspacing=1.2,fontsize=8)
    cases=[("previous-sharegpt-helpfulness","ShareGPT"),("previous-ultrachat-helpfulness","UltraChat"),("nq301","NQ301")]
    right.axvline(1,color="#6e7278",ls="--",lw=1)
    for y,(case,label) in enumerate(cases[::-1]):
        row=joint[case];ratio=int(row["value"])/int(row["budget"])
        right.scatter(ratio,y,marker="s",s=46,color="#304d70")
        right.annotate(f'{int(row["value"])} / {int(row["budget"])}',(ratio,y),xytext=(0,10),textcoords="offset points",ha="center",fontsize=8)
    right.set_xscale("log");right.set(xlim=(.18,14),ylim=(-.5,2.5),yticks=range(3),yticklabels=[v[1] for v in cases[::-1]],
                                      xticks=[.25,.5,1,2,4,8],xticklabels=["¼","½","1","2","4","8"],
                                      xlabel="Minimum cost / available budget")
    right.set_title("One panel for all true reversals",loc="left",fontweight="bold",pad=15)
    for ax in (left,right):
        ax.grid(axis="x",color="#e7e9ea",lw=.6);ax.set_axisbelow(True);ax.tick_params(axis="y",length=0)
    fig.text(.01,.035,"Reversals: 42 on PlatinumBench, 20 on NQ301, 65 or 94 within MMLU subjects. The right panel uses each study’s review unit.",fontsize=8,color="#505860")
    folder=root/"figures";folder.mkdir(exist_ok=True)
    fig.savefig(folder/"confirmation-cost.svg",metadata={"Date":None})
    fig.savefig(folder/"confirmation-cost.pdf",metadata={"CreationDate":None,"ModDate":None});plt.close(fig)
    paired_plot(root,folder)


def paired_plot(root, folder):
    with (root/"results/paired-signal-differences.csv").open() as source:
        points=[(float(r["mmlu-filter"]),float(r["mmlu-repair"])) for r in csv.DictReader(source)]
    repeated=Counter(points)
    fig,ax=plt.subplots(figsize=(7.6,4.35))
    fig.subplots_adjust(left=.16,right=.95,top=.82,bottom=.23)
    ax.axhline(0,color="#72777b",lw=.8)
    ax.axvline(0,color="#72777b",lw=.8)
    for (x,y),count in sorted(repeated.items()):
        ax.scatter(x,y,s=35*count,color="#237c79" if x>0 and y<0 else "#737b81",
                   edgecolor="white",linewidth=.6,zorder=2,alpha=.87)
    mx=sum(x for x,y in points)/len(points);my=sum(y for x,y in points)/len(points)
    ax.scatter(mx,my,marker="*",s=150,color="#aa4822",zorder=3,edgecolor="white",linewidth=.6)
    ax.annotate(f"Mean ({mx:+.2f}, {my:+.2f})",(mx,my),xytext=(10,-15),
                textcoords="offset points",color="#8a371d")
    ax.set(xlim=(-1.5,21),ylim=(-60,15),xticks=range(0,21,5),yticks=range(-50,11,10),
           xlabel="Item removal only (percentage points of questions reviewed)",
           ylabel="Key correction allowed (percentage points)")
    ax.set_title("Answer disagreement minus old correctness disagreement",loc="left",fontweight="bold",pad=12)
    ax.grid(color="#e7e9ea",lw=.6);ax.set_axisbelow(True)
    fig.text(.16,.07,"Each point is a matched reversal. Larger dots indicate identical results across pairs.",fontsize=8)
    fig.text(.16,.03,"In teal, old correctness is cheaper for removal and answer disagreement is cheaper for key correction.",fontsize=8)
    for ext,meta in (("svg",{"Date":None}),("pdf",{"CreationDate":None,"ModDate":None})):
        fig.savefig(folder/("matched-reversals."+ext),metadata=meta)
    plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);draw(p.parse_args().root)
