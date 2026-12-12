"""Recreate the four-panel transfer figure and paired source resampling diagnostics."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT/"reports/study"
FIG = ROOT/"phytoadapt/figures/study"
SP = ("arabidopsis", "maize", "rice")
COLORS = ["#246995", "#008573", "#DC713E", "#7F529A"]


def records(file, **where):
    with (REPORT/(file+".csv")).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k] == v for k, v in where.items())]


def paired(file, method, reference, metric, **where):
    rows = records(file, **where)
    by = {(r["species"], r["source"], r["method"]):float(r[metric]) for r in rows
          if r["method"] in {method,reference}}
    result = {}
    rng = np.random.default_rng(42)
    bootstrap = []
    for sp in SP:
        keys = sorted({s for species,s,m in by if species == sp})
        delta = np.array([by[sp,s,method] - by[sp,s,reference] for s in keys])
        if metric == "rmse":
            delta *= -1
        result[sp] = dict(zip(keys, delta.tolist()))
        bootstrap.append(rng.choice(delta, size=(10000, len(keys))).mean(1))
    diff = np.concatenate([list(v.values()) for v in result.values()])
    return dict(method=method, reference=reference, metric=metric, filters=where, gains=result,
                wins=int((diff > 0).sum()), mean=float(np.mean([np.mean(list(v.values())) for v in result.values()])),
                interval=np.quantile(np.mean(bootstrap,0), [.025,.975]).tolist())


def figure():
    FIG.mkdir(exist_ok=True, parents=True)
    pairs = [paired("sources","history","trees_abs","top20",panel="all"),
             paired("sources","history","uniform","top20",panel="all"),
             paired("sources","history","shrink","rmse",panel="all"),
             paired("sources","history_dna","history","top20",panel="paired")]
    for panel in ("all","within_level"):
        pairs.append(paired("replication_sources","repeat","trees_repeat","top20",panel=panel,endpoint="product"))
    (FIG/"paired.json").write_text(json.dumps(pairs, indent=2)+"\n")
    for r in pairs:
        print(r["method"],r["reference"],r["wins"],round(r["mean"],5),np.round(r["interval"],5))
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":7.5, "axes.titlesize":8.6,
                         "axes.titleweight":"bold","pdf.fonttype":42,"svg.fonttype":"none",
                         "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.65,
                         "lines.linewidth":1.25,"xtick.major.width":.65,"ytick.major.width":.65,
                         "xtick.major.size":2.5,"ytick.major.size":2.5,"legend.frameon":False})
    fig, axes = plt.subplots(2,2,figsize=(183/25.4,138/25.4))
    fig.subplots_adjust(top=.918,left=.096,right=.978,bottom=.104,hspace=.59,wspace=.34)
    a,b,c,d = axes.ravel()
    for i,(ax,title) in enumerate(zip(axes.ravel(),["Strong response retrieval","Gain over boosted trees",
                                                      "Split agreement retrieval","Training on historical studies"])):
        ax.text(-.2,1.14,"abcd"[i],transform=ax.transAxes,weight="bold",fontsize=11,va="center")
        ax.set_title(title, loc="left",pad=13)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#e4e6e8",lw=.5)
    labels = ["Arabidopsis","Maize","Rice"]
    for idx,(method,name) in enumerate([("history","StudySet"),("trees_abs","Trees"),("history_rms","RMS")]):
        rows = records("species",panel="all",method=method)
        values = [100*float(next(r["top20"] for r in rows if r["species"] == sp)) for sp in SP]
        a.bar(np.arange(3)+(idx-1)*.243, values,.225, color=COLORS[idx],label=name)
    a.set_xticks(range(3), labels)
    a.set_ylim(0,66)
    a.set_ylabel("Top 20% recall (%)")
    a.legend(ncol=3,loc="upper center",fontsize=7,handlelength=1.2,columnspacing=1)
    b.axhline(0, lw=.8, ls="--", color=".3")
    for i, sp in enumerate(SP):
        values = np.sort(list(pairs[0]["gains"][sp].values()))*100
        b.scatter(i+np.linspace(-.21,.21,len(values)),values,s=17,color=COLORS[i],zorder=4,edgecolor="white",lw=.35)
        b.plot([i-.28,i+.28],[values.mean()]*2,color="#2b3030",lw=1.35)
    b.set_xticks(range(3), labels)
    b.set_ylabel("Recall difference (pp)")
    b.margins(.1,.15)
    for i,(key,name) in enumerate([("repeat","RepeatSet"),("trees_repeat","Trees"),
                                   ("history","StudySet"),("level_only","Level only")]):
        values = [100*float(records("replication",endpoint="product",method=key,panel=p)[0]["top20"])
                  for p in ("all","expressed","within_level")]
        c.plot(range(3),values,["o-","s--","^-.","D:"][i],ms=4,color=COLORS[i],label=name)
    c.set_xticks(range(3), ["All","Expressed","Stratified"])
    c.set_ylim(28,51)
    c.set_ylabel("Top 20% recall (%)")
    c.legend(loc="upper right",fontsize=7,ncol=2,columnspacing=.85,handlelength=1.6)
    fits = json.loads((REPORT/"replication_fits.json").read_text())["fits"]
    for i, (key,name) in enumerate([("repeat","Full"),("blind_level","No level"),("level_only","Level only")]):
        traces = np.array([[t["bce"] for t in r["trace"]] for r in fits if r["mode"]==key])
        x = np.arange(1,1+traces.shape[1])*25
        d.plot(x,traces.mean(0),["-","--",":"][i],label=name,color=COLORS[i])
    d.set_xlabel("Optimization step")
    d.set_ylabel("Mean cross-entropy")
    d.legend(fontsize=7,loc="upper right")
    for name,dpi in [("study.pdf",300),("study.svg",300),("study.png",600),("preview.png",155)]:
        fig.savefig(FIG/name,dpi=dpi)
    plt.close(fig)


if __name__ == "__main__":
    figure()
