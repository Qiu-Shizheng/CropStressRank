"""Quantitative transfer audit, 183 mm, linked point estimates and source data."""
import csv
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT/"reports"/"transfer"
FIG = ROOT/"phytoadapt"/"figures"/"transfer"
INPUTS = {"pair_data":"data/response_pairs_v1/audit.json", "pairs":"runs/response_pairs_v1/evaluation.json",
          "rice":"data/rice_population_diagnostic_v1/report.json","rice_depth":"data/rice_population_diagnostic_v1/sensitivity.json",
          "saturation":"runs/saturation_frozen_v1/report.json","gate":"runs/field_gate_v1/report.json",
          "field":"runs/field_context_v1/report.json","missing":"runs/field_missing_v1/report.json"}
COLORS = ["#16678C","#C45A34","#58616A","#008774"]


def publish():
    REPORTS.mkdir(exist_ok=True,parents=True)
    for name,path in INPUTS.items():
        shutil.copyfile(ROOT/path,REPORTS/(name+".json"))


def render():
    data = {name:json.loads((REPORTS/(name+".json")).read_text()) for name in INPUTS}
    FIG.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":7.4,"axes.titlesize":8.4,"axes.titleweight":"bold",
                         "axes.linewidth":.6,"axes.spines.top":False,"axes.spines.right":False,
                         "xtick.major.width":.6,"ytick.major.width":.6,"xtick.major.size":2,"ytick.major.size":2,
                         "pdf.fonttype":42,"svg.fonttype":"none","legend.frameon":False,"legend.fontsize":6.8})
    fig,axs = plt.subplots(2,2,figsize=(183/25.4,151/25.4))
    fig.subplots_adjust(left=.092,right=.986,bottom=.086,top=.90,hspace=.67,wspace=.34)
    records = []
    def head(ax, letter, title, names, ncol=3):
        ax.text(-.21,1.19,letter,transform=ax.transAxes,fontsize=11,fontweight="bold",va="bottom")
        ax.set_title(title,loc="left",pad=26)
        handles = [Line2D([],[],ls="",marker=m,ms=4,color=color,label=label)
                   for m,color,label in zip("os^D",COLORS,names)]
        ax.legend(handles=handles,loc="lower left",bbox_to_anchor=(-.025,1.008),ncol=ncol,
                  borderaxespad=0,handletextpad=.25,columnspacing=.75,handlelength=.95)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#E4E8EB",linewidth=.5)
    def dot(ax, panel, i, group, j, series, value, unit, offset):
        ax.scatter(i+offset,value,color=COLORS[j],marker="os^D"[j],s=19,lw=0,zorder=4)
        records.append([panel,group,series,unit,value])
    a,b,c,d = axs.flat
    follow = json.loads((REPORTS/"measurement_controls.json").read_text())
    head(a,"a","Rice annotation retrieval",["Ribo-seq","Words","Scratch"])
    for i,key in enumerate(("go","rap","distant","agri")):
        for j,m in enumerate(("observed","word_logistic","scratch")):
            r = follow["scopes"][key]["scores"][m]["response"]
            dot(a,"a",i,key,j,m,100*r["recall"],"Top-fifth recall (%)",.19*(j-1))
    a.axhline(20,color="#7D8489",ls=":",lw=.9)
    a.set(xticks=range(4),xticklabels=["GO","RAP","RAP\nseparated","RAP\nagronomic"],ylabel="Recall in top fifth (%)",ylim=(0,55))
    head(b,"b","Rice replicate agreement",["All genes","Control count ≥10","≥50"])
    for i,key in enumerate(("mild_drought","moderate_drought","mild_salt","moderate_salt")):
        for j,level in enumerate(("0","10","50")):
            scores = [v[level]["pearson"][key] for v in data["rice_depth"]["correlations"].values()]
            med = np.median(scores[:14])
            dot(b,"b",i,key,j,level,med,"Median Pearson r",.19*(j-1))
    b.axhline(0,color="#7D8489",lw=.6)
    b.set(xticks=range(4),xticklabels=["Mild\ndrought","Moderate\ndrought","Mild\nsalt","Moderate\nsalt"],
          ylabel="Median Pearson r",ylim=(-.07,.32))
    head(c,"c","Reporter design transfer",["Pretrained","Scratch","Motif"])
    for i,key in enumerate(("design_test","complete","zero_net_motif_change_overlapping=False","zero_net_motif_change_overlapping=True")):
        block = data["saturation"][key]
        for j,m in enumerate(("pretrained","scratch","motif")):
            for k,backbone in enumerate(("delta_35S","delta_pTRP1")):
                v = block.get("scores",block)[m][backbone]["r2"]
                dx = .26*(j-1) + .082*(2*k-1)
                dot(c,"c",i,key,j,m+"_"+backbone,v,"R2",dx)
                if k:
                    c.scatter(i+dx,v,color="white",edgecolor=COLORS[j],marker="os^D"[j],s=16,lw=.8,zorder=5)
    c.set(xticks=range(4),xticklabels=["Design","All edits","Count\nchanged","Count\nstable"],ylabel="Gene-weighted R²",ylim=(-.38,.94))
    c.axhline(0,color="#7D8489",lw=.6)
    head(d,"d","Sorghum third-season error",["Kernel","Linear","Local mean"])
    for i,key in enumerate(("matched","additional")):
        block = data["field" if i==0 else "missing"]["overall"]
        for j,m in enumerate(("temporal","temporal_linear","temporal_mean" if not i else "mean3")):
            dot(d,"d",i,key,j,m,block[m]["rmse"],"RMSE",.15*(j-1))
    d.set(xticks=[0,1],xticklabels=["Matched\n72 contexts","Additional\n30 contexts"],xlim=(-.48,1.48),
          ylabel="Mean RMSE (log₂(CPM + 1))",ylim=(.274,.297),yticks=[.275,.28,.285,.29,.295])
    for ext in ("pdf","svg","png"):
        fig.savefig(FIG/f"transfer.{ext}",dpi=400,metadata={"Creator":"PhytoAdaptFM"} if ext!="png" else None)
    fig.savefig(FIG/"preview.png",dpi=155)
    plt.close(fig)
    with (FIG/"source.csv").open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["panel","scope","series","metric","value"])
        writer.writerows(records)


if __name__ == "__main__":
    import sys
    if "--publish" in sys.argv:
        publish()
    render()
