"""Plot candidate acceptance and the distribution of visible clutter on accepted parents."""
import argparse,csv,gzip
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main(root):
    with gzip.open(root/"candidate_rows.csv.gz","rt") as f:rows=list(csv.DictReader(f))
    fig,axes=plt.subplots(1,2,figsize=(8,3.6),layout="constrained")
    for version,label,color in [("v1","v1","#536473"),("old_v2","Earlier v2","#ba6336"),("fixed","Repaired v2","#14756b")]:
        selected=[r for r in rows if r["version"]==version]
        counts=sorted({int(r["requested"]) for r in selected})
        rates=[np.mean([int(r["accepted"]) for r in selected if int(r["requested"])==c]) for c in counts]
        axes[0].plot(counts,100*np.array(rates),"o-",c=color,label=label,ms=4)
        visible=sorted(100*float(r["visible_fraction"]) for r in selected if int(r["accepted"]) and int(r["requested"])>0)
        axes[1].step([0,*visible,100],[0,*list(np.arange(1,len(visible)+1)*100/len(visible)),100],
                     where="post",color=color,label=f"{label} (n={len(visible):,})")
    axes[0].set(xlabel="Clutter objects requested",ylabel="Candidates accepted (%)",xticks=counts)
    axes[1].set(xlabel="Image covered by clutter (%)",ylabel="Cumulative share of parents (%)")
    for ax in axes:
        ax.set_ylim(-3,104);ax.legend(frameon=False,fontsize=8);ax.spines[["top","right"]].set_visible(False)
    for ext in ["pdf","png"]:fig.savefig(root/f"clutter_diagnosis.{ext}",dpi=180)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("results",type=Path);main(ap.parse_args().results)
