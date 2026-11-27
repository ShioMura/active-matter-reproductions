"""Recompute results from original f4 series and prospective per-seed integer sums."""
import json
import csv
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from experiment import JOBS, LOOKS, dirname, stats, test

OUT=Path("results")
EPS=.0001
def retrospective():
    df=pd.read_csv("original_f4.csv").set_index("time")
    assert len(df)==1001 and np.all(np.diff(df.index)==10)
    means=df.iloc[:-1].rolling(250,min_periods=250).mean().dropna()
    means.index+=10
    rows=[]
    for end,r in means.iterrows():
        a=r.filter(like="random_").values;b=r.filter(like="rectangle_").values
        rows.append(dict(start=end-2500,end=end,**test(a,b,.1)))
    table=pd.DataFrame(rows)
    table.to_csv(OUT/"old_sliding_windows.csv",index=False)
    return table

def one_row(end,results):
    primary,other=stats(end,dict(LOOKS)[end])
    for name,vals in [("primary",primary),("fixed_2500",other)]:
        for k,v in vals.items():
            assert abs(v-results[name][k])<1e-14
    lower,upper=primary["lower"],primary["upper"]
    return dict(T=end,random_mean=primary["random_mean"],rectangle_mean=primary["rectangle_mean"],
                difference=primary["diff"],lower=lower,upper=upper,
                point_below=abs(primary["diff"])<EPS,passes=lower>-EPS and upper<EPS,
                nominal=1-results["alpha"],fixed_diff=other["diff"],
                fixed_lower=other["lower"],fixed_upper=other["upper"],
                total_cpu_s=results["total_cpu_s"],stage_wall_s=results["stage_wall_s"])

def charts(tab,old):
    with PdfPages(OUT/"06_f4_precision.pdf") as pdf:
        fig,axes=plt.subplots(2,1,figsize=(10,8),sharex=True)
        x=np.arange(len(tab))
        for ax,key,lo,hi,title in [(axes[0],"difference","lower","upper","Growing averaging window [7500, T) | adjusted intervals"),
            (axes[1],"fixed_diff","fixed_lower","fixed_upper","Final 2500 time units [T − 2500, T) | descriptive 90% intervals")]:
            v=tab[key].values/EPS
            ax.axhspan(-1,1,color="#d4efdf",label="Equivalence band")
            ax.axhline(0,ls="--",color=".45",lw=.7)
            ax.errorbar(x,v,yerr=[v-tab[lo].values/EPS,tab[hi].values/EPS-v],fmt="o",color="#245278",capsize=5)
            ax.set_ylabel("Difference / 0.0001")
            ax.set_title(title,loc="left",fontsize=12)
            ax.grid(axis="y",alpha=.15)
            ax.set_yscale("symlog",linthresh=2)
        axes[1].set_xlabel("Simulation time T")
        axes[1].set_xticks(x,[f"{v:,}" for v in tab["T"]])
        axes[0].legend(loc="best",frameon=False)
        fig.suptitle("Precision of the initial-condition contrast in f4 | 48 trajectories per start")
        fig.tight_layout();pdf.savefig(fig);plt.close(fig)
        fig,ax=plt.subplots(figsize=(10,5))
        ax.fill_between(old.end,old.lower/EPS,old.upper/EPS,color="#c5dbe9",label="Pointwise 90% interval")
        ax.plot(old.end,old["diff"]/EPS,color="#245278",label="Observed difference")
        ax.axhspan(-1,1,color="#deaa45",alpha=.6,label="±0.0001 tolerance")
        cross=old.loc[old["diff"].abs()<EPS].iloc[0]
        ax.plot(cross.end,cross["diff"]/EPS,"o",color="#8d382b")
        ax.annotate(f"First observed crossing: {int(cross.end)}",(cross.end,cross["diff"]/EPS),xytext=(18,-30),textcoords="offset points")
        ax.legend(frameon=False);ax.grid(axis="y",alpha=.15)
        ax.set_ylabel("Random minus rectangle / 0.0001");ax.set_xlabel("End of moving 2500-unit window")
        ax.set_title("Original 8 + 8 trajectories | exploratory crossing only")
        fig.tight_layout();pdf.savefig(fig);plt.close(fig)

def main():
    looks=json.loads(Path("looks.json").read_text())
    out=pd.DataFrame([one_row(row["end"],row) for row in looks])
    out["cumulative_wall_s"]=out.stage_wall_s.cumsum()
    out.to_csv(OUT/"precision.csv",index=False)
    old=retrospective()
    old_hit=old.loc[old["diff"].abs()<EPS].iloc[0]
    old_pass=old.loc[(old.lower>-EPS)&(old.upper<EPS)]
    per_seed=[]
    for group,seed in JOBS:
        d=dirname(group,seed)
        for stage,_ in LOOKS:
            p=d/f"block_{stage}.csv"
            if not p.exists():continue
            for r in pd.read_csv(p).itertuples():
                per_seed.append((group,seed,r.start,r.stop,r.n_samples,r.sum_fully_surrounded,
                                 r.sum_fully_surrounded/(2000*r.n_samples)))
    pd.DataFrame(per_seed,columns=["group","seed","start","stop","n","sum_surrounded","mean_f4"]).to_csv(OUT/"per_seed_blocks.csv",index=False)
    charts(out,old)
    txt=(
        "Same physical model and f4 as experiment 05. 48 independent new seeds per initial condition.\n"
        "Primary outcome: precision of random minus rectangular start, averaged over [7500,T).\n"
        "The interval must lie strictly within (-0.0001,+0.0001). The four preplanned looks share\n"
        "a total alpha budget of 0.10. These are approximate replicate-based Welch intervals.\n"
        "Fixed-width final 2500-unit windows are descriptive, with nominal 90% intervals.\n"
        f"Old moving windows first crossed by the raw difference at T={int(old_hit.end)}, "
        f"diff={old_hit['diff']:.9f}, pointwise CI [{old_hit.lower:.9f}, {old_hit.upper:.9f}].\n"
        f"Number of old sliding windows with the entire pointwise interval inside the margin: {len(old_pass)}.\n"
        +out.to_string(index=False,float_format=lambda x:f"{x:.9f}")+"\n"
        "T is an averaging horizon, not a first equilibration time or the first crossing between scheduled looks.\n"
    )
    (OUT/"summary.txt").write_text(txt)
    print(txt)

if __name__=="__main__":main()
