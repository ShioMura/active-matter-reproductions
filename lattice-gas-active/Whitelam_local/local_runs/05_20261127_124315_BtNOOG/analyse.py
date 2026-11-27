"""Validate all saved snapshots independently and apply the frozen v1 window tests."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import t

ROOT=Path(__file__).resolve().parent
H=[f"h{k}" for k in range(26)]
COLS=["f4","X",*[f"F{k}" for k in range(25)]]
GROUPS=["random","rectangle"]
WINDOWS=[(5000,7500),(7500,10000)]
SNAPS=[0,100,1000,5000,10000]
N=2000
M=10000
SLAB=175.0856333

def snapshot(path):
    return np.fromfile(path,dtype=np.int8).reshape(100,100)

def validate(directory,end):
    df=pd.read_csv(directory/"trace.csv").set_index("time")
    np.testing.assert_array_equal(df.index,np.arange(0,end+1,10))
    assert (np.diff(df.events)>0).all() and df.events.iloc[0]==0
    np.testing.assert_array_equal(df[H].sum(axis=1),np.full(len(df),M))
    for file in directory.glob("t*.i8"):
        time=int(file.stem[1:])
        state=snapshot(file)
        assert np.all((state>=-1)&(state<=3))
        mask=state>=0
        assert mask.sum()==N
        surrounded=mask.copy()
        for axis in [0,1]:
            for delta in [-1,1]:
                surrounded &= np.roll(mask,delta,axis)
        f4=surrounded.sum()/N
        fft=np.fft.fft2(mask-0.2)
        modes=fft[[0,0,1,-1],[1,-1,0,0]]
        slow=np.mean(abs(modes)**2)/M
        k=sum(np.roll(mask,(a,b),(0,1)).astype(int) for a in range(5) for b in range(5))
        row=df.loc[time]
        np.testing.assert_allclose(row[["f4","S_low","X"]],[f4,slow,slow/SLAB],atol=1e-11)
        np.testing.assert_array_equal(row[H],np.bincount(k.ravel(),minlength=26))
    return df

def ci(a,b=None):
    if b is None:
        delta=a.mean(axis=0)
        se=a.std(axis=0,ddof=1)/np.sqrt(len(a))
        dof=np.full_like(se,len(a)-1.)
    else:
        delta=a.mean(axis=0)-b.mean(axis=0)
        va=a.var(axis=0,ddof=1)/len(a)
        vb=b.var(axis=0,ddof=1)/len(b)
        se=np.sqrt(va+vb)
        den=va**2/(len(a)-1)+vb**2/(len(b)-1)
        dof=np.divide((va+vb)**2,den,out=np.full_like(se,np.inf),where=den>0)
    half=t.ppf(.95,dof)*se
    return delta,delta-half,delta+half

def main():
    out=ROOT/"results"
    out.mkdir(exist_ok=True)
    data={g:[] for g in GROUPS}
    summaries=[]
    timings=[]
    for kind,end in [("pilot",100),("production",10000)]:
        for d in sorted((ROOT/kind).iterdir()):
            df=validate(d,end)
            group=d.name.split("_")[0]
            timing=np.loadtxt(d/"timing.txt",ndmin=2)
            timings.append(dict(kind=kind,run=d.name,events=int(timing[-1,1]),
                                cpu_seconds=timing[:,2].sum(),wall_seconds=timing[:,3].sum()))
            if kind=="pilot":continue
            df[[f"F{k}" for k in range(25)]]=df[H[:-1]].cumsum(axis=1).to_numpy()/M
            data[group].append((d,df))
            for w,(a,b) in enumerate(WINDOWS,1):
                mean=df.loc[(df.index>=a)&(df.index<b),COLS].mean()
                summaries.append(dict(group=group,seed=d.name.split("_")[1],window=w,**mean.to_dict()))
    timing=pd.DataFrame(timings)
    timing.to_csv(out/"cost.csv",index=False)
    win=pd.DataFrame(summaries)
    win.to_csv(out/"trajectory_window_means.csv",index=False)
    def get(g,w):
        return win.loc[(win.group==g)&(win.window==w),COLS].to_numpy()
    estimates={}
    for g in GROUPS:
        estimates[f"{g}: W2-W1"]=ci(get(g,2)-get(g,1))
    for w in (1,2):
        estimates[f"W{w}: random-rectangle"]=ci(get("random",w),get("rectangle",w))
    stats=[]
    for contrast,(est,lo,hi) in estimates.items():
        for name,m,l,h in zip(COLS,est,lo,hi):
            status="within" if l>=-.05 and h<=.05 else ("outside" if l>.05 or h<-.05 else "unresolved")
            stats.append(dict(contrast=contrast,observable=name,estimate=m,lower90=l,upper90=h,status=status))
    stats=pd.DataFrame(stats)
    stats.to_csv(out/"equivalence.csv",index=False)
    colors=dict(random="#146194",rectangle="#a94811")
    with PdfPages(out/"05_Whitelam_results.pdf") as pdf:
        fig,ax=plt.subplots(figsize=(11,7))
        ax.imshow(plt.imread(ROOT/"reference"/"Whitelam_MIPS_working_point.png"));ax.set_axis_off()
        fig.subplots_adjust(left=.02,right=.98,top=.99,bottom=.11)
        fig.text(.05,.065,"Literature reference. All subsequent panels use the 100 × 100 trajectories from this run.",fontsize=12)
        pdf.savefig(fig);plt.close(fig)
        fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True)
        for ax,col,label in zip(axes,["f4","X"],["Fully surrounded fraction, f4","Normalized low-wave-number power, X"]):
            for g in GROUPS:
                values=np.stack([df[col].values for _,df in data[g]])
                times=data[g][0][1].index
                for v in values:ax.plot(times,v,color=colors[g],lw=.45,alpha=.22)
                ax.plot(times,values.mean(axis=0),color=colors[g],lw=1.4,label=g)
            ax.axvspan(5000,7500,color=".85",alpha=.3)
            ax.axvspan(7500,10000,color=".75",alpha=.3)
            ax.set_ylabel(label)
            ax.grid(alpha=.15)
        axes[0].legend(frameon=False,ncol=2)
        axes[1].set_xlabel("Physical time")
        fig.suptitle("Whitelam model at Pe = 120 and density 0.20 | 8 independent paths per start")
        fig.tight_layout();pdf.savefig(fig);plt.close(fig)
        fig,axs=plt.subplots(2,5,figsize=(11,5))
        for i,g in enumerate(GROUPS):
            for j,stamp in enumerate(SNAPS):
                ax=axs[i,j]
                ax.imshow(snapshot(data[g][0][0]/f"t{stamp}.i8")>=0,cmap="Greys",vmin=0,vmax=1,interpolation="nearest")
                ax.set_xticks([]);ax.set_yticks([])
                if j==0:ax.set_ylabel(g)
                if i==0:ax.set_title(f"t = {stamp}")
        fig.suptitle("Prespecified first trajectory per initial condition")
        fig.tight_layout();pdf.savefig(fig);plt.close(fig)
        fig,axs=plt.subplots(4,4,figsize=(9,9))
        for ax,(d,_) in zip(axs.flat,[*data["random"],*data["rectangle"]]):
            ax.imshow(snapshot(d/"t10000.i8")>=0,cmap="Greys",vmin=0,vmax=1,interpolation="nearest")
            ax.set_title(d.name,fontsize=8);ax.set_axis_off()
        fig.suptitle("All final snapshots at t = 10000")
        fig.tight_layout();pdf.savefig(fig);fig.savefig(out/"final_grid.png",dpi=110);plt.close(fig)
        fig,axs=plt.subplots(1,2,figsize=(10,4),sharey=True)
        for ax,(a,b) in zip(axs,WINDOWS):
            for g in GROUPS:
                per=np.array([df.loc[(df.index>=a)&(df.index<b),H].mean()/M for _,df in data[g]])
                for y in per:ax.plot(np.arange(26)/25,y,color=colors[g],lw=.45,alpha=.25)
                ax.plot(np.arange(26)/25,per.mean(axis=0),color=colors[g],label=g)
            ax.set_xlabel("Local density (5 × 5 window)");ax.set_title(f"{a} ≤ t < {b}")
        axs[0].set_ylabel("Probability mass");axs[1].legend(frameon=False)
        fig.suptitle("Local density distributions");fig.tight_layout();pdf.savefig(fig);plt.close(fig)
        fig,axs=plt.subplots(2,2,figsize=(10,7),sharex=True)
        for ax,(c,(est,lo,hi)) in zip(axs.flat,estimates.items()):
            x=np.arange(len(COLS));ax.axhspan(-.05,.05,color="#def0e3");ax.axhline(0,color=".5",lw=.7)
            ax.errorbar(x,est,yerr=[est-lo,hi-est],fmt=".",ms=4,lw=.8,color="#283c56")
            ax.set_title(c);ax.set_xticks([0,1,6,11,16,21,26],["f4","X","F4","F9","F14","F19","F24"],rotation=45)
        fig.suptitle("90% intervals and prespecified ±0.05 equivalence band")
        fig.tight_layout();pdf.savefig(fig);plt.close(fig)
        fig,axs=plt.subplots(1,2,figsize=(10,5))
        for ax,col in zip(axs,["f4","X"]):
            for j,g in enumerate(GROUPS):
                one=win[win.group==g].pivot(index="seed",columns="window",values=col)
                for _,row in one.iterrows():
                    ax.plot([j*3,j*3+1],[row[1],row[2]],"o-",color=colors[g],alpha=.55,ms=3,lw=1)
            ax.set_xticks([0,1,3,4],["Random W1","Random W2","Rectangle W1","Rectangle W2"],rotation=25)
            ax.set_ylabel(col);ax.grid(axis="y",alpha=.2)
        fig.suptitle("Late-window means paired within each trajectory")
        fig.tight_layout();pdf.savefig(fig);plt.close(fig)
    print(stats.groupby(["contrast","status"]).size().to_string())
    print(stats[stats.observable.isin(["f4","X"])].to_string(index=False))
    print(win.groupby(["group","window"])[["f4","X"]].mean().to_string())
    print(timing.groupby("kind")[["events","cpu_seconds","wall_seconds"]].sum().to_string())
if __name__=="__main__":main()
