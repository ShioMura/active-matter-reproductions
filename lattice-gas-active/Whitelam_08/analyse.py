"""Analyse the four fixed points and check the reused reference against 05."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from measures import validate, ci, COLS, H, GROUPS, WINDOWS, SNAPS, snapshot

POINTS = [20,40,70,120]
COLORS = {'random':'#12659c','rectangle':'#a84b18'}

def analyse(work):
    out = work/'results'
    out.mkdir(exist_ok=True)
    rows, intervals, costs = [], [], []
    paths, curves = {}, {}
    for pe in POINTS:
        for group in GROUPS:
            dirs = sorted((work/f'Pe{pe}'/'production').glob(f'{group}_*'))
            if len(dirs)!=8:
                raise ValueError(f'Expected eight {group} paths at Pe {pe}')
            paths[pe,group] = dirs
            traces = []
            for d in dirs:
                seed = int(d.name.split('_')[1])
                for time in [0,100,*range(500,10001,500)]:
                    if not (d/f't{time}.i8').is_file():
                        raise ValueError(f'Missing snapshot at {time} in {d}')
                df = validate(d,10000)
                traces.append(df[['f4','X']].to_numpy())
                cdf = df[H[:-1]].cumsum(axis=1)/10000
                cdf.columns = COLS[2:]
                obs = df[['f4','X']].join(cdf)
                end, events, cpu, wall = np.loadtxt(d/'timing.txt',ndmin=2)[-1]
                if end!=10000 or events!=df.events.iloc[-1]:
                    raise ValueError(f'Incomplete trajectory {d}')
                costs.append(dict(Pe=pe,group=group,seed=seed,events=int(events),cpu_s=cpu,wall_s=wall))
                for w,(a,b) in enumerate(WINDOWS,1):
                    values = obs.loc[(obs.index>=a)&(obs.index<b)]
                    if len(values)!=250:
                        raise ValueError('Incomplete window')
                    rows.append(dict(Pe=pe,group=group,seed=seed,window=w,**values.mean().to_dict()))
            curves[pe,group] = np.asarray(traces)
    wins = pd.DataFrame(rows)
    means = wins.groupby(['Pe','group','window'])[COLS].mean()
    for pe in POINTS:
        def get(group,w):
            return wins.loc[(wins.Pe == pe) & (wins.group == group) & (wins.window == w)].sort_values('seed')[COLS].to_numpy()
        estimates = {f'{g}: W2-W1':ci(get(g,2)-get(g,1)) for g in GROUPS}
        for w in (1,2):
            estimates[f'W{w}: random-rectangle'] = ci(get('random',w),get('rectangle',w))
        for contrast,(est,lo,hi) in estimates.items():
            for metric,m,l,h in zip(COLS,est,lo,hi):
                status = 'within' if l>=-.05 and h<=.05 else ('outside' if l>.05 or h<-.05 else 'unresolved')
                intervals.append(dict(Pe=pe,contrast=contrast,observable=metric,estimate=m,lower90=l,upper90=h,status=status))
    eq = pd.DataFrame(intervals)
    original = pd.read_csv(work/'Pe120/results/equivalence.csv')
    keys = ['contrast','observable']
    old = original.set_index(keys).sort_index()
    new = eq.query('Pe==120').set_index(keys).sort_index()
    for col in ['estimate','lower90','upper90']:
        np.testing.assert_allclose(new[col],old[col],atol=1e-12)
    assert new.status.equals(old.status)
    wins.to_csv(out/'trajectory_window_means.csv',index=False)
    means.to_csv(out/'group_window_means.csv')
    eq.to_csv(out/'equivalence.csv',index=False)
    pd.DataFrame(costs).to_csv(out/'cost.csv',index=False)
    counts = pd.crosstab(eq.Pe,eq.status).reindex(columns=['within','outside','unresolved'],fill_value=0)
    counts.to_csv(out/'stability_counts.csv')
    with PdfPages(out/'08_Pe_comparison.pdf') as pdf:
        fig,axes = plt.subplots(2,2,figsize=(10,7),sharex=True)
        for ax,(col,w) in zip(axes.flat,[('f4',1),('f4',2),('X',1),('X',2)]):
            for g in GROUPS:
                for pe in POINTS:
                    vals = wins.loc[(wins.Pe == pe) & (wins.group == g) & (wins.window == w)][col]
                    ax.scatter(np.full(8,pe)+(-1.2 if g=='random' else 1.2),vals,color=COLORS[g],alpha=.32,s=12)
                ax.plot(POINTS,[means.loc[(pe,g,w),col] for pe in POINTS],'.-',label=g,color=COLORS[g])
            ax.set(title=f'{col}, window {w}',xlabel='Pe',xticks=POINTS)
        axes[0,0].legend()
        fig.suptitle('Late structure across Pe | dots show independent trajectory means')
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
        for pe in POINTS:
            fig,axes = plt.subplots(2,1,figsize=(10,6),sharex=True)
            times = np.arange(0,10001,10)
            for i,ax in enumerate(axes):
                for g in GROUPS:
                    vals = curves[pe,g][:,:,i]
                    ax.plot(times,vals.T,color=COLORS[g],alpha=.12,lw=.5)
                    ax.plot(times,vals.mean(axis=0),color=COLORS[g],label=g,lw=1)
                for w,(a,b) in enumerate(WINDOWS):
                    ax.axvspan(a,b,color='black',alpha=.035+.025*w)
                ax.set_ylabel(['f4','X'][i])
            axes[0].legend(); axes[-1].set_xlabel('Physical time')
            fig.suptitle(f'Pe {pe} | eight trajectories per start')
            fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
            fig,axes = plt.subplots(2,5,figsize=(11,5))
            for axrow,g in zip(axes,GROUPS):
                for ax,t in zip(axrow,SNAPS):
                    ax.imshow(snapshot(paths[pe,g][0]/f't{t}.i8')>=0,cmap='binary',interpolation='nearest',vmin=0,vmax=1)
                    ax.set(xticks=[],yticks=[],title=f't = {t}')
                axrow[0].set_ylabel(g)
            fig.suptitle(f'Pe {pe} | first prespecified path per start')
            fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
            fig,axes = plt.subplots(2,8,figsize=(12,4))
            for axrow,g in zip(axes,GROUPS):
                for ax,d in zip(axrow,paths[pe,g]):
                    ax.imshow(snapshot(d/'t10000.i8')>=0,cmap='binary',interpolation='nearest',vmin=0,vmax=1)
                    ax.set(xticks=[],yticks=[])
                axrow[0].set_ylabel(g)
            fig.suptitle(f'Pe {pe} | all 16 final snapshots')
            fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
        fig,axes = plt.subplots(2,4,figsize=(12,5),sharex=True,sharey=True)
        for j,pe in enumerate(POINTS):
            for w in (1,2):
                ax=axes[w-1,j]
                for g in GROUPS:
                    cdf=means.loc[(pe,g,w),COLS[2:]].to_numpy()
                    ax.plot(np.arange(26)/25,np.diff(np.r_[0,cdf,1]),color=COLORS[g],label=g)
                ax.set(title=f'Pe {pe}, W{w}',xlabel='Local density')
            axes[0,j].set_ylim(bottom=0)
        axes[0,0].legend(); axes[0,0].set_ylabel('Probability mass'); axes[1,0].set_ylabel('Probability mass')
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
    print(means[['f4','X']].round(4).to_string())
    print(counts.to_string())

if __name__=='__main__':
    analyse(Path(sys.argv[1]).resolve())
