from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from method05 import COLS,H,ci,validate

def load_frames(folder):
    frames={}
    for group in ('random','rectangle'):
        frames[group]=[]
        for directory in sorted(Path(folder).glob(group+'_*')):
            if folder=='validation':frame=validate(directory,7500)
            else:frame=pd.read_csv(directory/'trace.csv').set_index('time')
            frame[[f'F{k}' for k in range(25)]]=frame[H[:-1]].cumsum(axis=1).to_numpy()/10000
            frames[group].append(frame)
    return frames

def compare(frames,start):
    means={}
    for g,dfs in frames.items():
        means[g]=np.array([[df.loc[(df.index>=s)&(df.index<s+2500),COLS].mean().values for s in (start,start+2500)] for df in dfs])
    contrasts={g+' W2-W1':ci(a[:,1]-a[:,0]) for g,a in means.items()}
    for j in (0,1):
        contrasts[f'W{j+1} random-rectangle']=ci(means['random'][:,j],means['rectangle'][:,j])
    rows=[]
    for name,(estimate,lower,upper) in contrasts.items():
        for col,x,l,h in zip(COLS,estimate,lower,upper):
            rows.append(dict(start=start,contrast=name,observable=col,estimate=x,lower=l,upper=h,passes=(l>=-.05 and h<=.05)))
    return pd.DataFrame(rows)

def main():
    discovery=load_frames('discovery')
    validation=load_frames('validation')
    old=pd.concat([compare(discovery,start) for start in (0,2500,5000)])
    new=compare(validation,2500)
    old.to_csv('discovery_intervals.csv',index=False);new.to_csv('validation_intervals.csv',index=False)
    print(old.groupby('start').passes.sum(),new.passes.sum(),len(new))
    print(new[new.observable.isin(['X','f4'])].to_string(index=False))
    print('failed:',new.loc[~new.passes].to_string(index=False))
    colors={'random':'#17678a','rectangle':'#a7431e'}
    with PdfPages('07_burn_in.pdf') as pdf:
        fig,axs=plt.subplots(2,2,figsize=(11,7))
        for j,(frames,n,title) in enumerate([(discovery,8,'Discovery'),(validation,16,'Independent validation')]):
            for i,(col,ylab) in enumerate([('f4','Fully surrounded fraction, f4'),('X','Normalized low-wave-number power, X')]):
                ax=axs[i,j]
                for g,dfs in frames.items():
                    data=np.stack([df.loc[:7500,col].values for df in dfs])
                    times=dfs[0].loc[:7500].index
                    ax.plot(times,data.T,color=colors[g],alpha=.075,lw=.6)
                    ax.plot(times,data.mean(axis=0),label=g,color=colors[g],lw=1.15)
                for a in [2500,5000]:ax.axvline(a,color='.45',ls='--',lw=.8)
                ax.set_xlim(0,7500)
                if i==0:ax.set_title(f'{title} | {n} trajectories per start')
                if i==1:ax.set_xlabel('Simulation time')
                if j==0:ax.set_ylabel(ylab)
        axs[0,0].legend(frameon=False)
        fig.suptitle('Time evolution at density 0.20 and Pe = 120 on a 100 × 100 grid')
        fig.tight_layout();pdf.savefig(fig);plt.close(fig)
        fig,axs=plt.subplots(2,2,figsize=(10,7),sharey=True)
        for ax,(label,sub) in zip(axs.flat,new.groupby('contrast',sort=False)):
            ax.axhspan(-.05,.05,color='#d9eee1');ax.axhline(0,color='.6',lw=.8)
            ax.errorbar(range(27),sub.estimate,yerr=[sub.estimate-sub.lower,sub.upper-sub.estimate],fmt='.',color='#264c60',lw=.8)
            ax.set_title(label);ax.set_xticks([0,1,6,11,16,21,26],['f4','X','F4','F9','F14','F19','F24'],rotation=35)
        fig.suptitle('Fresh seeds | 90% intervals for [2500,5000) and [5000,7500) | tolerance ±0.05')
        fig.tight_layout();pdf.savefig(fig);plt.close(fig)
if __name__=='__main__':main()
