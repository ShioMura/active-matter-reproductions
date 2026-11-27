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
settings = json.loads((ROOT / "settings.json").read_text())
L, N = settings["L"], settings["N"]
M = L * L
def reference_slab(n):
    # Exact row-filled periodic reference at the same N, including a partial row.
    if L == 100 and n == 2000:
        return 175.0856333  # Preserve the published 05 normalization.
    reference = np.zeros((L, L))
    reference.flat[:n] = 1
    fft = np.fft.fft2(reference - n/M)
    modes = fft[[0,0,1,-1],[1,-1,0,0]]
    return float(np.mean(np.abs(modes)**2)/M)
SLAB=reference_slab(N)

def snapshot(path):
    return np.fromfile(path,dtype=np.int8).reshape(L, L)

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
        fft=np.fft.fft2(mask-N/M)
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

