"""Run the predeclared f4 experiment and analyse the independent replicate means."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import csv
import json
import os
import subprocess
import time
import numpy as np
from scipy.stats import t as student
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
LOOKS=[(10000,.001),(60000,.004),(200000,.025),(500000,.070)]
JOBS=[(group,base+i) for i in range(48) for group,base in [("random",2026113001),("rectangle",2026113101)]]
BUDGET=8*3600-30
WORKERS=min(9,len(os.sched_getaffinity(0)))
def dirname(group,seed):return Path("runs")/f"{group}_{seed}"
def cost(p):return float(p.read_text().split()[0])
def test(a,b,alpha):
    a,b=np.asarray(a),np.asarray(b)
    u=a.var(ddof=1)/len(a);v=b.var(ddof=1)/len(b)
    df=(u+v)**2/(u*u/(len(a)-1)+v*v/(len(b)-1))
    half=student.ppf(1-alpha/2,df)*np.sqrt(u+v)
    diff=a.mean()-b.mean()
    return dict(random_mean=a.mean(),rectangle_mean=b.mean(),diff=diff,lower=diff-half,upper=diff+half,halfwidth=half)
def launch(group,seed,begin,end,limit):
    d=dirname(group,seed)
    if (d/f"cost_{end}.txt").exists():return
    subprocess.run(["prlimit",f"--cpu={limit}:{limit}","--","./measure",group,str(seed),str(begin),str(end),str(d)],check=True)
def stats(end,alpha):
    sums={g:[] for g in ["random","rectangle"]};last={g:[] for g in sums}
    for g,s in JOBS:
        blocks=[]
        for p in dirname(g,s).glob("block_*.csv"):
            if int(p.stem.split("_")[1])<=end:
                with p.open() as f:blocks.extend(csv.DictReader(f))
        b={int(x["start"]):int(x["sum_fully_surrounded"]) for x in blocks}
        assert sorted(b)==list(range(0,end,2500))
        sums[g].append(sum(b[t] for t in range(7500,end,2500))/(2000*((end-7500)//10)))
        last[g].append(b[end-2500]/(2000*250))
    return test(sums["random"],sums["rectangle"],alpha),test(last["random"],last["rectangle"],.10)
def main():
    looks=[]
    for i,(end,alpha) in enumerate(LOOKS):
        begin=0 if i==0 else LOOKS[i-1][0]
        prior=sum(cost(p) for p in Path("runs").glob("*/cost_*.txt") if int(p.stem.split("_")[1])<=begin)
        expected=(prior/begin*1.06 if begin else .047)*(end-begin)
        if prior+expected>BUDGET:
            print("Budget projection prevents next look",prior,expected,flush=True);break
        limit=int((BUDGET-prior)/len(JOBS))
        start=time.perf_counter()
        print("Starting stage",begin,end,"workers",WORKERS,"expected CPU seconds",round(expected),flush=True)
        with ThreadPoolExecutor(WORKERS) as ex:
            fut=[ex.submit(launch,g,s,begin,end,limit) for g,s in JOBS]
            for k,f in enumerate(as_completed(fut),1):
                f.result()
                if k%24==0:print("Stage",end,"completed",k,flush=True)
        stagewall=time.perf_counter()-start
        totalcpu=sum(cost(p) for p in Path("runs").glob("*/cost_*.txt") if int(p.stem.split("_")[1])<=end)
        primary,fixed=stats(end,alpha)
        wallfile=Path(f"wall_{end}.txt")
        if not wallfile.exists():wallfile.write_text(str(stagewall))
        item=dict(end=end,stage_wall_s=float(wallfile.read_text()),total_cpu_s=totalcpu,alpha=alpha,primary=primary,fixed_2500=fixed)
        looks.append(item)
        Path("looks.json").write_text(json.dumps(looks,indent=2))
        print(json.dumps(item),flush=True)
        if primary["lower"]>-.0001 and primary["upper"]<.0001:break
if __name__=="__main__": main()
