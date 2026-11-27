"""Compile, simulate, verify and plot one value of Pe in a fresh working directory."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path
import json
import os
import platform
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from measures import validate, ci, COLS, H, GROUPS, WINDOWS, SNAPS, snapshot, SLAB, M

work = Path.cwd()
config = json.loads((work / "settings.json").read_text())
pe = Fraction(config["Pe"])
forward10 = 10 + 2 * pe  # forward rate in tenths
scale = forward10.denominator
fwd = forward10.numerator
max_rate = config["N"] * (fwd + 32 * scale)
if max_rate >= 2**63:
    raise ValueError("Rate weights exceed 64-bit precision. Use fewer decimal places or a smaller Pe.")
build = ["g++", "-std=c++17", "-O3", f"-DFWD_WEIGHT={fwd}LL", f"-DUNIT_WEIGHT={scale}LL",
         f"-DLATTICE_SIZE={config['L']}", f"-DPARTICLE_COUNT={config['N']}", f"-DREFERENCE_SLAB={SLAB:.17g}", "sim.cpp", "-o", "sim"]
subprocess.run(build, check=True)
subprocess.run(["./sim", "test"], check=True)
workers = min(8, len(os.sched_getaffinity(0)))
paths = {g: [] for g in GROUPS}
jobs = []
for group in GROUPS:
    for seed in config["seeds"][group]:
        path = Path("production") / f"{group}_{seed}"
        paths[group].append(path)
        jobs.append(["./sim", group, str(seed), "10000", str(path)])
config.update(compiler=subprocess.check_output(["g++","--version"],text=True).splitlines()[0],
              python=platform.python_version(), worker_count=workers, build_command=build)
(work / "settings.json").write_text(json.dumps(config, indent=2))
print(f"Pe = {float(pe):g}; forward rate = {float(forward10/10):g}; {workers} workers.", flush=True)
with ThreadPoolExecutor(max_workers=workers) as pool:
    tasks = [pool.submit(subprocess.run, job, check=True) for job in jobs]
    for i, task in enumerate(as_completed(tasks), 1):
        task.result()
        print(f"{i}/16 trajectories complete", flush=True)

out = work / "results"
out.mkdir()
colors = dict(random="#146194", rectangle="#a94811")
rows, curves = [], {}
for group in GROUPS:
    curves[group] = []
    for path in paths[group]:
        for t in [0, 100, *range(500, 10001, 500)]:
            if not (path / f"t{t}.i8").is_file():
                raise ValueError(f"Missing t={t} snapshot in {path}")
        trace = validate(path, 10000)
        curves[group].append(trace[["f4", "X"]].to_numpy())
        cdf = trace[H[:-1]].cumsum(axis=1) / M
        cdf.columns = COLS[2:]
        obs = trace[["f4", "X"]].join(cdf)
        for w, (start, end) in enumerate(WINDOWS, 1):
            wmean = obs.loc[(obs.index >= start) & (obs.index < end)].mean()
            rows.append(dict(group=group, seed=int(path.name.split("_")[1]), window=w, **wmean.to_dict()))
    curves[group] = np.array(curves[group])
df = pd.DataFrame(rows)
df.to_csv(out / "trajectory_window_means.csv", index=False)
means = df.groupby(["group","window"])[COLS].mean()
means.to_csv(out / "group_window_means.csv")
def sample(group, window):
    return df.loc[(df.group == group) & (df.window == window)].sort_values("seed")[COLS].to_numpy()
contrasts = {f"{g}: W2-W1": ci(sample(g,2)-sample(g,1)) for g in GROUPS}
for w in (1,2):
    contrasts[f"W{w}: random-rectangle"] = ci(sample("random",w), sample("rectangle",w))
checks = []
for name, (delta, lower, upper) in contrasts.items():
    for metric, d, lo, hi in zip(COLS, delta, lower, upper):
        status = "within" if lo >= -.05 and hi <= .05 else ("outside" if lo > .05 or hi < -.05 else "unresolved")
        checks.append(dict(contrast=name, observable=metric, estimate=d, lower90=lo, upper90=hi, status=status))
checks = pd.DataFrame(checks)
checks.to_csv(out / "equivalence.csv", index=False)

def finish(fig, name):
    fig.tight_layout()
    fig.savefig(out / (name + ".png"), dpi=155, bbox_inches="tight")
    plt.close(fig)
title = "Pe = " + config["Pe"] + f"   |   L = {config['L']}, density = " + config["density"]
fig, axes = plt.subplots(2, 5, figsize=(13, 5.5))
for axrow, group in zip(axes, GROUPS):
    for ax, t in zip(axrow, SNAPS):
        ax.imshow(snapshot(paths[group][0]/f"t{t}.i8") >= 0, cmap="binary", interpolation="nearest", vmin=0, vmax=1)
        ax.set(xticks=[], yticks=[], title=f"t = {t:,}")
    axrow[0].set_ylabel(group)
fig.suptitle(title + "   |   First prespecified trajectory from each start")
finish(fig, "snapshots")
fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
for i, (ax, label) in enumerate(zip(axes, ["Fully surrounded fraction, $f_4$", "Large-scale structure, $X$"])):
    for group in GROUPS:
        a = curves[group][:,:,i]
        ts = np.arange(0,10001,10)
        ax.plot(ts, a.T, color=colors[group], alpha=.14, lw=.6)
        ax.plot(ts, a.mean(axis=0), color=colors[group], label=group, lw=1.4)
    for w, (l,r) in enumerate(WINDOWS):
        ax.axvspan(l,r,color="black",alpha=.04+.035*w)
    ax.set(ylabel=label, xlim=(0,10000))
axes[0].legend()
axes[1].set_xlabel("Physical time")
fig.suptitle(title + "   |   Thin lines: runs. Bold lines: means.")
finish(fig, "trajectories")
fig, axes = plt.subplots(2,8, figsize=(13,4))
for axrow, group in zip(axes, GROUPS):
    for ax, path in zip(axrow, paths[group]):
        ax.imshow(snapshot(path/"t10000.i8")>=0,cmap="binary",interpolation="nearest",vmin=0,vmax=1)
        ax.set(xticks=[],yticks=[])
    axrow[0].set_ylabel(group)
fig.suptitle(title + "   |   All 16 final states")
finish(fig,"final_states")
fig, axes = plt.subplots(1,2,figsize=(11,3.8),sharey=True)
for w, ax in enumerate(axes,1):
    for g in GROUPS:
        cdf = means.loc[(g,w), COLS[2:]].to_numpy()
        ax.plot(np.arange(26)/25,np.diff(np.r_[0,cdf,1]),color=colors[g],label=g)
    ax.set(xlabel="Local density in a 5 × 5 window",title=f"Window {w}")
axes[0].set_ylabel("Probability mass")
axes[1].legend()
fig.suptitle(title)
finish(fig,"local_density")
print(means[["f4","X"]].round(5))
print("Individual 90% intervals compared to ±0.05:")
print(checks.status.value_counts().reindex(["within","outside","unresolved"],fill_value=0))
