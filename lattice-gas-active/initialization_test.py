"""Fixed-budget PEP initialization comparison. No adaptive execution or fitting."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import csv
import hashlib
import json
import platform
import time
import uuid
import numpy as np
import matplotlib.pyplot as plt
import pep_core as core

HERE = Path(__file__).resolve().parent
OBS = ("S_low", "local_density_variance")
CONFIG = dict(L=20, density=0.5, persistence_A=[1.0, 20.0],
              initializations=["random", "stripe"],
              seeds=[2026111901, 2026111902, 2026111903, 2026111904],
              sweeps=5000, measure_every=20, checkpoint_every=500,
              local_window=5, analysis_windows=[[3001, 4000], [4001, 5000]])
PROTOCOL = dict(
    question="Do random and stripe initializations retain separated late-window structural statistics at fixed rho and A?",
    config=CONFIG,
    model="Original PEP core unchanged; periodic square lattice; exclusion only; fixed N; tumble before directed hop; random sequential selection with replacement.",
    initialization="Random: uniform fixed-N occupation. Stripe: first 10 complete rows occupied. Both: independent isotropic orientations. Only this stripe orientation is tested.",
    rng="PCG64 with SeedSequence([seed, A_index, initialization_index, stream]); stream 0 initializes, stream 1 updates. All 16 trajectory streams are distinct, not paired.",
    observations="Every 20 sweeps including 0. Each late window has 50 correlated observations. The independent replication unit is a trajectory, not a snapshot.",
    observables={
        "S_low": "Mean squared Fourier fluctuation in the four smallest axial nonzero modes, divided by L^2.",
        "local_density_variance": "Spatial population variance of overlapping periodic 5x5 local occupation fractions."},
    technical_success="All 16 trajectories complete 5000 sweeps, N conserved, all measurements finite, all recorded snapshots reproduce both observables, frozen code/protocol unchanged.",
    descriptive_rule="For each A and observable, report four trajectory window means per initialization, their mean difference (stripe minus random), and ranges. Persistent sample separation is recorded only if the two ranges are disjoint with the SAME ordering in BOTH fixed late windows. Otherwise record NOT_RESOLVED_BY_RANGE_RULE. This is not a significance test, equivalence test or confidence interval.",
    additional_diagnostic="Report each trajectory's later-minus-earlier mean without a stationarity threshold.",
    baseline="A=1 isotropic SEP control. Analytic fixed-N uniform-occupation means: S_low=N(M-N)/(M(M-1)); local variance=rho(1-rho)(M-w^2)/(w^2(M-1)), M=L^2. These are equilibrium expectations, not an assertion that each finite trajectory has equilibrated.",
    uncertainty="Four independent seeds per condition; correlated time series; finite lattice and finite time. Range overlap cannot establish equivalence, mixing or stationarity; separation does not prove distinct phases.",
    budget=dict(trajectories=16, sweeps_per_trajectory=5000, attempts_per_sweep=200, total_attempts=16000000),
    stopping="Stop at the fixed budget or first technical failure. No seed replacement, adaptive extension, threshold changes, phase fitting or training-data promotion.",
    prior_decisions="Separate authorized initialization question motivated by the existing 500-sweep time-window diagnostic. Earlier STOP_FIXED_GRID_COMPLETE and Track B BOUNDED_METHOD_RESULT_AND_STOP remain unchanged.",
    authorized_scope="User approved 16 trajectories: 2 A values x 2 initializations x 4 seeds, 5000 sweeps each.")

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)

def protocol_hash():
    return hashlib.sha256(json.dumps(PROTOCOL, sort_keys=True).encode()).hexdigest()

def freeze(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    sources = {name: digest(HERE / name) for name in ("pep_core.py", "initialization_test.py")}
    write_json(folder / "protocol.json", PROTOCOL)
    write_json(folder / "freeze.json", dict(utc=datetime.now(timezone.utc).isoformat(),
        protocol_sha256=protocol_hash(), protocol_file_sha256=digest(folder / "protocol.json"), source_sha256=sources))
    write_json(folder / "status.json", dict(status="FROZEN_NOT_STARTED", completed=0))
    return folder

def verify_freeze(folder):
    frozen = json.loads((folder / "freeze.json").read_text())
    assert frozen["protocol_sha256"] == protocol_hash(), "Protocol changed."
    assert digest(folder / "protocol.json") == frozen["protocol_file_sha256"]
    for name, sha in frozen["source_sha256"].items():
        assert digest(HERE / name) == sha, f"Source changed: {name}"

def save_checkpoint(folder, sweep, state, rng):
    np.savez_compressed(folder / f"checkpoint_{sweep:05d}.npz",
                        owner=state["owner"], positions=state["positions"], orientation=state["orientation"])
    write_json(folder / f"checkpoint_{sweep:05d}.json", dict(sweep=sweep, L=state["L"], N=state["N"], rng_state=rng.bit_generator.state))

def run_frozen(folder):
    folder = Path(folder)
    verify_freeze(folder)
    assert json.loads((folder / "status.json").read_text())["status"] == "FROZEN_NOT_STARTED", "Never overwrite or silently resume a run."
    write_json(folder / "environment.json", dict(python=platform.python_version(), numpy=np.__version__, platform=platform.platform(), implementation_checks=core.CHECK_RESULTS))
    completed = []
    started = time.perf_counter()
    try:
        for ai, A in enumerate(CONFIG["persistence_A"]):
            for ii, initial in enumerate(CONFIG["initializations"]):
                for seed in CONFIG["seeds"]:
                    tag = f"A{A:g}_{initial}_seed{seed}"
                    td = folder / tag
                    td.mkdir()
                    init_rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, ai, ii, 0])))
                    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, ai, ii, 1])))
                    state = core.make_state(CONFIG["L"], CONFIG["density"], init_rng, initial=initial)
                    write_json(td / "trajectory.json", dict(tag=tag, A=A, alpha=1/A, initial=initial, seed=seed, initialization_entropy=[seed,ai,ii,0], dynamics_entropy=[seed,ai,ii,1], init_rng_after_state=init_rng.bit_generator.state))
                    save_checkpoint(td, 0, state, rng)
                    rows, snaps, orientations, times = [], [], [], []
                    moved = attempts = 0
                    for sweep in range(CONFIG["sweeps"] + 1):
                        if sweep:
                            m, n = core.pep_sweep(state, 1/A, rng)
                            moved += m
                            attempts += n
                        if sweep % CONFIG["measure_every"] == 0:
                            core.assert_state(state)
                            row = core.measure(state, CONFIG["local_window"])
                            assert row["density"] == CONFIG["density"]
                            assert all(np.isfinite(row[k]) for k in OBS)
                            row.update(sweep=sweep, move_fraction=moved/attempts if attempts else None)
                            rows.append(row)
                            snaps.append(core.occupancy(state))
                            orientations.append(core.orientation_field(state))
                            times.append(sweep)
                            moved = attempts = 0
                        if sweep and sweep % CONFIG["checkpoint_every"] == 0:
                            save_checkpoint(td, sweep, state, rng)
                            write_json(td / "measurements.json", rows)
                            np.savez_compressed(td / "snapshots.npz", sweeps=times, occupation=snaps, orientation=orientations)
                            write_json(folder / "status.json", dict(status="RUNNING", completed=len(completed), current=tag, current_sweep=sweep, elapsed_seconds=time.perf_counter()-started))
                    completed.append(tag)
                    write_json(folder / "completed_trajectories.json", completed)
                    print(f"Completed {len(completed)}/16: {tag}; elapsed {time.perf_counter()-started:.1f} s", flush=True)
        verify_freeze(folder)
        write_json(folder / "status.json", dict(status="COMPLETED", completed=len(completed), total_attempts=16000000, elapsed_seconds=time.perf_counter()-started, stationarity_validated=False, training_data_qualified=False))
    except BaseException as exc:
        write_json(folder / "status.json", dict(status="INTERRUPTED" if isinstance(exc,KeyboardInterrupt) else "FAILED", completed=len(completed), error=repr(exc), elapsed_seconds=time.perf_counter()-started))
        raise
    return folder

def run_new(parent):
    name = "init_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    return run_frozen(freeze(Path(parent) / name))

def read_records(folder, verify=True):
    folder = Path(folder)
    verify_freeze(folder)
    assert json.loads((folder / "status.json").read_text())["status"] == "COMPLETED"
    tags = json.loads((folder / "completed_trajectories.json").read_text())
    assert len(tags) == len(set(tags)) == 16
    records = []
    for tag in tags:
        td = folder / tag
        meta = json.loads((td / "trajectory.json").read_text())
        rows = json.loads((td / "measurements.json").read_text())
        assert [r["sweep"] for r in rows] == list(range(0,5001,20))
        if verify:
            with np.load(td / "snapshots.npz", allow_pickle=False) as z:
                assert np.array_equal(z["sweeps"], [r["sweep"] for r in rows])
                for n, ori, row in zip(z["occupation"], z["orientation"], rows):
                    assert n.shape == (20,20) and np.all((n==0)|(n==1)) and n.sum()==200
                    assert np.array_equal(n.astype(bool), ori>=0)
                    assert np.all((ori>=-1)&(ori<=3))
                    assert np.isclose(core.lowest_mode_structure(n),row["S_low"],rtol=0,atol=1e-12)
                    assert np.isclose(core.local_density_field(n,5).var(),row["local_density_variance"],rtol=0,atol=1e-12)
        records.append(dict(meta=meta, rows=rows))
    return records

def analyze(folder):
    folder = Path(folder)
    records = read_records(folder)
    table = []
    for record in records:
        meta, rows = record["meta"], record["rows"]
        for obs in OBS:
            means = [float(np.mean([r[obs] for r in rows if lo <= r["sweep"] <= hi])) for lo,hi in CONFIG["analysis_windows"]]
            table.append(dict(A=meta["A"], initial=meta["initial"], seed=meta["seed"], observable=obs, earlier_mean=means[0], later_mean=means[1], change=means[1]-means[0]))
    contrasts = []
    for A in CONFIG["persistence_A"]:
        for obs in OBS:
            windows, signs = [], []
            for key in ("earlier_mean", "later_mean"):
                r = [t[key] for t in table if t["A"]==A and t["observable"]==obs and t["initial"]=="random"]
                s = [t[key] for t in table if t["A"]==A and t["observable"]==obs and t["initial"]=="stripe"]
                sign = 1 if min(s)>max(r) else -1 if max(s)<min(r) else 0
                signs.append(sign)
                windows.append(dict(window=key, random_means=r, stripe_means=s, random_group_mean=float(np.mean(r)), stripe_group_mean=float(np.mean(s)), stripe_minus_random=float(np.mean(s)-np.mean(r)), random_range=[min(r),max(r)], stripe_range=[min(s),max(s)], range_ordering=sign))
            contrasts.append(dict(A=A, observable=obs, windows=windows, outcome="PERSISTENT_SAMPLE_SEPARATION" if signs[0]!=0 and signs[0]==signs[1] else "NOT_RESOLVED_BY_RANGE_RULE"))
    any_separation = any(c["outcome"]=="PERSISTENT_SAMPLE_SEPARATION" for c in contrasts)
    decision = dict(technical_status="PASS", verified_snapshots=16*251, contrasts=contrasts,
        scientific_outcome="SAMPLE_SEPARATION_OBSERVED" if any_separation else "NO_PERSISTENT_RANGE_SEPARATION_DETECTED",
        interpretation="Descriptive finite-time result for these four seeds per condition. No statistical significance or equivalence claim. Overlap does not establish mixing or stationarity; separation does not identify phases.",
        decision="STOP_FIXED_INITIALIZATION_TEST_COMPLETE", stationary_distribution_validated=False, training_data_qualified=False,
        automatic_successor_authorized=False)
    write_json(folder / "decision.json", decision)
    with (folder / "window_means.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    plot_results(folder, records, table)
    return decision

def plot_results(folder, records, table):
    labels = {"S_low":r"$S_{low}$", "local_density_variance":"Local-density variance"}
    refs = {"S_low":100/399, "local_density_variance":0.25*375/(25*399)}
    colors = {"random":"#1674b7", "stripe":"#d65b13"}
    fig, axes = plt.subplots(2,2,figsize=(12,7),sharex=True,sharey="row",layout="constrained")
    for j,A in enumerate(CONFIG["persistence_A"]):
        for i,obs in enumerate(OBS):
            ax = axes[i,j]
            for record in records:
                m, rows = record["meta"],record["rows"]
                if m["A"]!=A: continue
                label = m["initial"] if m["seed"]==CONFIG["seeds"][0] else None
                ax.plot([r["sweep"] for r in rows],[r[obs] for r in rows],color=colors[m["initial"]],lw=.7,alpha=.65,label=label)
            if A==1: ax.axhline(refs[obs],color="black",ls=":",lw=1,label="Uniform fixed-N mean")
            ax.axvspan(3000,4000,color="grey",alpha=.09)
            ax.axvspan(4000,5000,color="gold",alpha=.10)
            ax.set(title=f"A={A:g}; all four seeds per initial condition",ylabel=labels[obs],xlabel="Sweeps (200 attempts each)")
            if i==0: ax.legend(fontsize=8)
    fig.suptitle("PEP initialization comparison | L=20, density=0.5")
    fig.savefig(folder / "all_trajectories.png",dpi=160);plt.close(fig)
    fig, axes = plt.subplots(2,2,figsize=(11,7),sharey="row",layout="constrained")
    for j,A in enumerate(CONFIG["persistence_A"]):
        for i,obs in enumerate(OBS):
            ax=axes[i,j]
            for ii,initial in enumerate(CONFIG["initializations"]):
                subset=[t for t in table if t["A"]==A and t["observable"]==obs and t["initial"]==initial]
                for k,t in enumerate(subset):
                    offset=(k-1.5)*.035
                    xs=np.array([0,1])+ii*2.5+offset
                    ax.plot(xs,[t["earlier_mean"],t["later_mean"]],"o-",color=colors[initial],alpha=.8,ms=4,lw=.8)
            if A==1:ax.axhline(refs[obs],color="black",ls=":",lw=1)
            ax.set_xticks([0,1,2.5,3.5],["Random\n3001–4000","Random\n4001–5000","Stripe\n3001–4000","Stripe\n4001–5000"],fontsize=8)
            ax.set(title=f"A={A:g}",ylabel=labels[obs]);ax.grid(axis="y",alpha=.2)
    fig.suptitle("Late-window means | each dot is one trajectory; lines connect its two windows")
    fig.savefig(folder / "late_window_means.png",dpi=170);plt.close(fig)
    fig, axes=plt.subplots(4,4,figsize=(9,9),layout="constrained")
    for ax,record in zip(axes.flat,records):
        m=record["meta"]
        with np.load(folder/m["tag"]/"snapshots.npz",allow_pickle=False) as z:n=z["occupation"][-1]
        ax.imshow(n,cmap="binary",vmin=0,vmax=1,interpolation="nearest")
        ax.set_title(f"A={m['A']:g}, {m['initial']}\nseed={m['seed']}",fontsize=8);ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle("All final configurations at sweep 5000 | black = occupied")
    fig.savefig(folder/"all_final_snapshots.png",dpi=160);plt.close(fig)

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["freeze","run","analyze"])
    parser.add_argument("folder",type=Path)
    args=parser.parse_args()
    if args.action=="freeze":print(freeze(args.folder))
    elif args.action=="run":print(run_frozen(args.folder))
    else:print(json.dumps(analyze(args.folder),indent=2))
