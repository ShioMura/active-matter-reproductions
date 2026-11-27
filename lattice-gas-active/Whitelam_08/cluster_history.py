"""Compare periodic cluster connectivity and dense windows in saved Whitelam snapshots."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def largest_cluster_count(occupied):
    """Count occupied sites in the largest periodic four-neighbour component."""
    size = occupied.shape[0]
    remaining = set(np.flatnonzero(occupied).tolist())
    largest = 0
    while remaining:
        pending = [remaining.pop()]
        count = 0
        while pending:
            site = pending.pop()
            count += 1
            row, col = divmod(site, size)
            for neighbour in (row * size + (col - 1) % size,
                              row * size + (col + 1) % size,
                              (site - size) % (size * size),
                              (site + size) % (size * size)):
                if neighbour in remaining:
                    remaining.remove(neighbour)
                    pending.append(neighbour)
        largest = max(largest, count)
    return largest


def plot_cluster_history(settings, run):
    """One panel per seed. Return the two percentage series for each panel."""
    size, particles = settings["L"], settings["N"]
    times = np.arange(5000, settings["T"] + 1, 500)
    history = {}
    for group, seeds in settings["seeds"].items():
        for seed in seeds:
            folder = Path(run) / "production" / f"{group}_{seed}"
            points = []
            for time in times:
                path = folder / f"t{time}.i8"
                state = np.fromfile(path, dtype=np.int8).reshape(size, size)
                occupied = state >= 0
                if occupied.sum() != particles or state.min() < -1 or state.max() > 3:
                    raise ValueError(f"Invalid snapshot: {path}")
                counts = sum(np.roll(occupied, (i, j), axis=(0, 1)).astype(int)
                             for i in range(5) for j in range(5))
                points.append((100 * largest_cluster_count(occupied) / particles,
                               100 * np.mean(counts >= 23)))
            history[group, seed] = np.asarray(points)

    limits = 1.1 * np.max(list(history.values()), axis=(0, 1))
    for group, seeds in settings["seeds"].items():
        cols = min(4, len(seeds))
        rows = (len(seeds) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.5 * rows),
                                 squeeze=False, sharex=True, layout="constrained")
        for index, (ax, seed) in enumerate(zip(axes.flat, seeds)):
            right = ax.twinx()
            cluster, dense = history[group, seed].T
            ax.plot(times, cluster, "o-", color="#17649a", ms=3, lw=1)
            right.plot(times, dense, "s--", color="#b6521f", ms=3, lw=1)
            ax.set_ylim(0, max(1, limits[0]))
            right.set_ylim(0, max(1, limits[1]))
            ax.tick_params(axis="y", colors="#17649a")
            right.tick_params(axis="y", colors="#b6521f")
            ax.axvline(7500, ls=":", lw=0.8, color="grey")
            ax.set_title(f"Seed {seed}", fontsize=10)
            ax.set_xticks([5000, 7500, 10000])
        for ax in list(axes.flat)[len(seeds):]:
            ax.set_visible(False)
        fig.supxlabel("Simulation time")
        fig.suptitle(f"{group} start · Pe = {settings['Pe']}, L = {size}, density = {settings['density']}\n"
                     "Blue circles, left: particles in largest cluster (%)    "
                     "Orange squares, right: dense windows (%)")
        plt.show()
        plt.close(fig)
    return times, history
