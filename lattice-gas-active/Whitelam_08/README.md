# Whitelam Pe comparison

Extract the entire Whitelam_08 folder beside Whitelam_local in lattice-gas-active. Open 08_Pe_Sweep.ipynb in VS Code, select your usual Python kernel and click Run All. The Windows notebook starts Ubuntu WSL. In an Ubuntu terminal, the equivalent command from this folder is:

    bash run.sh

Dependencies match package 05. On a fresh Ubuntu install:

    sudo apt update
    sudo apt install g++ python3-numpy python3-pandas python3-scipy python3-matplotlib

Start with protocol.md for rates, seeds, independent replicates, prespecified windows and stopping rules. Each launch creates a new local_runs/08_* directory. The source checks the original reference snapshot and trace at t=100 and tests the simulator at every rate. The 16 Pe 120 trajectories used in comparisons are read from the original 05 archive. Pe 20, 40 and 70 are freshly simulated, then validated against independent snapshot measurements. Seeds are fixed; matching reruns test reproducibility and do not add independent replicates.

Open local_runs/08_*/results/08_Pe_comparison.pdf directly in VS Code. The first page compares all points; the next pages show time series, example paths and all final states. The final page compares the local density distributions. stability_counts.csv counts the 108 componentwise interval decisions per Pe. Inspect equivalence.csv for individual estimates and intervals. An incomplete run has no completed PDF. A fresh Run All leaves its predecessor in place.

completed_host contains the reference execution of this package, including its results, and production outputs at the three new points. To repeat the run on your own machine use the notebook above.
