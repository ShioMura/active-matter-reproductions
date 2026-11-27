# Whitelam experiments 05, 06 and 07

Extract once into a new Whitelam_local folder alongside PEP_Initialization_5000.
The source and fixed inputs come from the three original research archives.
The scripts use Linux process controls. On Windows, use Ubuntu under WSL.
Open a PowerShell terminal in this folder. The first-time setup for Ubuntu is:

```powershell
wsl -d Ubuntu -- bash -lc "sudo apt-get update && sudo apt-get install -y g++ util-linux python3-numpy python3-scipy python3-pandas python3-matplotlib"
wsl -d Ubuntu -- bash run.sh check
```

If Ubuntu is not installed, install it with wsl --install -d Ubuntu and finish its first-time setup beforehand.

Run a single experiment from this same PowerShell directory:

```powershell
wsl -d Ubuntu -- bash run.sh 05
wsl -d Ubuntu -- bash run.sh 07
wsl -d Ubuntu -- bash run.sh 06
```

Each command creates a fresh timestamped folder under local_runs and prints the PDF path. A new invocation starts a new run. If interrupted, retain that run's files. Only complete runs should be reported. Exact seed-by-seed agreement can depend on compiler and standard library. The archived experiments used GNU g++ 14.2 and libstdc++.

- 05 generates two pilots and 16 fresh trajectories, then creates results/05_Whitelam_results.pdf. The reference graphic on the first page is the literature figure.
- 07 includes the 16 original discovery traces as fixed input. It generates 32 fresh validation trajectories and creates 07_burn_in.pdf. It can run independently of 05.
- 06 includes the original f4 time series for the retrospective plot. It generates up to 96 new prospective trajectories through staged horizons. It retains the original precision and CPU stopping rules. Read results/precision.csv for the last stage actually reached and results/06_f4_precision.pdf for the figure.

check builds the three C++ programs and executes the engineering self-tests in the 05 and 07 simulator binaries. Python handles orchestration, statistics and plotting. No old production checkpoints or final PDFs are bundled.
