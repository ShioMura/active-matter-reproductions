#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
root=$PWD
case "${1:-}" in
    05) project=whitelam05 ;;
    06) project=f4_precision ;;
    07) project=burn07 ;;
    check) project=check ;;
    *) echo "Usage: bash run.sh check|05|06|07"; exit 2 ;;
esac
for tool in python3 g++ prlimit; do
    command -v "$tool" >/dev/null || { echo "Missing $tool. Follow README.md."; exit 1; }
done
python3 -c 'import numpy, pandas, scipy, matplotlib, resource, os; assert hasattr(os,"sched_getaffinity")'
if [[ $project == check ]]; then
    temp=$(mktemp -d)
    trap 'rm -rf -- "$temp"' EXIT
    g++ -std=c++17 -O3 whitelam05/sim.cpp -o "$temp/sim05"
    "$temp/sim05" test
    g++ -std=c++17 -O3 burn07/sim.cpp -o "$temp/sim07"
    "$temp/sim07" test
    g++ -std=c++17 -O3 f4_precision/measure.cpp -o "$temp/measure"
    echo "All three programs compiled. Both simulator self-tests passed."
    exit 0
fi
mkdir -p "$root/local_runs"
work=$(mktemp -d "$root/local_runs/${1}_$(date +%Y%m%d_%H%M%S)_XXXXXX")
cp -R "$root/$project/." "$work/"
cd "$work"
echo "Local experiment directory: $work"
export PYTHONUNBUFFERED=1
case "$1" in
    05)
        python3 run.py
        python3 analyse.py
        pdf=results/05_Whitelam_results.pdf ;;
    06)
        g++ -std=c++17 -O3 measure.cpp -o measure
        mkdir -p results
        python3 experiment.py
        if [[ ! -s looks.json ]]; then
            echo "The driver completed no checkpoint. Inspect the budget message above."; exit 1
        fi
        python3 report.py
        pdf=results/06_f4_precision.pdf ;;
    07)
        python3 run.py
        python3 assess.py
        pdf=07_burn_in.pdf ;;
esac
test -s "$pdf"
echo "Open: $work/$pdf"
