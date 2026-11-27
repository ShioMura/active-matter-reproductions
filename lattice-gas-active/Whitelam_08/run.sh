#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
command -v g++ >/dev/null
python3 -c 'import numpy, pandas, scipy, matplotlib'
mkdir -p local_runs
work=$(mktemp -d "$PWD/local_runs/08_$(date +%Y%m%d_%H%M%S)_XXXXXX")
echo "Local experiment directory: $work"
python3 -u simulate.py "$work"
python3 -u analyse.py "$work"
echo "Open: $work/results/08_Pe_comparison.pdf"
