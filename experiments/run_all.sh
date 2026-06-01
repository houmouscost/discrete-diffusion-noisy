#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

echo "=== Full Experiment Pipeline ==="
echo ""

echo "[1/3] Phase 2: Noise sweep..."
bash experiments/run_noise_sweep.sh

echo ""
echo "[2/3] Phase 3: Polar analysis..."
bash experiments/run_polar.sh

echo ""
echo "[3/3] Generating figures..."
python -c "
import json, os
if os.path.exists('results/full_sweep.json'):
    from src.run_noise_sweep import analyze_sweep
    results = json.load(open('results/full_sweep.json'))
    analyze_sweep(results)
"

echo ""
echo "=== All experiments complete ==="
echo "Results in: results/"
