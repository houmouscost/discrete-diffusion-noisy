#!/usr/bin/env bash
set -euo pipefail

echo "=== Phase 2: Noise Sweep ==="
echo "Comparing AR vs D3PM vs MDLM across noise levels"

cd "$(dirname "$0")/.."

# Quick test first
echo "Quick test: AR vs MDLM on character noise @ 0.1..."
python -m src.run_noise_sweep --quick

echo ""
echo "Full sweep starting. This will take ~50-80 GPU hours."
echo "Run in background with: nohup bash experiments/run_noise_sweep.sh &"
echo ""

python -m src.run_noise_sweep

echo "Sweep complete. Analyze with: python -c \"from src.run_noise_sweep import analyze_sweep; analyze_sweep(json.load(open('results/full_sweep.json')))\""
