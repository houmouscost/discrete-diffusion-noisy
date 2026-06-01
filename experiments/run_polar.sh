#!/usr/bin/env bash
set -euo pipefail

echo "=== Phase 3: Polar Code Analysis ==="
cd "$(dirname "$0")/.."

python -m src.run_polar_analysis code/configs/mdlm.yaml

echo "Check results/polar_reliability.png for heatmap"
