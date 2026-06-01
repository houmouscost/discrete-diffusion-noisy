"""Run Phase 2 noise sweep: AR vs DD across noise types and rates.

This is the core experiment. Trains all model types on data with
increasing noise levels and compares memorization + generation quality.
"""

import os
import sys
import json
import itertools
import torch
import numpy as np
from typing import Dict, List

from src.config import load_config, ExperimentConfig, NoiseConfig
from src.train import train
from src.evaluate import evaluate_model


NOISE_TYPES = ["character", "token", "semantic", "web_mixed"]
NOISE_RATES = [0.0, 0.01, 0.05, 0.1, 0.2, 0.3]
MODEL_CONFIGS = [
    ("code/configs/ar.yaml", "autoregressive"),
    ("code/configs/d3pm_uniform.yaml", "d3pm_uniform"),
    ("code/configs/d3pm_absorbing.yaml", "d3pm_absorbing"),
    ("code/configs/mdlm.yaml", "mdlm"),
]


def run_single_experiment(model_config_path: str, model_type: str,
                          noise_type: str, noise_rate: float,
                          base_config_path: str = "code/configs/base.yaml") -> Dict:
    """Train and evaluate one model on one noise setting."""
    config = load_config(model_config_path)
    config.noise.enabled = noise_rate > 0
    config.noise.noise_type = noise_type
    config.noise.noise_rate = noise_rate

    print(f"\n{'='*60}")
    print(f"Model: {model_type} | Noise: {noise_type} @ {noise_rate}")
    print(f"{'='*60}")

    # Train
    model = train(config)

    # Evaluate
    metrics = evaluate_model(config)

    result = {
        "model_type": model_type,
        "noise_type": noise_type,
        "noise_rate": noise_rate,
        "metrics": metrics,
    }

    # Save individual result
    os.makedirs("results/sweep", exist_ok=True)
    fname = f"results/sweep/{model_type}_{noise_type}_r{noise_rate}.json"
    with open(fname, "w") as f:
        json.dump(result, f, indent=2, default=str)

    return result


def run_full_sweep(model_types: List[str] = None,
                   noise_types: List[str] = None,
                   noise_rates: List[float] = None) -> List[Dict]:
    """Run the full Phase 2 experimental sweep."""
    model_types = model_types or [m[1] for m in MODEL_CONFIGS]
    noise_types = noise_types or NOISE_TYPES
    noise_rates = noise_rates or NOISE_RATES

    results = []
    for (config_path, mtype), ntype, nrate in itertools.product(
        MODEL_CONFIGS, noise_types, noise_rates
    ):
        if mtype not in model_types:
            continue
        try:
            result = run_single_experiment(config_path, mtype, ntype, nrate)
            results.append(result)
        except Exception as e:
            print(f"FAILED: {mtype} + {ntype}@{nrate}: {e}")
            results.append({
                "model_type": mtype, "noise_type": ntype,
                "noise_rate": nrate, "error": str(e),
            })

    # Save aggregated results
    os.makedirs("results", exist_ok=True)
    with open("results/full_sweep.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nFull sweep complete. {len(results)} experiments. Saved to results/full_sweep.json")

    return results


def analyze_sweep(results: List[Dict]) -> Dict:
    """Analyze sweep results: find crossover points where DD beats AR."""
    analysis = {}

    # Group by noise setting
    for ntype in NOISE_TYPES:
        for nrate in NOISE_RATES:
            key = f"{ntype}@{nrate}"
            group = [r for r in results
                     if r.get("noise_type") == ntype and r.get("noise_rate") == nrate
                     and "metrics" in r]
            if not group:
                continue

            # Find best model by memorization rate (lower = better)
            best_mem = min(group, key=lambda r: r["metrics"].get("noise_memorization_rate", 1.0))
            # Find best model by val loss
            best_loss = min(group, key=lambda r: r["metrics"].get("val_loss", float("inf")))
            # Find best by diversity
            best_div = max(group, key=lambda r: r["metrics"].get("distinct_4", 0.0))

            analysis[key] = {
                "best_memorization": best_mem["model_type"],
                "mem_rate": best_mem["metrics"].get("noise_memorization_rate", None),
                "best_loss": best_loss["model_type"],
                "val_loss": best_loss["metrics"].get("val_loss", None),
                "best_diversity": best_div["model_type"],
                "distinct_4": best_div["metrics"].get("distinct_4", None),
            }

    with open("results/sweep_analysis.json", "w") as f:
        json.dump(analysis, f, indent=2)

    return analysis


if __name__ == "__main__":
    # Quick mode: test one setting
    if len(sys.argv) > 1 and sys.argv[1] == "--quick":
        results = [
            run_single_experiment("code/configs/ar.yaml", "autoregressive", "character", 0.1),
            run_single_experiment("code/configs/mdlm.yaml", "mdlm", "character", 0.1),
        ]
        analyze_sweep(results)
    else:
        results = run_full_sweep()
        analyze_sweep(results)
