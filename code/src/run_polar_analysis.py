"""Phase 3: Polar code analysis and adaptive denoising experiments.

1. Train MDLM model
2. Analyze per-position denoising reliability
3. Compare fixed vs adaptive denoising schedule
"""

import os
import sys
import torch
import numpy as np
from tqdm import tqdm

from src.config import load_config
from src.utils import set_seed
from src.train import train, build_model, build_dataset
from src.models.polar_schedule import PolarAnalyzer, AdaptiveDenoiser
from src.evaluate import generate_samples


def run_polar_analysis(config_path: str = "code/configs/mdlm.yaml"):
    """Run full polar analysis pipeline."""
    config = load_config(config_path)
    set_seed(config.seed)
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")

    # 1. Train MDLM
    print("=== Phase 3: Polar Code Analysis ===")
    print("Step 1: Training MDLM model...")
    model = train(config)

    # 2. Load validation data
    print("\nStep 2: Analyzing position reliability...")
    _, val_ds, tokenizer = build_dataset(config)
    val_loader = val_ds.get_dataloader(config.training.batch_size, shuffle=False)

    # 3. Build reliability matrix
    n_positions = config.data.seq_len
    n_analysis_steps = config.polar.analysis_steps
    analyzer = PolarAnalyzer(n_positions, n_analysis_steps)

    model.eval()
    n_batches = 20  # analyze on 20 batches
    with torch.no_grad():
        for i, batch in enumerate(tqdm(val_loader, desc="Analyzing reliability", total=n_batches)):
            if i >= n_batches:
                break
            x_0 = batch[1].to(device)  # clean targets
            for step_idx in range(n_analysis_steps):
                analyzer.record_accuracy(model, x_0, step_idx,
                                         config.data.vocab_size,
                                         config.diffusion.mask_token_id)

    # 4. Visualize
    os.makedirs("results", exist_ok=True)
    analyzer.plot_reliability("results/polar_reliability.png")
    print("Reliability heatmap saved to results/polar_reliability.png")

    # 5. Classify positions
    classes = analyzer.classify_positions(threshold=config.polar.reliability_threshold)
    print(f"\nPosition classification:")
    print(f"  Reliable (easy to denoise): {len(classes['reliable'])} positions")
    print(f"  Unreliable (need more steps): {len(classes['unreliable'])} positions")

    # 6. Generate with adaptive schedule
    print("\nStep 3: Comparing fixed vs adaptive denoising...")

    # Fixed schedule generation
    print("  Generating with fixed schedule...")
    fixed_samples = generate_samples(model, tokenizer, config,
                                      n_samples=100, device=str(device))

    # Adaptive schedule generation
    print("  Generating with adaptive schedule...")
    adaptive_denoiser = AdaptiveDenoiser(model, analyzer)
    adaptive_samples = []
    for _ in range(0, 100, config.training.batch_size):
        bs = min(config.training.batch_size, 100 - len(adaptive_samples))
        shape = (bs, config.evaluation.sample_length)
        output = adaptive_denoiser.generate_adaptive(shape, device=str(device))
        for seq in output:
            adaptive_samples.append(tokenizer.decode(seq.cpu().tolist()))

    adaptive_samples = adaptive_samples[:100]

    # 7. Compare quality
    from src.utils import ngram_entropy, distinct_n
    results = {
        "fixed": {
            "entropy_4": ngram_entropy(fixed_samples, 4),
            "distinct_4": distinct_n(fixed_samples, 4),
            "entropy_8": ngram_entropy(fixed_samples, 8),
            "distinct_8": distinct_n(fixed_samples, 8),
        },
        "adaptive": {
            "entropy_4": ngram_entropy(adaptive_samples, 4),
            "distinct_4": distinct_n(adaptive_samples, 4),
            "entropy_8": ngram_entropy(adaptive_samples, 8),
            "distinct_8": distinct_n(adaptive_samples, 8),
        },
        "n_reliable": len(classes["reliable"]),
        "n_unreliable": len(classes["unreliable"]),
    }

    print("\n=== Polar Schedule Results ===")
    for schedule in ["fixed", "adaptive"]:
        print(f"  {schedule}:")
        for k, v in results[schedule].items():
            print(f"    {k}: {v:.4f}")

    # Save
    import json
    with open("results/polar_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print("\nResults saved to results/polar_results.json")

    return results


if __name__ == "__main__":
    run_polar_analysis()
