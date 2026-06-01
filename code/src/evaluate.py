"""Evaluation: generation quality, memorization, diversity metrics."""

import os
import sys
import torch
import numpy as np
from typing import Dict, List, Optional
from tqdm import tqdm

from src.config import load_config, ExperimentConfig
from src.utils import set_seed, ngram_entropy, distinct_n, bits_per_char
from src.data.text_dataset import CharTokenizer
from src.memorization import MemorizationScorer
from src.models.ar_model import ARModel
from src.models.d3pm import D3PM
from src.models.mdlm import MDLM
from src.train import build_model, build_dataset


def generate_samples(model, tokenizer: CharTokenizer, config: ExperimentConfig,
                     n_samples: int = 100, device: str = "cuda") -> List[str]:
    """Generate text samples from a trained model."""
    model.eval()
    samples = []

    for _ in tqdm(range(0, n_samples, config.training.batch_size), desc="Generating"):
        bs = min(config.training.batch_size, n_samples - len(samples))
        if config.model_type == "autoregressive":
            # Start with random token
            prompt = torch.randint(32, 126, (bs, 1), device=device)
            output = model.generate(prompt, max_length=config.evaluation.sample_length,
                                    temperature=config.evaluation.temperature)
        else:
            shape = (bs, config.evaluation.sample_length)
            output = model.generate(shape, temperature=config.evaluation.temperature, device=device)

        for seq in output:
            text = tokenizer.decode(seq.cpu().tolist())
            samples.append(text)

    return samples[:n_samples]


def evaluate_model(config: ExperimentConfig, checkpoint_path: Optional[str] = None):
    """Full evaluation pipeline."""
    set_seed(config.seed)
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")

    _, val_ds, tokenizer = build_dataset(config)
    model = build_model(config).to(device)

    if checkpoint_path:
        from src.utils import load_checkpoint
        load_checkpoint(checkpoint_path, model)
        print(f"Loaded checkpoint: {checkpoint_path}")

    print(f"\n=== Evaluating {config.model_type} ===")
    print(f"Noise: {config.noise.noise_type} @ rate {config.noise.noise_rate}")

    # Generate samples
    samples = generate_samples(model, tokenizer, config,
                               n_samples=config.evaluation.num_samples, device=str(device))

    metrics = {}

    # 1. Perplexity via validation
    print("Computing perplexity...")
    val_loader = val_ds.get_dataloader(config.training.batch_size, shuffle=False)
    total_loss = 0.0
    n = 0
    model.eval()
    with torch.no_grad():
        for batch in val_loader:
            target_ids = batch[1].to(device)
            if config.model_type == "autoregressive":
                loss_dict = model.compute_loss(batch[0].to(device))
            else:
                loss_dict = model.compute_loss(target_ids)
            total_loss += loss_dict["loss"].item()
            n += 1
            if n >= 100:
                break
    avg_loss = total_loss / max(n, 1)
    metrics["val_loss"] = avg_loss
    metrics["val_bpc"] = bits_per_char(avg_loss)
    metrics["val_perplexity"] = np.exp(avg_loss)

    # 2. Diversity
    if config.evaluation.compute_diversity:
        print("Computing diversity...")
        metrics["entropy_4"] = ngram_entropy(samples, n=4)
        metrics["distinct_4"] = distinct_n(samples, n=4)
        metrics["entropy_8"] = ngram_entropy(samples, n=8)
        metrics["distinct_8"] = distinct_n(samples, n=8)
        avg_len = np.mean([len(s) for s in samples])
        metrics["avg_sample_length"] = avg_len

    # 3. Memorization (if noise was injected during training)
    if config.evaluation.compute_memorization and config.noise.noise_rate > 0:
        print("Computing memorization...")
        from src.noise_injector import NoiseInjector
        noise_injector = NoiseInjector(
            noise_type=config.noise.noise_type,
            noise_rate=config.noise.noise_rate,
        )

        # Get clean validation texts
        clean_texts = []
        corrupted_texts = []
        for i in range(min(100, len(val_ds))):
            _, targets, clean = val_ds[i]
            clean_texts.append(clean)
            corrupted_texts.append(noise_injector.inject(clean))

        scorer = MemorizationScorer()
        mem_metrics = scorer.compute_all_metrics(
            samples[:100], corrupted_texts, clean_texts)
        metrics.update(mem_metrics)

    # Print results
    print("\n=== Results ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    # Save results
    os.makedirs("results", exist_ok=True)
    result_name = f"results/{config.model_type}_{config.noise.noise_type}_r{config.noise.noise_rate}"
    torch.save(metrics, f"{result_name}.pt")
    print(f"\nResults saved to {result_name}.pt")

    return metrics


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else "code/configs/ar.yaml"
    ckpt_path = sys.argv[2] if len(sys.argv) > 2 else None
    config = load_config(config_path)
    evaluate_model(config, ckpt_path)
