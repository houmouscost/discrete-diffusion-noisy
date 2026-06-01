"""Shared utilities: seeding, checkpointing, metrics, LR scheduling."""

import os
import random
import math
import numpy as np
import torch
from typing import Dict, List, Optional


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def cosine_schedule(step: int, warmup: int, max_steps: int) -> float:
    if step < warmup:
        return step / warmup
    progress = (step - warmup) / (max_steps - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def linear_schedule(step: int, warmup: int, max_steps: int) -> float:
    if step < warmup:
        return step / warmup
    return 1.0 - (step - warmup) / (max_steps - warmup)


def get_lr_multiplier(step: int, warmup: int, max_steps: int, schedule: str = "cosine") -> float:
    if schedule == "cosine":
        return cosine_schedule(step, warmup, max_steps)
    elif schedule == "linear":
        return linear_schedule(step, warmup, max_steps)
    raise ValueError(f"Unknown schedule: {schedule}")


def save_checkpoint(model, optimizer, step, path, config=None):
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "step": step,
        "config": config,
    }, path)


def load_checkpoint(path, model, optimizer=None):
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt.get("step", 0)


def ngram_entropy(texts: List[str], n: int = 4) -> float:
    """Average n-gram entropy across generated texts."""
    from collections import Counter
    total_entropy = 0.0
    for text in texts:
        ngrams = [text[i:i+n] for i in range(len(text) - n + 1)]
        if not ngrams:
            continue
        counts = Counter(ngrams)
        total = sum(counts.values())
        entropy = -sum((c/total) * math.log2(c/total) for c in counts.values())
        total_entropy += entropy
    return total_entropy / max(len(texts), 1)


def distinct_n(texts: List[str], n: int = 4) -> float:
    """Distinct-n diversity metric."""
    all_ngrams = set()
    total = 0
    for text in texts:
        ngrams = [text[i:i+n] for i in range(len(text) - n + 1)]
        all_ngrams.update(ngrams)
        total += len(ngrams)
    return len(all_ngrams) / max(total, 1)


def bits_per_char(loss: float) -> float:
    """Convert cross-entropy loss to bits per character."""
    return loss / math.log(2)
