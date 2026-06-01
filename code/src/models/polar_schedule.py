"""Polar-code-inspired adaptive denoising schedule.

Insight from Arikan (2009): under successive channel transformations,
positions polarize into reliable (easy to decode) and unreliable (hard).
We analyze which token positions denoise early vs late, then allocate
more denoising steps to unreliable positions.

Phase 3 contribution: adaptive denoising schedule based on position reliability.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional


class PolarAnalyzer:
    """Analyze token position reliability during denoising.

    For each position i and denoising step t, measure accuracy:
        R(i, t) = P(correct prediction at position i after t denoising steps)
    Positions with high R at early t are "reliable" (easy to denoise).
    Positions requiring many steps are "unreliable" (need more compute).
    """

    def __init__(self, n_positions: int, n_analysis_steps: int = 20):
        self.n_positions = n_positions
        self.n_analysis_steps = n_analysis_steps
        # Reliability matrix: (n_positions, n_analysis_steps)
        self.reliability = np.zeros((n_positions, n_analysis_steps))
        self.counts = np.zeros((n_positions, n_analysis_steps))

    @torch.no_grad()
    def record_accuracy(self, model, x_0: torch.Tensor, timestep_idx: int,
                        vocab_size: int, mask_token_id: int = 256):
        """Record per-position prediction accuracy at given denoising step.

        Args:
            model: MDLM or D3PM model
            x_0: clean tokens (B, T)
            timestep_idx: index into analysis grid (0 = near fully noised)
            vocab_size: vocabulary size
        """
        B, T = x_0.shape
        device = x_0.device

        # Map analysis index to actual timestep
        if hasattr(model, "n_timesteps"):
            t = int(timestep_idx / self.n_analysis_steps * model.n_timesteps)
        else:
            t = timestep_idx
        t_tensor = torch.full((B,), t, device=device, dtype=torch.long)

        # Forward diffusion
        x_t = model.q_sample(x_0, t_tensor)

        # Model prediction
        logits = model.forward(x_t, t_tensor)

        # Per-position accuracy
        preds = logits.argmax(dim=-1)  # (B, T)
        correct = (preds == x_0).float()  # (B, T)

        # Average over batch
        avg_correct = correct.mean(dim=0).cpu().numpy()  # (T,)

        pos_len = min(T, self.n_positions)
        self.reliability[:pos_len, timestep_idx] += avg_correct[:pos_len]
        self.counts[:pos_len, timestep_idx] += 1

    def get_reliability_matrix(self) -> np.ndarray:
        """Return averaged reliability matrix R(i, t)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(self.counts > 0, self.reliability / self.counts, 0.0)
        return result

    def classify_positions(self, threshold: float = 0.9) -> Dict[str, List[int]]:
        """Classify positions into reliable and unreliable based on
        the earliest timestep at which they reach threshold accuracy.

        Reliable: reach threshold early (low t).
        Unreliable: reach threshold late or never.
        """
        R = self.get_reliability_matrix()
        n_pos, n_steps = R.shape

        reliable = []
        unreliable = []
        threshold_step = n_steps // 3  # "early" = first third of denoising

        for i in range(n_pos):
            reached = np.where(R[i] >= threshold)[0]
            if len(reached) > 0 and reached[0] <= threshold_step:
                reliable.append(i)
            else:
                unreliable.append(i)

        return {"reliable": reliable, "unreliable": unreliable}

    def get_adaptive_schedule(self, total_steps: int,
                               unreliable_weight: float = 2.0) -> List[List[int]]:
        """Generate adaptive denoising schedule.

        Reliable positions get fewer steps. Unreliable get more.
        Returns list of (position_indices) for each denoising step.
        """
        classes = self.classify_positions()
        reliable = set(classes["reliable"])
        unreliable = set(classes["unreliable"])

        schedule = []
        for step in range(total_steps):
            # Early steps: denoise reliable + some unreliable
            # Late steps: focus on unreliable
            progress = step / total_steps
            if progress < 0.3:
                active = list(range(self.n_positions))  # denoise all
            elif progress < 0.7:
                active = list(unreliable) + list(reliable)[:int(len(reliable) * 0.3)]
            else:
                active = list(unreliable)  # only unreliable

            schedule.append(active)

        return schedule

    def plot_reliability(self, save_path: str = "results/polar_reliability.png"):
        """Plot the reliability heatmap R(i, t)."""
        import matplotlib.pyplot as plt

        R = self.get_reliability_matrix()
        fig, ax = plt.subplots(figsize=(12, 6))
        im = ax.imshow(R.T, aspect="auto", cmap="viridis", origin="lower")
        ax.set_xlabel("Token Position")
        ax.set_ylabel("Denoising Step (early → late)")
        ax.set_title("Position Reliability Matrix: R(position, step)")
        plt.colorbar(im, ax=ax, label="Accuracy")
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()


class AdaptiveDenoiser:
    """Use polar analysis to guide denoising with adaptive schedules."""

    def __init__(self, model, analyzer: PolarAnalyzer):
        self.model = model
        self.analyzer = analyzer

    @torch.no_grad()
    def generate_adaptive(self, shape: tuple, device: str = "cuda",
                          temperature: float = 1.0) -> torch.Tensor:
        """Generate with position-adaptive denoising schedule."""
        self.model.eval()
        B, T = shape
        mask_id = getattr(self.model, "mask_token_id", 256)

        # Start from all MASK
        x = torch.full(shape, mask_id, device=device, dtype=torch.long)
        n_steps = self.model.n_timesteps

        schedule = self.analyzer.get_adaptive_schedule(n_steps)

        for t_idx in range(n_steps - 1, -1, -1):
            t = torch.full((B,), t_idx, device=device, dtype=torch.long)
            logits = self.model.forward(x, t) / temperature
            probs = F.softmax(logits, dim=-1)

            active_positions = schedule[t_idx]
            if not active_positions:
                continue

            for pos in active_positions:
                if pos >= T:
                    continue
                masked = x[:, pos] == mask_id
                if masked.sum() > 0:
                    new_tokens = torch.multinomial(probs[masked, pos], num_samples=1).squeeze(-1)
                    x[masked, pos] = new_tokens

        # Fill remaining
        still_masked = (x == mask_id)
        if still_masked.sum() > 0:
            logits = self.model.forward(x, torch.zeros(B, device=device, dtype=torch.long))
            x[still_masked] = logits[still_masked].argmax(dim=-1)

        return x
