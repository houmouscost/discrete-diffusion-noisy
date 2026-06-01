"""MDLM: Masked Diffusion Language Models.

Based on Sahoo et al., 2024 "Masked Diffusion Language Models".
Uses log-linear noise schedule and masked diffusion process.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict
from src.models.transformer import TransformerBackbone


class MDLM(nn.Module):
    """Masked Diffusion Language Model."""

    def __init__(self, vocab_size: int, n_timesteps: int = 128,
                 mask_token_id: int = 256,
                 d_model: int = 384, n_heads: int = 6, n_layers: int = 6,
                 d_ff: int = 1536, dropout: float = 0.1, max_seq_len: int = 512):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_timesteps = n_timesteps
        self.mask_token_id = mask_token_id

        self.backbone = TransformerBackbone(
            vocab_size=vocab_size + 1,  # +1 for MASK
            d_model=d_model, n_heads=n_heads,
            n_layers=n_layers, d_ff=d_ff, dropout=dropout,
            max_seq_len=max_seq_len, causal=False,
        )

        # Time embedding
        self.time_emb = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        # Log-linear noise schedule parameters
        self.sigma_min = 1e-3
        self.sigma_max = 1.0

    def _sigma(self, t: torch.Tensor) -> torch.Tensor:
        """Log-linear noise schedule: sigma(t) = sigma_min * (sigma_max/sigma_min)^t."""
        log_ratio = math.log(self.sigma_max / self.sigma_min)
        return self.sigma_min * torch.exp(log_ratio * t)

    def _mask_probability(self, t: torch.Tensor) -> torch.Tensor:
        """Probability that a token is masked at time t.
        From continuous-time absorbing diffusion.
        """
        sigma = self._sigma(t)
        return 1.0 - torch.exp(-sigma)

    def _sinusoidal_embedding(self, t: torch.Tensor, dim: int) -> torch.Tensor:
        half_dim = dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device).float() * -emb)
        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)
        return torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)

    def q_sample(self, x_0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Forward masking process: mask tokens with probability p(t)."""
        B, S = x_0.shape
        mask_prob = self._mask_probability(t)  # (B,)
        mask = torch.rand(B, S, device=x_0.device) < mask_prob.unsqueeze(1)
        x_t = x_0.clone()
        x_t[mask] = self.mask_token_id
        return x_t

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Predict original tokens from masked input at time t."""
        # Time embedding
        t_norm = t.float() / self.n_timesteps  # normalize to [0, 1]
        t_emb = self._sinusoidal_embedding(t_norm.unsqueeze(-1), self.backbone.d_model)
        t_emb = self.time_emb(t_emb)

        logits = self.backbone(x_t)
        logits = logits + t_emb.unsqueeze(1)

        # Only predict for MASK tokens (return logits for full vocab, excluding MASK)
        return logits[:, :, :self.vocab_size]

    def compute_loss(self, x_0: torch.Tensor) -> Dict[str, torch.Tensor]:
        """MDLM training loss: predict x_0 from masked x_t."""
        B, S = x_0.shape
        # Sample continuous time, then discretize
        t = torch.randint(1, self.n_timesteps, (B,), device=x_0.device)
        x_t = self.q_sample(x_0, t)

        logits = self.forward(x_t, t)

        # Loss only on masked positions
        mask_positions = (x_t == self.mask_token_id)
        if mask_positions.sum() == 0:
            # All tokens might not be masked at low t; use all positions
            mask_positions = torch.ones_like(mask_positions)

        loss = F.cross_entropy(
            logits[mask_positions],
            x_0[mask_positions],
            ignore_index=0,
        )
        return {"loss": loss, "nll": loss.detach()}

    @torch.no_grad()
    def generate(self, shape: tuple, temperature: float = 1.0, device: str = "cuda") -> torch.Tensor:
        """Reverse masked diffusion: start from all MASK, denoise."""
        self.eval()
        B, T = shape
        x = torch.full(shape, self.mask_token_id, device=device, dtype=torch.long)

        for t_idx in range(self.n_timesteps - 1, -1, -1):
            t = torch.full((B,), t_idx, device=device, dtype=torch.long)
            logits = self.forward(x, t) / temperature

            # Only denoise positions that should be revealed at this step
            mask_prob_prev = self._mask_probability(
                torch.tensor([max(t_idx - 1, 0) / self.n_timesteps], device=device))
            mask_prob_curr = self._mask_probability(t.float() / self.n_timesteps)

            # Unmask probability increases as t decreases
            unmask_prob = (mask_prob_curr - mask_prob_prev) / mask_prob_curr.clamp(min=1e-8)
            unmask_prob = unmask_prob.item()

            masked_positions = (x == self.mask_token_id)
            if masked_positions.sum() == 0:
                break

            # Decide which masked tokens to reveal
            reveal = torch.rand(B, T, device=device) < unmask_prob
            update = masked_positions & reveal

            if update.sum() > 0:
                probs = F.softmax(logits, dim=-1)
                new_tokens = torch.multinomial(
                    probs[update], num_samples=1).squeeze(-1)
                x[update] = new_tokens

        # Fill any remaining MASK tokens
        still_masked = (x == self.mask_token_id)
        if still_masked.sum() > 0:
            logits = self.forward(x, torch.zeros(B, device=device, dtype=torch.long))
            x[still_masked] = logits[still_masked].argmax(dim=-1)

        return x

    def get_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
