"""D3PM: Discrete Denoising Diffusion Probabilistic Models.

Implements both uniform and absorbing state transition matrices.
Based on Austin et al., 2021 "Structured Denoising Diffusion Models in Discrete State Spaces".
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
from src.models.transformer import TransformerBackbone


class D3PM(nn.Module):
    """D3PM with configurable transition matrices."""

    def __init__(self, vocab_size: int, n_timesteps: int = 256,
                 transition_type: str = "uniform", beta_schedule: str = "cosine",
                 beta_start: float = 0.0001, beta_end: float = 0.02,
                 d_model: int = 384, n_heads: int = 6, n_layers: int = 6,
                 d_ff: int = 1536, dropout: float = 0.1, max_seq_len: int = 512):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_timesteps = n_timesteps
        self.transition_type = transition_type

        self.backbone = TransformerBackbone(
            vocab_size=vocab_size, d_model=d_model, n_heads=n_heads,
            n_layers=n_layers, d_ff=d_ff, dropout=dropout,
            max_seq_len=max_seq_len, causal=False,
        )

        # Build transition matrices
        self.register_buffer("betas", self._build_beta_schedule(
            n_timesteps, beta_schedule, beta_start, beta_end))
        self.register_buffer("Q_bar", self._build_Q_bar())
        self.register_buffer("Q", self._build_Q())

        # Time embedding
        self.time_emb = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def _build_beta_schedule(self, T: int, schedule: str, beta_start: float, beta_end: float) -> torch.Tensor:
        if schedule == "linear":
            return torch.linspace(beta_start, beta_end, T)
        elif schedule == "cosine":
            steps = torch.arange(T + 1, dtype=torch.float64)
            f = torch.cos((steps / T) * math.pi * 0.5) ** 2
            alphas_bar = f / f[0]
            betas = 1.0 - (alphas_bar[1:] / alphas_bar[:-1])
            return torch.cat([betas[0].unsqueeze(0), betas[1:].clamp(0.0001, 0.999)]).float()
        raise ValueError(f"Unknown schedule: {schedule}")

    def _build_Q(self) -> torch.Tensor:
        """Single-step transition matrix Q of shape (V, V)."""
        if self.transition_type == "uniform":
            s = 0.01  # small uniform off-diagonal
            Q = torch.full((self.vocab_size, self.vocab_size), s / (self.vocab_size - 1))
            Q.fill_diagonal_(1.0 - s)
            return Q
        elif self.transition_type == "absorbing":
            Q = torch.zeros(self.vocab_size, self.vocab_size)
            for i in range(self.vocab_size):
                Q[i, i] = 1.0
                Q[i, self.vocab_size] = 1.0  # absorb to MASK token
                Q[i, i] = 0.0
            # Each token transitions to MASK with some probability
            # Handled via beta * Q in practice
            Q_abs = torch.eye(self.vocab_size)
            mask_col = torch.zeros(self.vocab_size, 1)
            Q_abs = torch.cat([Q_abs, mask_col], dim=1)
            # Simpler absorbing: token stays or becomes MASK
            Q = torch.zeros(self.vocab_size + 1, self.vocab_size + 1)
            for i in range(self.vocab_size):
                Q[i, i] = 1.0
                Q[i, self.vocab_size] = 1.0
                Q[i, i] = 0.0
            Q[self.vocab_size, self.vocab_size] = 1.0
            return Q[:self.vocab_size, :]
        raise ValueError(f"Unknown transition: {self.transition_type}")

    def _build_Q_bar(self) -> torch.Tensor:
        """Cumulative transition Q_bar_t = Q_1 * Q_2 * ... * Q_t.
        For uniform transitions: Q_bar_t = (1 - beta_t) * I + beta_t * K
        where K is the uniform matrix.
        """
        Q_bar = torch.eye(self.vocab_size).unsqueeze(0).repeat(self.n_timesteps, 1, 1)
        if self.transition_type == "uniform":
            for t in range(self.n_timesteps):
                alpha_t = 1.0 - self.betas[t]
                # Product of alphas up to t
                alpha_cum = torch.prod(1.0 - self.betas[:t+1])
                K = torch.ones(self.vocab_size, self.vocab_size) / self.vocab_size
                Q_bar[t] = alpha_cum * torch.eye(self.vocab_size) + (1 - alpha_cum) * K
        elif self.transition_type == "absorbing":
            alpha_cum = 1.0
            for t in range(self.n_timesteps):
                alpha_cum *= (1.0 - self.betas[t])
                Q_bar[t] = torch.eye(self.vocab_size) * alpha_cum
                # Remaining probability goes to absorbing state (handled in forward)
        return Q_bar

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Predict x_0 given noisy x_t and timestep t."""
        B, T = x_t.shape

        # Time embedding via sinusoidal
        t_emb = self._sinusoidal_embedding(t, self.backbone.d_model)
        t_emb = self.time_emb(t_emb)

        # Get transformer logits
        logits = self.backbone(x_t)

        # Add time conditioning (AdaLN-style)
        logits = logits + t_emb.unsqueeze(1)

        return logits

    def _sinusoidal_embedding(self, t: torch.Tensor, dim: int) -> torch.Tensor:
        half_dim = dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device).float() * -emb)
        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)
        return torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)

    def q_sample(self, x_0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Forward diffusion: sample x_t given x_0 and timestep t."""
        B, S = x_0.shape
        x_t = x_0.clone()
        for b in range(B):
            Q_t = self.Q_bar[t[b]]
            for s in range(S):
                probs = Q_t[x_0[b, s]]
                x_t[b, s] = torch.multinomial(probs, num_samples=1).item()
        return x_t

    def compute_loss(self, x_0: torch.Tensor) -> Dict[str, torch.Tensor]:
        """D3PM training loss: predict x_0 from x_t."""
        B, S = x_0.shape
        t = torch.randint(0, self.n_timesteps, (B,), device=x_0.device)
        x_t = self.q_sample(x_0, t)
        logits = self.forward(x_t, t)
        loss = F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            x_0.reshape(-1),
            ignore_index=0,
        )
        return {"loss": loss, "nll": loss.detach()}

    @torch.no_grad()
    def generate(self, shape: tuple, temperature: float = 1.0, device: str = "cuda") -> torch.Tensor:
        """Reverse diffusion sampling."""
        self.eval()
        B, T = shape
        # Start from uniform noise
        x = torch.randint(0, self.vocab_size, shape, device=device)

        for t_idx in reversed(range(self.n_timesteps)):
            t = torch.full((B,), t_idx, device=device, dtype=torch.long)
            logits = self.forward(x, t) / temperature
            probs = F.softmax(logits, dim=-1)
            # Sample new tokens
            x_new = torch.zeros_like(x)
            for s in range(T):
                x_new[:, s] = torch.multinomial(probs[:, s, :], num_samples=1).squeeze(-1)
            # Only update non-absorbed tokens (for absorbing) or all (for uniform)
            if self.transition_type == "absorbing":
                mask = (x == self.vocab_size)
                x = torch.where(mask, x_new, x)
            else:
                x = x_new
        return x

    def get_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
