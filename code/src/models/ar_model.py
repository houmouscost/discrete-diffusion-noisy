"""Autoregressive (GPT-style) language model baseline."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict
from src.models.transformer import TransformerBackbone


class ARModel(nn.Module):
    """Autoregressive language model (next-token prediction)."""

    def __init__(self, vocab_size: int, d_model: int = 384, n_heads: int = 6,
                 n_layers: int = 6, d_ff: int = 1536, dropout: float = 0.1,
                 max_seq_len: int = 512):
        super().__init__()
        self.backbone = TransformerBackbone(
            vocab_size=vocab_size, d_model=d_model, n_heads=n_heads,
            n_layers=n_layers, d_ff=d_ff, dropout=dropout,
            max_seq_len=max_seq_len, causal=True,
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Returns logits of shape (B, T, vocab_size)."""
        return self.backbone(input_ids)

    def compute_loss(self, input_ids: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Standard AR cross-entropy loss: predict next token."""
        logits = self.forward(input_ids[:, :-1])
        targets = input_ids[:, 1:]
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=0,
        )
        return {"loss": loss, "nll": loss.detach()}

    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, max_length: int = 256,
                 temperature: float = 1.0, top_k: int = 0) -> torch.Tensor:
        """Autoregressive generation."""
        self.eval()
        x = prompt.clone()
        for _ in range(max_length - x.size(1)):
            logits = self.forward(x)[:, -1, :] / temperature
            if top_k > 0:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            x = torch.cat([x, next_token], dim=1)
        return x

    def get_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
