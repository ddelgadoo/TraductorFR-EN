"""Máscaras de atención (True = posición permitida)."""
from __future__ import annotations

import torch


def padding_mask(ids: torch.Tensor, pad_id: int) -> torch.Tensor:
    """(B, n) -> (B, 1, 1, n); True = token real."""
    return (ids != pad_id).unsqueeze(1).unsqueeze(2)


def causal_mask(n: int) -> torch.Tensor:
    """(1, 1, n, n); el token i solo puede mirar las posiciones 0..i."""
    return torch.tril(torch.ones(n, n, dtype=torch.bool)).view(1, 1, n, n)
