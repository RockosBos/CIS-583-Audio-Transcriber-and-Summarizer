"""Padding and causal mask helpers shared by the model, features and losses."""

import torch


def lengths_to_padding_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    """(B,) lengths -> (B, max_len) bool mask that is True at padded positions."""
    positions = torch.arange(max_len, device=lengths.device).unsqueeze(0)
    return positions >= lengths.unsqueeze(1)


def causal_mask(size: int, device: torch.device) -> torch.Tensor:
    """(size, size) bool mask that is True where attention is NOT allowed."""
    return torch.triu(torch.ones(size, size, dtype=torch.bool, device=device), diagonal=1)
