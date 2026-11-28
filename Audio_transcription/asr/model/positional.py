import math

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """Adds fixed sine/cosine position signals to (B, T, d_model) inputs."""

    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        table = torch.zeros(max_len, d_model)
        table[:, 0::2] = torch.sin(position * div_term)
        table[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("table", table.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) > self.table.size(1):
            raise ValueError(
                f"Sequence length {x.size(1)} exceeds max_len {self.table.size(1)}"
            )
        return x + self.table[:, : x.size(1)].to(x.dtype)
