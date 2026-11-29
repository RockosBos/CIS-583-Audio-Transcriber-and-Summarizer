"""Conformer encoder: convolutional subsampling followed by Conformer blocks.

Every block receives the padding mask, so padded frames never influence
real frames (the original notebook's encoder attended to padding).
"""

import math

import torch
import torch.nn as nn

from ..config import ModelConfig
from ..masks import lengths_to_padding_mask
from .positional import SinusoidalPositionalEncoding


class Conv2dSubsampling(nn.Module):
    """(B, n_mels, T) features -> (B, ~T/4, d_model) frames."""

    def __init__(self, n_mels: int, d_model: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, d_model, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.Conv2d(d_model, d_model, kernel_size=3, stride=2),
            nn.ReLU(),
        )
        reduced_mels = self.output_lengths(torch.tensor(n_mels)).item()
        self.projection = nn.Linear(d_model * reduced_mels, d_model)

    @staticmethod
    def output_lengths(lengths: torch.Tensor) -> torch.Tensor:
        # Two unpadded kernel-3 stride-2 convolutions: L -> (L - 1) // 2, twice.
        for _ in range(2):
            lengths = torch.div(lengths - 1, 2, rounding_mode="floor")
        return lengths

    def forward(
        self, feats: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.conv(feats.unsqueeze(1))  # (B, C, F', T')
        batch, channels, freq, time = x.shape
        x = x.permute(0, 3, 1, 2).reshape(batch, time, channels * freq)
        return self.projection(x), self.output_lengths(lengths).clamp(1, time)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, multiplier: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * multiplier),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * multiplier, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConvolutionModule(nn.Module):
    def __init__(self, d_model: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.pointwise_in = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.depthwise = nn.Conv1d(
            d_model, d_model, kernel_size, padding=kernel_size // 2, groups=d_model
        )
        self.batch_norm = nn.BatchNorm1d(d_model)
        self.pointwise_out = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        x = self.norm(x).transpose(1, 2)  # (B, d_model, T)
        x = nn.functional.glu(self.pointwise_in(x), dim=1)
        # Zero padding so the depthwise kernel sees the same values as at a true edge.
        x = x.masked_fill(padding_mask.unsqueeze(1), 0.0)
        x = nn.functional.silu(self.batch_norm(self.depthwise(x)))
        return self.dropout(self.pointwise_out(x)).transpose(1, 2)


class ConformerBlock(nn.Module):
    """Macaron feed-forward halves around self-attention and convolution."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        d = config.d_model
        self.ff_first = FeedForward(d, config.ff_multiplier, config.dropout)
        self.attn_norm = nn.LayerNorm(d)
        self.attention = nn.MultiheadAttention(
            d, config.num_heads, dropout=config.dropout, batch_first=True
        )
        self.attn_dropout = nn.Dropout(config.dropout)
        self.conv = ConvolutionModule(d, config.conv_kernel_size, config.dropout)
        self.ff_second = FeedForward(d, config.ff_multiplier, config.dropout)
        self.final_norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ff_first(x)
        h = self.attn_norm(x)
        h, _ = self.attention(
            h, h, h, key_padding_mask=padding_mask, need_weights=False
        )
        x = x + self.attn_dropout(h)
        x = x + self.conv(x, padding_mask)
        x = x + 0.5 * self.ff_second(x)
        return self.final_norm(x)


class ConformerEncoder(nn.Module):
    def __init__(self, n_mels: int, config: ModelConfig) -> None:
        super().__init__()
        self.subsampling = Conv2dSubsampling(n_mels, config.d_model)
        self.input_scale = math.sqrt(config.d_model)
        self.positional = SinusoidalPositionalEncoding(config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            ConformerBlock(config) for _ in range(config.encoder_layers)
        )

    def forward(
        self, feats: torch.Tensor, feat_lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (frames (B, T', d), lengths (B,), padding_mask (B, T'))."""
        x, lengths = self.subsampling(feats, feat_lengths)
        padding_mask = lengths_to_padding_mask(lengths, x.size(1))
        x = self.dropout(self.positional(x * self.input_scale))
        for block in self.blocks:
            x = block(x, padding_mask)
        return x, lengths, padding_mask
