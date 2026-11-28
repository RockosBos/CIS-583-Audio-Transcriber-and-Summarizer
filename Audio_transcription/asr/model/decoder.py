"""Autoregressive Transformer decoder with target and memory padding masks."""

import math

import torch
import torch.nn as nn

from ..config import ModelConfig
from ..masks import causal_mask
from ..text import PAD_ID
from .positional import SinusoidalPositionalEncoding


class TransformerDecoder(nn.Module):
    def __init__(self, vocab_size: int, config: ModelConfig) -> None:
        super().__init__()
        d = config.d_model
        self.embedding = nn.Embedding(vocab_size, d, padding_idx=PAD_ID)
        self.embed_scale = math.sqrt(d)
        self.positional = SinusoidalPositionalEncoding(d)
        self.dropout = nn.Dropout(config.dropout)
        layer = nn.TransformerDecoderLayer(
            d,
            config.num_heads,
            dim_feedforward=d * config.ff_multiplier,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            # Pre-norm trains stably at the higher learning rates used with warmup.
            norm_first=True,
        )
        self.layers = nn.TransformerDecoder(
            layer, config.decoder_layers, norm=nn.LayerNorm(d)
        )
        self.output = nn.Linear(d, vocab_size)

    def forward(
        self,
        tokens: torch.Tensor,
        memory: torch.Tensor,
        memory_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        """tokens (B, L) starting with <sos> -> next-token logits (B, L, vocab)."""
        x = self.embedding(tokens) * self.embed_scale
        x = self.dropout(self.positional(x))
        x = self.layers(
            x,
            memory,
            tgt_mask=causal_mask(tokens.size(1), tokens.device),
            tgt_key_padding_mask=tokens == PAD_ID,
            memory_key_padding_mask=memory_padding_mask,
        )
        return self.output(x)
