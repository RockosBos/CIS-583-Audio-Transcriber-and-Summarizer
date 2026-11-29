"""Joint CTC / attention encoder-decoder speech recognizer."""

from dataclasses import dataclass

import torch
import torch.nn as nn

from ..config import ModelConfig
from .conformer import ConformerEncoder
from .decoder import TransformerDecoder


@dataclass
class EncoderOutput:
    memory: torch.Tensor  # (B, T', d_model)
    lengths: torch.Tensor  # (B,)
    padding_mask: torch.Tensor  # (B, T') True at padding


@dataclass
class ModelOutput:
    encoder: EncoderOutput
    ctc_logits: torch.Tensor  # (B, T', vocab)
    attention_logits: torch.Tensor  # (B, L, vocab)


class JointCTCAttentionModel(nn.Module):
    """Conformer encoder with two heads: a CTC classifier and an attention decoder.

    The CTC head forces monotonic audio-text alignment during training,
    which reduces the attention decoder's skipped and repeated words, and
    its scores are reused to rescore beam-search hypotheses.
    """

    def __init__(self, vocab_size: int, n_mels: int, config: ModelConfig) -> None:
        super().__init__()
        self.encoder = ConformerEncoder(n_mels, config)
        self.ctc_head = nn.Linear(config.d_model, vocab_size)
        self.decoder = TransformerDecoder(vocab_size, config)

    def encode(self, feats: torch.Tensor, feat_lengths: torch.Tensor) -> EncoderOutput:
        memory, lengths, padding_mask = self.encoder(feats, feat_lengths)
        return EncoderOutput(memory, lengths, padding_mask)

    def ctc_log_probs(self, encoder_output: EncoderOutput) -> torch.Tensor:
        return self.ctc_head(encoder_output.memory).float().log_softmax(dim=-1)

    def decode(self, tokens: torch.Tensor, encoder_output: EncoderOutput) -> torch.Tensor:
        return self.decoder(
            tokens, encoder_output.memory, encoder_output.padding_mask
        )

    def forward(
        self,
        feats: torch.Tensor,
        feat_lengths: torch.Tensor,
        decoder_inputs: torch.Tensor,
    ) -> ModelOutput:
        encoder_output = self.encode(feats, feat_lengths)
        return ModelOutput(
            encoder=encoder_output,
            ctc_logits=self.ctc_head(encoder_output.memory),
            attention_logits=self.decode(decoder_inputs, encoder_output),
        )

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
