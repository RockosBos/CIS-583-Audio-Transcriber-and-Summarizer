"""Joint CTC + label-smoothed attention loss."""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import SpeechBatch
from .model import ModelOutput
from .text import BLANK_ID, PAD_ID


@dataclass
class LossBreakdown:
    total: torch.Tensor
    ctc: torch.Tensor
    attention: torch.Tensor


class JointCTCAttentionLoss(nn.Module):
    """total = ctc_weight * CTC + (1 - ctc_weight) * attention cross-entropy."""

    def __init__(self, ctc_weight: float = 0.3, label_smoothing: float = 0.1) -> None:
        super().__init__()
        if not 0.0 <= ctc_weight <= 1.0:
            raise ValueError("ctc_weight must be in [0, 1]")
        self.ctc_weight = ctc_weight
        self.label_smoothing = label_smoothing

    def forward(self, output: ModelOutput, batch: SpeechBatch) -> LossBreakdown:
        # CTC is numerically fragile in fp16, so it always runs in float32.
        # "mean" divides by target length, putting CTC on the same per-token
        # scale as the cross-entropy term.
        log_probs = output.ctc_logits.float().log_softmax(dim=-1).transpose(0, 1)
        ctc = F.ctc_loss(
            log_probs,
            batch.ctc_targets,
            output.encoder.lengths,
            batch.target_lengths,
            blank=BLANK_ID,
            reduction="mean",
            zero_infinity=True,
        )

        logits = output.attention_logits.float()
        attention = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            batch.decoder_targets.reshape(-1),
            ignore_index=PAD_ID,
            label_smoothing=self.label_smoothing,
        )

        total = self.ctc_weight * ctc + (1.0 - self.ctc_weight) * attention
        return LossBreakdown(total=total, ctc=ctc, attention=attention)
