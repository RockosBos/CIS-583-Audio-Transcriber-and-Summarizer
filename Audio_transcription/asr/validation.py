"""Per-epoch validation: teacher-forced loss plus real (free-running) WER."""

from dataclasses import dataclass

import torch
from tqdm.auto import tqdm

from .decoding import attention_greedy_decode, ctc_greedy_decode
from .features import LogMelFrontend
from .losses import JointCTCAttentionLoss
from .metrics import WerResult, compute_wer
from .model import JointCTCAttentionModel
from .text import Tokenizer


@dataclass
class ValidationResult:
    loss: float
    attention_wer: WerResult  # used for checkpoint selection
    ctc_wer: WerResult
    examples: list[tuple[str, str]]


@torch.no_grad()
def run_validation(
    model: JointCTCAttentionModel,
    frontend: LogMelFrontend,
    criterion: JointCTCAttentionLoss,
    tokenizer: Tokenizer,
    loader,
    device: torch.device,
    use_amp: bool,
    num_examples: int = 5,
) -> ValidationResult:
    """One pass over `loader`; the encoder output is shared by loss and both decoders."""
    model.eval()
    total_loss, num_batches = 0.0, 0
    references, attention_hyps, ctc_hyps = [], [], []

    for batch in tqdm(loader, desc="Validating", leave=False):
        if batch is None:
            continue
        batch = batch.to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            feats, feat_lengths = frontend(batch.waveforms, batch.sample_lengths)
            output = model(feats, feat_lengths, batch.decoder_inputs)
            total_loss += criterion(output, batch).total.item()
            attention_tokens = attention_greedy_decode(model, output.encoder)
        ctc_log_probs = output.ctc_logits.float().log_softmax(dim=-1)
        ctc_tokens = ctc_greedy_decode(ctc_log_probs, output.encoder.lengths)

        num_batches += 1
        references += batch.texts
        attention_hyps += [tokenizer.decode(t) for t in attention_tokens]
        ctc_hyps += [tokenizer.decode(t) for t in ctc_tokens]

    return ValidationResult(
        loss=total_loss / max(1, num_batches),
        attention_wer=compute_wer(references, attention_hyps),
        ctc_wer=compute_wer(references, ctc_hyps),
        examples=list(zip(references, attention_hyps))[:num_examples],
    )
