"""Attention beam search with length normalization and CTC rescoring.

All live hypotheses of one utterance are scored in a single decoder call.
Finished hypotheses are re-ranked by a weighted sum of attention and CTC
log-probabilities, which penalizes outputs that drop or repeat words.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..model import EncoderOutput, JointCTCAttentionModel
from ..text import BLANK_ID, EOS_ID, PAD_ID, SOS_ID
from .greedy import max_decode_length


@dataclass
class BeamSearchConfig:
    beam_size: int = 10
    ctc_weight: float = 0.3
    # Exponent on hypothesis length; 0 disables length normalization.
    length_penalty: float = 1.0


def _select_utterance(encoder_output: EncoderOutput, index: int) -> EncoderOutput:
    length = int(encoder_output.lengths[index])
    return EncoderOutput(
        memory=encoder_output.memory[index : index + 1, :length],
        lengths=encoder_output.lengths[index : index + 1],
        padding_mask=encoder_output.padding_mask[index : index + 1, :length],
    )


def _expand(encoder_output: EncoderOutput, count: int) -> EncoderOutput:
    return EncoderOutput(
        memory=encoder_output.memory.expand(count, -1, -1),
        lengths=encoder_output.lengths.expand(count),
        padding_mask=encoder_output.padding_mask.expand(count, -1),
    )


def ctc_sequence_scores(
    ctc_log_probs: torch.Tensor, hypotheses: list[list[int]]
) -> torch.Tensor:
    """log P_ctc(hypothesis | audio) for each hypothesis of one utterance.

    ctc_log_probs: (T, vocab) for a single utterance. Impossible
    hypotheses (longer than the audio allows) score -inf.
    """
    count = len(hypotheses)
    frames = ctc_log_probs.size(0)
    lengths = torch.tensor([len(h) for h in hypotheses])
    targets = torch.full((count, max(1, int(lengths.max()))), PAD_ID, dtype=torch.long)
    for row, hypothesis in enumerate(hypotheses):
        targets[row, : len(hypothesis)] = torch.tensor(hypothesis, dtype=torch.long)

    negative_log_likelihood = F.ctc_loss(
        ctc_log_probs.float().cpu().unsqueeze(1).expand(-1, count, -1),
        targets,
        torch.full((count,), frames, dtype=torch.long),
        lengths,
        blank=BLANK_ID,
        reduction="none",
        zero_infinity=False,
    )
    return -negative_log_likelihood


@torch.no_grad()
def beam_search_single(
    model: JointCTCAttentionModel,
    encoder_output: EncoderOutput,
    ctc_log_probs: torch.Tensor,
    config: BeamSearchConfig,
) -> list[int]:
    """Decode one utterance (batch size 1) and return its best token ids."""
    device = encoder_output.memory.device
    hypotheses = torch.full((1, 1), SOS_ID, dtype=torch.long, device=device)
    scores = torch.zeros(1, device=device)
    finished: list[tuple[list[int], float]] = []

    for _ in range(max_decode_length(encoder_output)):
        count = hypotheses.size(0)
        logits = model.decode(hypotheses, _expand(encoder_output, count))[:, -1]
        log_probs = logits.float().log_softmax(dim=-1)
        log_probs[:, [PAD_ID, SOS_ID]] = float("-inf")

        vocab = log_probs.size(-1)
        candidates = (scores.unsqueeze(1) + log_probs).view(-1)
        top_scores, top_indices = candidates.topk(min(2 * config.beam_size, candidates.numel()))

        next_rows, next_tokens, next_scores = [], [], []
        for score, flat_index in zip(top_scores.tolist(), top_indices.tolist()):
            row, token = divmod(flat_index, vocab)
            if token == EOS_ID:
                finished.append((hypotheses[row, 1:].tolist(), score))
            else:
                next_rows.append(row)
                next_tokens.append(token)
                next_scores.append(score)
            if len(next_rows) == config.beam_size:
                break

        if len(finished) >= config.beam_size or not next_rows:
            break
        rows = torch.tensor(next_rows, device=device)
        new_tokens = torch.tensor(next_tokens, device=device).unsqueeze(1)
        hypotheses = torch.cat([hypotheses[rows], new_tokens], dim=1)
        scores = torch.tensor(next_scores, device=device)

    if not finished:
        finished = [(h[1:], s) for h, s in zip(hypotheses.tolist(), scores.tolist())]
    return _rerank(finished, ctc_log_probs, config)


def _rerank(
    finished: list[tuple[list[int], float]],
    ctc_log_probs: torch.Tensor,
    config: BeamSearchConfig,
) -> list[int]:
    token_lists = [tokens for tokens, _ in finished]
    attention_scores = torch.tensor([score for _, score in finished])
    combined = attention_scores
    if config.ctc_weight > 0:
        ctc_scores = ctc_sequence_scores(ctc_log_probs, token_lists)
        combined = (1 - config.ctc_weight) * attention_scores + config.ctc_weight * ctc_scores
    # +1 counts the <eos> token, so empty hypotheses avoid division by zero.
    lengths = torch.tensor([len(tokens) + 1 for tokens in token_lists], dtype=torch.float)
    normalized = combined / lengths.pow(config.length_penalty)
    return token_lists[int(normalized.argmax())]


def beam_search(
    model: JointCTCAttentionModel,
    encoder_output: EncoderOutput,
    ctc_log_probs: torch.Tensor,
    config: BeamSearchConfig = BeamSearchConfig(),
) -> list[list[int]]:
    """Beam search over a batch, one utterance at a time."""
    results = []
    for index in range(encoder_output.memory.size(0)):
        length = int(encoder_output.lengths[index])
        results.append(
            beam_search_single(
                model,
                _select_utterance(encoder_output, index),
                ctc_log_probs[index, :length],
                config,
            )
        )
    return results
