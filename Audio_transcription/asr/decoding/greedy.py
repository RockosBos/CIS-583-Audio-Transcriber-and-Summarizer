"""Batched greedy decoders.

Unlike the original notebook's validation, the attention decoder here
feeds back its own predictions, so the WER matches real usage.
"""

import torch

from ..model import EncoderOutput, JointCTCAttentionModel
from ..text import BLANK_ID, EOS_ID, PAD_ID, SOS_ID, strip_special


def ctc_greedy_decode(log_probs: torch.Tensor, lengths: torch.Tensor) -> list[list[int]]:
    """Best path per frame, then collapse repeats and drop blanks."""
    best_paths = log_probs.argmax(dim=-1).cpu()
    results = []
    for path, length in zip(best_paths, lengths.cpu().tolist()):
        collapsed = torch.unique_consecutive(path[:length]).tolist()
        results.append([token for token in collapsed if token != BLANK_ID])
    return results


def max_decode_length(encoder_output: EncoderOutput, cap: int = 400) -> int:
    # CTC needs at least one encoder frame per token, so frames bound the length.
    return min(int(encoder_output.lengths.max()) + 1, cap)


@torch.no_grad()
def attention_greedy_decode(
    model: JointCTCAttentionModel,
    encoder_output: EncoderOutput,
    max_len: int | None = None,
) -> list[list[int]]:
    batch = encoder_output.memory.size(0)
    device = encoder_output.memory.device
    max_len = max_len or max_decode_length(encoder_output)

    tokens = torch.full((batch, 1), SOS_ID, dtype=torch.long, device=device)
    finished = torch.zeros(batch, dtype=torch.bool, device=device)
    for _ in range(max_len):
        logits = model.decode(tokens, encoder_output)[:, -1]
        logits[:, [PAD_ID, SOS_ID]] = float("-inf")
        next_tokens = logits.argmax(dim=-1).masked_fill(finished, PAD_ID)
        tokens = torch.cat([tokens, next_tokens.unsqueeze(1)], dim=1)
        finished |= next_tokens == EOS_ID
        if finished.all():
            break
    return [strip_special(sequence) for sequence in tokens.cpu().tolist()]
