"""Turn waveforms into text with a trained model and score whole datasets."""

from typing import Iterable, Literal

import torch
from tqdm.auto import tqdm

from .data import SpeechBatch
from .decoding import BeamSearchConfig, attention_greedy_decode, beam_search, ctc_greedy_decode
from .features import LogMelFrontend
from .metrics import WerResult, compute_wer
from .model import JointCTCAttentionModel
from .text import Tokenizer

DecodeMethod = Literal["attention_greedy", "ctc_greedy", "beam"]


class Transcriber:
    def __init__(
        self,
        model: JointCTCAttentionModel,
        frontend: LogMelFrontend,
        tokenizer: Tokenizer,
        device: torch.device,
        use_amp: bool = True,
    ) -> None:
        self.model = model
        self.frontend = frontend
        self.tokenizer = tokenizer
        self.device = device
        self.use_amp = use_amp and device.type == "cuda"

    @torch.no_grad()
    def transcribe(
        self,
        waveforms: torch.Tensor,
        sample_lengths: torch.Tensor,
        method: DecodeMethod = "attention_greedy",
        beam_config: BeamSearchConfig = BeamSearchConfig(),
    ) -> list[str]:
        self.model.eval()
        waveforms = waveforms.to(self.device)
        sample_lengths = sample_lengths.to(self.device)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.use_amp):
            feats, feat_lengths = self.frontend(waveforms, sample_lengths)
            encoder_output = self.model.encode(feats, feat_lengths)
            if method == "attention_greedy":
                token_lists = attention_greedy_decode(self.model, encoder_output)
            else:
                ctc_log_probs = self.model.ctc_log_probs(encoder_output)
                if method == "ctc_greedy":
                    token_lists = ctc_greedy_decode(ctc_log_probs, encoder_output.lengths)
                elif method == "beam":
                    token_lists = beam_search(
                        self.model, encoder_output, ctc_log_probs, beam_config
                    )
                else:
                    raise ValueError(f"Unknown decode method: {method}")
        return [self.tokenizer.decode(tokens) for tokens in token_lists]


def evaluate_wer(
    transcriber: Transcriber,
    batches: Iterable[SpeechBatch | None],
    method: DecodeMethod = "attention_greedy",
    beam_config: BeamSearchConfig = BeamSearchConfig(),
    show_progress: bool = True,
    num_examples: int = 5,
) -> tuple[WerResult, list[tuple[str, str]]]:
    """Decode every batch and return corpus WER plus a few (reference, hypothesis) pairs."""
    references, hypotheses = [], []
    for batch in tqdm(batches, desc=f"WER ({method})", disable=not show_progress):
        if batch is None:
            continue
        hypotheses += transcriber.transcribe(
            batch.waveforms, batch.sample_lengths, method, beam_config
        )
        references += batch.texts
    examples = list(zip(references, hypotheses))[:num_examples]
    return compute_wer(references, hypotheses), examples
