"""Batch preparation for Whisper fine-tuning.

Log-Mel features are computed per batch instead of being stored, because
precomputing 30 s Whisper inputs for all of AMI would need ~100 GB.
"""

import numpy as np
import torch

from ..text import normalize_text

WHISPER_SAMPLE_RATE = 16000
IGNORE_INDEX = -100


def whisper_target_text(text: str) -> str:
    """AMI's normalized transcript in lowercase, closer to Whisper's pretraining text."""
    return normalize_text(text).lower()


class WhisperCollator:
    def __init__(self, processor) -> None:
        self.processor = processor
        self.decoder_start_id = processor.tokenizer.convert_tokens_to_ids(
            "<|startoftranscript|>"
        )

    def __call__(self, items: list[dict]) -> dict[str, torch.Tensor]:
        arrays, texts = [], []
        for item in items:
            try:
                audio = item["audio"]
                array = np.asarray(audio["array"], dtype=np.float32)
            except Exception:
                continue
            if array.size == 0 or int(audio["sampling_rate"]) != WHISPER_SAMPLE_RATE:
                continue
            arrays.append(array)
            texts.append(whisper_target_text(item["text"]))
        if not arrays:
            raise ValueError("Batch contained no readable 16 kHz audio")

        features = self.processor.feature_extractor(
            arrays, sampling_rate=WHISPER_SAMPLE_RATE, return_tensors="pt"
        ).input_features
        tokenized = self.processor.tokenizer(texts, padding=True, return_tensors="pt")
        labels = tokenized.input_ids.masked_fill(tokenized.attention_mask.ne(1), IGNORE_INDEX)
        # The model prepends <|startoftranscript|> itself; drop the tokenizer's copy.
        if (labels[:, 0] == self.decoder_start_id).all():
            labels = labels[:, 1:]
        return {"input_features": features, "labels": labels}
