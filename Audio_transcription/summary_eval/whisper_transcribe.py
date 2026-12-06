"""Transcribe an AMI split with a fine-tuned Whisper checkpoint.

The result retains meeting and timing metadata so it can be grouped into
exactly the same summary windows used by the from-scratch ASR evaluation.
"""

import numpy as np
import torch
from tqdm.auto import tqdm

from asr.text import normalize_text

from .transcripts import Utterance


def load_finetuned_whisper(checkpoint_dir: str, device: torch.device):
    """Load a local Hugging Face Whisper checkpoint without contacting the Hub."""
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(
        checkpoint_dir, language="english", task="transcribe", local_files_only=True
    )
    model = WhisperForConditionalGeneration.from_pretrained(
        checkpoint_dir, local_files_only=True
    ).to(device).eval()
    model.generation_config.language = "english"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None
    if device.type == "cuda":
        model.half()
    return model, processor


def transcribe_whisper_split(
    model,
    processor,
    hf_split,
    batch_size: int = 16,
    num_beams: int = 1,
) -> list[Utterance]:
    """Decode every readable 16 kHz AMI clip and retain its original metadata."""
    first_parameter = next(model.parameters())
    device = first_parameter.device
    model_dtype = first_parameter.dtype
    utterances = []

    for start in tqdm(range(0, len(hf_split), batch_size), desc="Transcribing (Whisper)"):
        items, arrays = [], []
        for index in range(start, min(start + batch_size, len(hf_split))):
            try:
                item = hf_split[index]
                audio = item["audio"]
                array = np.asarray(audio["array"], dtype=np.float32)
                sample_rate = int(audio["sampling_rate"])
            except Exception:
                continue
            if array.size and sample_rate == 16000 and normalize_text(item["text"]):
                items.append(item)
                arrays.append(array)
        if not arrays:
            continue

        features = processor.feature_extractor(
            arrays, sampling_rate=16000, return_tensors="pt"
        ).input_features.to(device, dtype=model_dtype)
        generated = model.generate(input_features=features, num_beams=num_beams)
        hypotheses = processor.batch_decode(generated, skip_special_tokens=True)

        for item, hypothesis in zip(items, hypotheses):
            reference = normalize_text(item["text"])
            utterances.append(
                Utterance(
                    meeting_id=item["meeting_id"],
                    begin_time=float(item["begin_time"]),
                    end_time=float(item["end_time"]),
                    reference=reference,
                    hypothesis=normalize_text(hypothesis),
                )
            )
    return utterances
