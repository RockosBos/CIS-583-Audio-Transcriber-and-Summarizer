"""Transcribe an AMI split with the trained from-scratch model, keeping clip metadata."""

import torch
from tqdm.auto import tqdm

from asr.config import FeatureConfig, ModelConfig
from asr.data import AmiSpeechDataset, LengthBucketBatchSampler, SpeechCollator
from asr.decoding import BeamSearchConfig
from asr.features import LogMelFrontend
from asr.inference import DecodeMethod, Transcriber
from asr.model import JointCTCAttentionModel
from asr.text import SentencePieceTokenizer

from .transcripts import Utterance


def load_trained_transcriber(
    checkpoint_path: str, tokenizer_path: str, device: torch.device
) -> Transcriber:
    """Rebuild the model from the config stored in the checkpoint and load its weights."""
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    saved = payload["config"]
    tokenizer = SentencePieceTokenizer(tokenizer_path)
    features = FeatureConfig(**saved["features"])
    model = JointCTCAttentionModel(tokenizer.vocab_size, features.n_mels, ModelConfig(**saved["model"]))
    model.load_state_dict(payload["model"])
    return Transcriber(model.to(device).eval(), LogMelFrontend(features).to(device), tokenizer, device)


def transcribe_split(
    transcriber: Transcriber,
    hf_split,
    method: DecodeMethod = "attention_greedy",
    beam_config: BeamSearchConfig = BeamSearchConfig(),
    max_batch_seconds: float = 200.0,
) -> list[Utterance]:
    """Decode every clip of `hf_split`; unreadable clips are skipped."""
    dataset = AmiSpeechDataset(hf_split)
    sampler = LengthBucketBatchSampler(dataset.durations, max_batch_seconds, shuffle=False)
    collator = SpeechCollator(transcriber.tokenizer)
    meeting_ids = list(hf_split["meeting_id"])
    begins = list(hf_split["begin_time"])
    ends = list(hf_split["end_time"])

    utterances = []
    for indices in tqdm(list(sampler), desc=f"Transcribing ({method})"):
        kept = [(i, item) for i, item in ((i, dataset[i]) for i in indices) if item is not None]
        # The collator drops clips whose text tokenizes to nothing; keep indices aligned.
        kept = [(i, item) for i, item in kept if transcriber.tokenizer.encode(item[1])]
        if not kept:
            continue
        batch = collator([item for _, item in kept])
        hypotheses = transcriber.transcribe(
            batch.waveforms, batch.sample_lengths, method, beam_config
        )
        for (index, (_, reference)), hypothesis in zip(kept, hypotheses):
            utterances.append(Utterance(
                meeting_id=meeting_ids[index],
                begin_time=float(begins[index]),
                end_time=float(ends[index]),
                reference=reference,
                hypothesis=hypothesis,
            ))
    return utterances
