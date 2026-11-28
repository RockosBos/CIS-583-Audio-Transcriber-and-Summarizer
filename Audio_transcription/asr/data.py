"""AMI loading, filtering, length-bucketed batching and collation."""

from dataclasses import dataclass, fields

import numpy as np
import torch
import torchaudio
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, Sampler

from .config import DataConfig
from .text import EOS_ID, PAD_ID, SOS_ID, Tokenizer, normalize_text

AMI_DATASET = "edinburghcstr/ami"
TARGET_SAMPLE_RATE = 16000


def load_ami_split(split: str, config: DataConfig, subset: str = "ihm"):
    """Download one AMI split and drop clips that are too short, too long or silent."""
    from datasets import load_dataset

    dataset = load_dataset(AMI_DATASET, subset, split=split)
    return filter_utterances(dataset, config)


def filter_utterances(dataset, config: DataConfig):
    """Filter on metadata columns only, so no audio is decoded."""

    def keep(begins, ends, texts):
        return [
            config.min_seconds <= end - begin <= config.max_seconds
            and bool(normalize_text(text))
            for begin, end, text in zip(begins, ends, texts)
        ]

    return dataset.filter(
        keep, input_columns=["begin_time", "end_time", "text"], batched=True
    )


class AmiSpeechDataset(Dataset):
    """Yields (waveform, normalized transcript); returns None for unreadable audio."""

    def __init__(self, hf_dataset) -> None:
        self.hf_dataset = hf_dataset
        begins = np.asarray(list(hf_dataset["begin_time"]), dtype=np.float64)
        ends = np.asarray(list(hf_dataset["end_time"]), dtype=np.float64)
        self.durations = ends - begins

    def __len__(self) -> int:
        return len(self.hf_dataset)

    def __getitem__(self, index: int):
        item = self.hf_dataset[int(index)]
        try:
            audio = item["audio"]
            waveform = torch.as_tensor(np.asarray(audio["array"]), dtype=torch.float32)
            sample_rate = int(audio["sampling_rate"])
        except Exception:
            return None
        if waveform.numel() == 0:
            return None
        if sample_rate != TARGET_SAMPLE_RATE:
            waveform = torchaudio.functional.resample(
                waveform, sample_rate, TARGET_SAMPLE_RATE
            )
        return waveform, normalize_text(item["text"])


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Groups clips of similar duration so batches carry little padding.

    Each batch holds as many clips as fit in `max_batch_seconds` of padded
    audio. Order is deterministic for a given (seed, epoch), which lets a
    resumed run skip exactly the batches it already trained on.
    """

    def __init__(
        self,
        durations,
        max_batch_seconds: float,
        shuffle: bool = True,
        seed: int = 0,
        length_noise: float = 0.1,
    ) -> None:
        self.durations = np.asarray(durations, dtype=np.float64)
        self.max_batch_seconds = max_batch_seconds
        self.shuffle = shuffle
        self.seed = seed
        self.length_noise = length_noise
        self.epoch = 0
        self.start_batch = 0
        self._cache: tuple[int, list[list[int]]] | None = None

    def set_epoch(self, epoch: int, start_batch: int = 0) -> None:
        self.epoch = epoch
        self.start_batch = start_batch

    def _batches(self) -> list[list[int]]:
        if self._cache is not None and self._cache[0] == self.epoch:
            return self._cache[1]
        rng = np.random.default_rng(self.seed + self.epoch)
        sort_keys = self.durations
        if self.shuffle:
            # Jitter lengths so batch composition changes between epochs.
            noise = rng.uniform(-self.length_noise, self.length_noise, len(sort_keys))
            sort_keys = sort_keys * (1.0 + noise)

        batches, current, current_max = [], [], 0.0
        for index in np.argsort(sort_keys, kind="stable"):
            duration = self.durations[index]
            longest = max(current_max, duration)
            if current and longest * (len(current) + 1) > self.max_batch_seconds:
                batches.append(current)
                current, longest = [], duration
            current.append(int(index))
            current_max = longest
        if current:
            batches.append(current)
        if self.shuffle:
            rng.shuffle(batches)

        self._cache = (self.epoch, batches)
        return batches

    def __iter__(self):
        yield from self._batches()[self.start_batch :]

    def __len__(self) -> int:
        return max(0, len(self._batches()) - self.start_batch)


@dataclass
class SpeechBatch:
    waveforms: torch.Tensor  # (B, samples)
    sample_lengths: torch.Tensor  # (B,)
    decoder_inputs: torch.Tensor  # (B, L+1) starting with <sos>
    decoder_targets: torch.Tensor  # (B, L+1) ending with <eos>
    ctc_targets: torch.Tensor  # (B, L) token ids without specials
    target_lengths: torch.Tensor  # (B,) L per utterance
    texts: list[str]

    def to(self, device: torch.device) -> "SpeechBatch":
        moved = {
            f.name: getattr(self, f.name).to(device, non_blocking=True)
            if isinstance(getattr(self, f.name), torch.Tensor)
            else getattr(self, f.name)
            for f in fields(self)
        }
        return SpeechBatch(**moved)


class SpeechCollator:
    """Pads raw waveforms and builds decoder / CTC targets for one batch."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self.tokenizer = tokenizer

    def __call__(self, items) -> SpeechBatch | None:
        waves, texts, token_lists = [], [], []
        for item in items:
            if item is None:
                continue
            waveform, text = item
            token_ids = self.tokenizer.encode(text)
            if not token_ids:
                continue
            waves.append(waveform)
            texts.append(text)
            token_lists.append(torch.tensor(token_ids, dtype=torch.long))
        if not waves:
            return None

        sos = torch.tensor([SOS_ID])
        eos = torch.tensor([EOS_ID])
        return SpeechBatch(
            waveforms=pad_sequence(waves, batch_first=True),
            sample_lengths=torch.tensor([w.numel() for w in waves]),
            decoder_inputs=pad_sequence(
                [torch.cat([sos, t]) for t in token_lists],
                batch_first=True,
                padding_value=PAD_ID,
            ),
            decoder_targets=pad_sequence(
                [torch.cat([t, eos]) for t in token_lists],
                batch_first=True,
                padding_value=PAD_ID,
            ),
            ctc_targets=pad_sequence(token_lists, batch_first=True, padding_value=PAD_ID),
            target_lengths=torch.tensor([len(t) for t in token_lists]),
            texts=texts,
        )


def make_loader(
    dataset: AmiSpeechDataset,
    sampler: LengthBucketBatchSampler,
    collator: SpeechCollator,
    num_workers: int,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
