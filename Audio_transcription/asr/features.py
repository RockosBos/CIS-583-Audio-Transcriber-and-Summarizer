"""Batched log-Mel feature extraction and SpecAugment, run on the GPU.

Computing features on the device (instead of per clip in the DataLoader)
removes the CPU bottleneck of the original notebook.
"""

import torch
import torch.nn as nn
import torchaudio

from .config import FeatureConfig, SpecAugmentConfig
from .masks import lengths_to_padding_mask


class LogMelFrontend(nn.Module):
    """Waveforms (B, samples) -> normalized log-Mel features (B, n_mels, frames)."""

    def __init__(self, config: FeatureConfig = FeatureConfig()) -> None:
        super().__init__()
        self.hop_length = config.hop_length
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=config.sample_rate,
            n_fft=config.n_fft,
            hop_length=config.hop_length,
            n_mels=config.n_mels,
        )

    def frame_lengths(self, sample_lengths: torch.Tensor) -> torch.Tensor:
        # MelSpectrogram uses center=True, which yields 1 + samples // hop frames.
        return sample_lengths // self.hop_length + 1

    @torch.no_grad()
    def forward(
        self, waveforms: torch.Tensor, sample_lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Feature math stays in float32 even when the caller uses autocast.
        with torch.autocast(device_type=waveforms.device.type, enabled=False):
            feats = self.mel(waveforms.float()).clamp_min(1e-10).log()
        frame_lengths = self.frame_lengths(sample_lengths).clamp_max(feats.size(-1))
        return normalize_per_utterance(feats, frame_lengths), frame_lengths


def normalize_per_utterance(feats: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Zero-mean, unit-variance per utterance and Mel bin, ignoring padding.

    Padded frames are set to 0, which after normalization equals the
    utterance mean, so padding no longer looks like loud audio.
    """
    valid = (~lengths_to_padding_mask(lengths, feats.size(-1))).unsqueeze(1).float()
    count = valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
    mean = (feats * valid).sum(dim=-1, keepdim=True) / count
    var = (((feats - mean) * valid) ** 2).sum(dim=-1, keepdim=True) / count
    return (feats - mean) / (var.sqrt() + 1e-5) * valid


class SpecAugment(nn.Module):
    """Frequency and time masking with per-utterance random masks.

    Time-mask width scales with each utterance's real length, so short
    clips are not wiped out and masks never land only on padding.
    """

    def __init__(self, config: SpecAugmentConfig = SpecAugmentConfig()) -> None:
        super().__init__()
        self.config = config

    @staticmethod
    def _band_mask(
        size: int, starts: torch.Tensor, widths: torch.Tensor
    ) -> torch.Tensor:
        """(B, num_masks) starts/widths -> (B, size) bool, True inside any band."""
        positions = torch.arange(size, device=starts.device).view(1, 1, -1)
        inside = (positions >= starts.unsqueeze(-1)) & (
            positions < (starts + widths).unsqueeze(-1)
        )
        return inside.any(dim=1)

    def forward(self, feats: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return feats
        batch, n_mels, frames = feats.shape
        cfg = self.config
        device = feats.device

        freq_widths = torch.randint(
            0, cfg.max_freq_width + 1, (batch, cfg.num_freq_masks), device=device
        )
        freq_starts = (
            torch.rand(batch, cfg.num_freq_masks, device=device)
            * (n_mels - freq_widths).clamp_min(1)
        ).long()
        freq_mask = self._band_mask(n_mels, freq_starts, freq_widths)

        max_time = (lengths.float() * cfg.max_time_ratio).clamp_min(1.0).unsqueeze(-1)
        time_widths = (
            torch.rand(batch, cfg.num_time_masks, device=device) * max_time
        ).long()
        time_starts = (
            torch.rand(batch, cfg.num_time_masks, device=device)
            * (lengths.unsqueeze(-1) - time_widths).clamp_min(1)
        ).long()
        time_mask = self._band_mask(frames, time_starts, time_widths)

        masked = freq_mask.unsqueeze(-1) | time_mask.unsqueeze(1)
        return feats.masked_fill(masked, 0.0)
