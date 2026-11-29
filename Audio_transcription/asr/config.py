"""Hyperparameter containers for the from-scratch ASR pipeline.

Defaults are sized for a single Colab T4 (16 GB) with mixed precision.
"""

from dataclasses import asdict, dataclass, field


@dataclass
class FeatureConfig:
    sample_rate: int = 16000
    n_mels: int = 80
    n_fft: int = 400
    hop_length: int = 160


@dataclass
class SpecAugmentConfig:
    num_freq_masks: int = 2
    max_freq_width: int = 27
    num_time_masks: int = 5
    # Each time mask is at most this fraction of the utterance length.
    max_time_ratio: float = 0.05


@dataclass
class ModelConfig:
    d_model: int = 256
    num_heads: int = 4
    encoder_layers: int = 12
    decoder_layers: int = 6
    ff_multiplier: int = 4
    conv_kernel_size: int = 31
    dropout: float = 0.1


@dataclass
class DataConfig:
    min_seconds: float = 0.3
    max_seconds: float = 20.0
    # Total padded audio per batch; batches hold many short or few long clips.
    max_batch_seconds: float = 200.0
    num_workers: int = 2
    # Fixed validation subset used for per-epoch real WER.
    val_wer_subset: int = 1000


@dataclass
class TrainConfig:
    epochs: int = 40
    peak_lr: float = 1e-3
    warmup_steps: int = 4000
    min_lr_ratio: float = 0.02
    weight_decay: float = 1e-3
    grad_clip_norm: float = 1.0
    grad_accum_steps: int = 1
    ctc_weight: float = 0.3
    label_smoothing: float = 0.1
    use_amp: bool = True
    save_every_steps: int = 500
    log_every_steps: int = 100
    seed: int = 1234


@dataclass
class ExperimentConfig:
    features: FeatureConfig = field(default_factory=FeatureConfig)
    spec_augment: SpecAugmentConfig = field(default_factory=SpecAugmentConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict:
        return asdict(self)
