"""Training loop for the joint CTC / attention model."""

import math
import os
import random

import numpy as np
import torch
from tqdm.auto import tqdm

from .checkpoint import TrainingState, load_checkpoint, save_checkpoint
from .config import ExperimentConfig
from .data import SpeechBatch
from .features import LogMelFrontend, SpecAugment
from .losses import JointCTCAttentionLoss, LossBreakdown
from .model import JointCTCAttentionModel
from .scheduler import warmup_cosine_schedule
from .text import Tokenizer
from .validation import ValidationResult, run_validation


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Trainer:
    """Owns the optimization state and the train / validate / checkpoint cycle.

    `train_loader` must use a LengthBucketBatchSampler so that resuming can
    skip the batches already seen in a partially finished epoch.
    """

    def __init__(
        self,
        model: JointCTCAttentionModel,
        tokenizer: Tokenizer,
        train_loader,
        val_loader,
        config: ExperimentConfig,
        checkpoint_dir: str,
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.train_cfg = config.train
        self.use_amp = self.train_cfg.use_amp and device.type == "cuda"

        self.frontend = LogMelFrontend(config.features).to(device)
        self.spec_augment = SpecAugment(config.spec_augment).to(device)
        self.criterion = JointCTCAttentionLoss(
            self.train_cfg.ctc_weight, self.train_cfg.label_smoothing
        )
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.train_cfg.peak_lr,
            betas=(0.9, 0.98),
            weight_decay=self.train_cfg.weight_decay,
        )
        self.train_loader.batch_sampler.set_epoch(0)
        batches_per_epoch = len(self.train_loader.batch_sampler)
        steps_per_epoch = math.ceil(batches_per_epoch / self.train_cfg.grad_accum_steps)
        self.scheduler = warmup_cosine_schedule(
            self.optimizer,
            self.train_cfg.warmup_steps,
            steps_per_epoch * self.train_cfg.epochs,
            self.train_cfg.min_lr_ratio,
        )
        self.scaler = torch.amp.GradScaler(device.type, enabled=self.use_amp)

        self.state = TrainingState()
        self.last_path = os.path.join(checkpoint_dir, "last.pt")
        self.best_path = os.path.join(checkpoint_dir, "best.pt")
        self.history: list[dict] = []

    # ---- checkpointing -------------------------------------------------

    def _components(self) -> dict:
        return {
            "model": self.model,
            "optimizer": self.optimizer,
            "scheduler": self.scheduler,
            "scaler": self.scaler,
        }

    def _save(self, path: str) -> None:
        save_checkpoint(path, self._components(), self.state, self.config.to_dict())

    def resume_if_available(self) -> bool:
        if not os.path.exists(self.last_path):
            print("No checkpoint found; starting from scratch.")
            return False
        self.state = load_checkpoint(self.last_path, self._components(), self.device)
        print(
            f"Resumed from {self.last_path}: epoch {self.state.epoch}, "
            f"batch {self.state.batch_in_epoch}, best WER {self.state.best_wer:.4f}"
        )
        return True

    # ---- training ------------------------------------------------------

    def _forward_loss(self, batch: SpeechBatch) -> LossBreakdown:
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.use_amp):
            feats, feat_lengths = self.frontend(batch.waveforms, batch.sample_lengths)
            feats = self.spec_augment(feats, feat_lengths)
            output = self.model(feats, feat_lengths, batch.decoder_inputs)
            return self.criterion(output, batch)

    def _optimizer_step(self) -> None:
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.train_cfg.grad_clip_norm)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        self.scheduler.step()
        self.state.global_step += 1

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        self.spec_augment.train()
        start_batch = self.state.batch_in_epoch
        sampler = self.train_loader.batch_sampler
        sampler.set_epoch(epoch, start_batch)

        running = {"total": 0.0, "ctc": 0.0, "attention": 0.0}
        epoch_loss, epoch_batches, micro_steps = 0.0, 0, 0
        progress = tqdm(
            self.train_loader, desc=f"Epoch {epoch + 1}", initial=start_batch,
            total=start_batch + len(sampler),
        )
        for batch_index, batch in enumerate(progress, start=start_batch):
            if batch is None:
                continue
            losses = self._forward_loss(batch.to(self.device))
            self.scaler.scale(losses.total / self.train_cfg.grad_accum_steps).backward()
            micro_steps += 1
            if micro_steps % self.train_cfg.grad_accum_steps == 0:
                self._optimizer_step()

            for name in running:
                running[name] += getattr(losses, name).item()
            epoch_loss += losses.total.item()
            epoch_batches += 1
            self.state.batch_in_epoch = batch_index + 1

            if epoch_batches % self.train_cfg.log_every_steps == 0:
                averages = {k: v / self.train_cfg.log_every_steps for k, v in running.items()}
                progress.set_postfix(
                    loss=f"{averages['total']:.3f}", ctc=f"{averages['ctc']:.3f}",
                    att=f"{averages['attention']:.3f}",
                    lr=f"{self.scheduler.get_last_lr()[0]:.2e}",
                )
                running = dict.fromkeys(running, 0.0)
            if epoch_batches % self.train_cfg.save_every_steps == 0:
                self._save(self.last_path)
        return epoch_loss / max(1, epoch_batches)

    def validate(self) -> ValidationResult:
        return run_validation(
            self.model, self.frontend, self.criterion, self.tokenizer,
            self.val_loader, self.device, self.use_amp,
        )

    def fit(self) -> list[dict]:
        seed_everything(self.train_cfg.seed)
        self.resume_if_available()
        for epoch in range(self.state.epoch, self.train_cfg.epochs):
            train_loss = self.train_epoch(epoch)
            result = self.validate()

            self.state.epoch = epoch + 1
            self.state.batch_in_epoch = 0
            improved = result.attention_wer.wer < self.state.best_wer
            if improved:
                self.state.best_wer = result.attention_wer.wer
                self._save(self.best_path)
            self._save(self.last_path)

            self._report(epoch, train_loss, result, improved)
        return self.history

    def _report(
        self, epoch: int, train_loss: float, result: ValidationResult, improved: bool
    ) -> None:
        self.history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": result.loss,
            "val_wer": result.attention_wer.wer,
            "val_ctc_wer": result.ctc_wer.wer,
        })
        print(
            f"Epoch {epoch + 1}: train loss {train_loss:.4f} | val loss {result.loss:.4f} | "
            f"val WER {result.attention_wer.wer:.4f} (CTC greedy {result.ctc_wer.wer:.4f})"
            + ("  -> new best, saved best.pt" if improved else "")
        )
        for reference, hypothesis in result.examples[:3]:
            print(f"   REF: {reference}\n   HYP: {hypothesis}")
