"""Fine-tune a pretrained Whisper checkpoint on AMI and evaluate it.

Scoring uses the same normalization and WER code as the from-scratch
model, so the two numbers are directly comparable.
"""

import os
from dataclasses import dataclass

import numpy as np
import torch
from tqdm.auto import tqdm

from ..metrics import WerResult, compute_wer
from .collator import IGNORE_INDEX, WhisperCollator


@dataclass
class WhisperFinetuneConfig:
    model_name: str = "openai/whisper-small"
    output_dir: str = "/content/drive/MyDrive/asr_whisper"
    learning_rate: float = 1e-5
    warmup_steps: int = 500
    # About one pass over the filtered AMI training set at batch size 16.
    max_steps: int = 6000
    train_batch_size: int = 16
    eval_batch_size: int = 16
    grad_accum_steps: int = 1
    eval_steps: int = 1000
    save_steps: int = 1000
    logging_steps: int = 50
    generation_max_length: int = 225
    num_workers: int = 2
    fp16: bool = True


def load_whisper(model_name: str):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(model_name, language="english", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(model_name)
    model.generation_config.language = "english"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None
    return model, processor


def make_compute_metrics(processor):
    def compute_metrics(prediction) -> dict:
        label_ids = np.where(
            prediction.label_ids == IGNORE_INDEX,
            processor.tokenizer.pad_token_id,
            prediction.label_ids,
        )
        hypotheses = processor.batch_decode(prediction.predictions, skip_special_tokens=True)
        references = processor.batch_decode(label_ids, skip_special_tokens=True)
        return {"wer": compute_wer(references, hypotheses).wer}

    return compute_metrics


def build_trainer(config: WhisperFinetuneConfig, train_dataset, eval_dataset):
    """Seq2SeqTrainer with fp16, gradient checkpointing and best-by-WER selection."""
    from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments

    model, processor = load_whisper(config.model_name)
    args = Seq2SeqTrainingArguments(
        output_dir=config.output_dir,
        per_device_train_batch_size=config.train_batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        gradient_accumulation_steps=config.grad_accum_steps,
        learning_rate=config.learning_rate,
        warmup_steps=config.warmup_steps,
        max_steps=config.max_steps,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=config.fp16 and torch.cuda.is_available(),
        eval_strategy="steps",
        eval_steps=config.eval_steps,
        save_steps=config.save_steps,
        save_total_limit=2,
        logging_steps=config.logging_steps,
        predict_with_generate=True,
        generation_max_length=config.generation_max_length,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        # The collator needs the raw "audio" and "text" columns.
        remove_unused_columns=False,
        dataloader_num_workers=config.num_workers,
        report_to=["none"],
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=WhisperCollator(processor),
        compute_metrics=make_compute_metrics(processor),
        processing_class=processor,
    )
    return trainer, processor


def train_with_resume(trainer) -> None:
    """Continue from the newest checkpoint in output_dir if a previous session saved one."""
    from transformers.trainer_utils import get_last_checkpoint

    output_dir = trainer.args.output_dir
    last = get_last_checkpoint(output_dir) if os.path.isdir(output_dir) else None
    print(f"Resuming from {last}" if last else "Starting Whisper fine-tuning from scratch")
    trainer.train(resume_from_checkpoint=last)


@torch.no_grad()
def evaluate_whisper(
    model, processor, dataset, batch_size: int = 16, num_beams: int = 1,
    max_utterances: int | None = None,
) -> tuple[WerResult, list[tuple[str, str]]]:
    """Free-running WER of a Whisper model on an AMI split."""
    device = next(model.parameters()).device
    model.eval()
    collator = WhisperCollator(processor)
    count = len(dataset) if max_utterances is None else min(max_utterances, len(dataset))
    references, hypotheses = [], []

    for start in tqdm(range(0, count, batch_size), desc="Whisper WER"):
        items = [dataset[i] for i in range(start, min(start + batch_size, count))]
        batch = collator(items)
        generated = model.generate(
            batch["input_features"].to(device, dtype=model.dtype), num_beams=num_beams
        )
        hypotheses += processor.batch_decode(generated, skip_special_tokens=True)
        labels = batch["labels"].masked_fill(batch["labels"] == IGNORE_INDEX, processor.tokenizer.pad_token_id)
        references += processor.batch_decode(labels, skip_special_tokens=True)

    return compute_wer(references, hypotheses), list(zip(references, hypotheses))[:5]
