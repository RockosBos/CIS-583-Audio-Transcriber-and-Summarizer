"""Run the project's T5 summarizer on meeting transcripts.

Mirrors Summarizer/summarize.py (same prompt, bullet token and beam
settings) with two differences needed for transcripts:
- Chunking counts tokens over words, because transcripts have no
  sentence punctuation for Summarizer/utils.chunk_text to split on.
- Many windows are summarized per generate() call for speed.
"""

import re

import torch
from tqdm.auto import tqdm

PROMPT = (
    "list key points, if possible provide a point for every two hundred "
    "characters in the input text: "
)
BULLET = "<extra_id_0>"


def prepare_transcript(text: str) -> str:
    """All-caps AMI text -> lowercase with "I" restored, closer to the news text T5 was tuned on.

    Applied identically to reference and ASR transcripts.
    """
    text = re.sub(r"\bi\b", "I", " ".join(text.lower().split()))
    return text[:1].upper() + text[1:]


def parse_bullets(raw: str) -> list[str]:
    raw = raw.replace("<pad>", "").replace("</s>", "")
    return [point.strip() for point in raw.split(BULLET) if point.strip()]


def dedupe(points: list[str]) -> list[str]:
    seen, unique = set(), []
    for point in points:
        if point.lower() not in seen:
            seen.add(point.lower())
            unique.append(point)
    return unique


class TranscriptSummarizer:
    def __init__(
        self,
        model_dir: str,
        device: torch.device,
        max_input_tokens: int = 512,
        max_output_tokens: int = 128,
        num_beams: int = 4,
        batch_size: int = 16,
    ) -> None:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(device).eval()
        self.device = device
        self.max_input_tokens = max_input_tokens
        self.max_output_tokens = max_output_tokens
        self.num_beams = num_beams
        self.batch_size = batch_size
        prompt_tokens = len(self.tokenizer(PROMPT, add_special_tokens=False).input_ids)
        # Room left for transcript text after the prompt and the </s> token.
        self.chunk_budget = max_input_tokens - prompt_tokens - 1

    def chunk(self, text: str) -> list[str]:
        """Split on word boundaries into pieces that fit the input after the prompt."""
        words = text.split()
        if not words:
            return []
        lengths = [len(ids) for ids in self.tokenizer(words, add_special_tokens=False).input_ids]
        chunks, current, used = [], [], 0
        for word, length in zip(words, lengths):
            if current and used + length > self.chunk_budget:
                chunks.append(" ".join(current))
                current, used = [], 0
            current.append(word)
            used += length
        chunks.append(" ".join(current))
        return chunks

    @torch.no_grad()
    def _generate(self, chunks: list[str]) -> list[list[str]]:
        inputs = self.tokenizer(
            [PROMPT + chunk for chunk in chunks],
            max_length=self.max_input_tokens,
            truncation=True,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        outputs = self.model.generate(
            **inputs,
            max_length=self.max_output_tokens,
            num_beams=self.num_beams,
            no_repeat_ngram_size=3,
            early_stopping=True,
        )
        raw = self.tokenizer.batch_decode(outputs, skip_special_tokens=False)
        return [parse_bullets(text) for text in raw]

    def summarize_many(self, transcripts: list[str], show_progress: bool = True) -> list[list[str]]:
        """Return the key-point bullets for each transcript (empty list for empty input)."""
        owners, chunks = [], []
        for index, transcript in enumerate(transcripts):
            for chunk in self.chunk(prepare_transcript(transcript)):
                owners.append(index)
                chunks.append(chunk)

        points: list[list[str]] = [[] for _ in transcripts]
        starts = range(0, len(chunks), self.batch_size)
        for start in tqdm(starts, desc="Summarizing", disable=not show_progress):
            batch = chunks[start : start + self.batch_size]
            for owner, bullets in zip(owners[start : start + len(batch)], self._generate(batch)):
                points[owner].extend(bullets)
        return [dedupe(p) for p in points]
