"""Transcript normalization and tokenizers.

Both tokenizers share one special-token layout so the model, loss and
decoders never need to know which one is in use:
    0 = <pad> (also the CTC blank), 1 = <unk>, 2 = <sos>, 3 = <eos>
"""

import os
import re
import tempfile
from typing import Iterable, Protocol

PAD_ID = 0
UNK_ID = 1
SOS_ID = 2
EOS_ID = 3
BLANK_ID = PAD_ID

_NON_TRANSCRIPT_CHARS = re.compile(r"[^A-Z0-9' ]+")
_WHITESPACE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Uppercase, strip punctuation (keeping apostrophes) and collapse spaces.

    Applied to training targets and to both sides of WER scoring, so
    "S. S. H." and "S S H" count as the same words.
    """
    text = _NON_TRANSCRIPT_CHARS.sub(" ", text.upper())
    return _WHITESPACE.sub(" ", text).strip()


class Tokenizer(Protocol):
    vocab_size: int

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: Iterable[int]) -> str: ...


def strip_special(ids: Iterable[int]) -> list[int]:
    """Drop special tokens and cut at the first <eos>."""
    kept = []
    for token_id in ids:
        token_id = int(token_id)
        if token_id == EOS_ID:
            break
        if token_id not in (PAD_ID, SOS_ID):
            kept.append(token_id)
    return kept


class CharTokenizer:
    """Character-level tokenizer over the normalized transcript alphabet."""

    ALPHABET = " ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'"

    def __init__(self) -> None:
        offset = EOS_ID + 1
        self._char_to_id = {c: i + offset for i, c in enumerate(self.ALPHABET)}
        self._id_to_char = {i: c for c, i in self._char_to_id.items()}
        self.vocab_size = offset + len(self.ALPHABET)

    def encode(self, text: str) -> list[int]:
        return [self._char_to_id.get(c, UNK_ID) for c in normalize_text(text)]

    def decode(self, ids: Iterable[int]) -> str:
        chars = [self._id_to_char.get(i, "") for i in strip_special(ids)]
        return _WHITESPACE.sub(" ", "".join(chars)).strip()


class SentencePieceTokenizer:
    """Subword tokenizer; shorter targets than characters and fewer split words."""

    def __init__(self, model_path: str) -> None:
        import sentencepiece as spm

        self.model_path = model_path
        self._sp = spm.SentencePieceProcessor(model_file=model_path)
        self.vocab_size = self._sp.get_piece_size()

    @classmethod
    def train(
        cls, texts: Iterable[str], model_path: str, vocab_size: int = 500
    ) -> "SentencePieceTokenizer":
        """Train a unigram model on normalized texts and save it to `model_path`."""
        import sentencepiece as spm

        if not model_path.endswith(".model"):
            raise ValueError("model_path must end with '.model'")
        os.makedirs(os.path.dirname(os.path.abspath(model_path)), exist_ok=True)

        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as corpus:
            for text in texts:
                normalized = normalize_text(text)
                if normalized:
                    corpus.write(normalized + "\n")
            corpus_path = corpus.name
        try:
            spm.SentencePieceTrainer.train(
                input=corpus_path,
                model_prefix=model_path[: -len(".model")],
                vocab_size=vocab_size,
                model_type="unigram",
                character_coverage=1.0,
                pad_id=PAD_ID,
                unk_id=UNK_ID,
                bos_id=SOS_ID,
                eos_id=EOS_ID,
                hard_vocab_limit=False,
                minloglevel=2,
            )
        finally:
            os.remove(corpus_path)
        return cls(model_path)

    def encode(self, text: str) -> list[int]:
        return self._sp.encode(normalize_text(text))

    def decode(self, ids: Iterable[int]) -> str:
        return normalize_text(self._sp.decode(strip_special(ids)))
