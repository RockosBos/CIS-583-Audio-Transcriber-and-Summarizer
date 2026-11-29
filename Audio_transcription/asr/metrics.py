"""Word error rate with consistent text normalization on both sides."""

from dataclasses import dataclass

import jiwer

from .text import normalize_text


@dataclass
class WerResult:
    wer: float
    substitutions: int
    deletions: int
    insertions: int
    reference_words: int
    num_utterances: int

    def __str__(self) -> str:
        return (
            f"WER {self.wer:.4f} over {self.num_utterances} utterances "
            f"(S={self.substitutions} D={self.deletions} I={self.insertions}, "
            f"N={self.reference_words})"
        )


def compute_wer(references: list[str], hypotheses: list[str]) -> WerResult:
    """Corpus-level WER; utterances with empty normalized references are skipped."""
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have the same length")
    pairs = [
        (normalize_text(ref), normalize_text(hyp))
        for ref, hyp in zip(references, hypotheses)
    ]
    pairs = [(ref, hyp) for ref, hyp in pairs if ref]
    if not pairs:
        raise ValueError("no non-empty references to score")

    refs, hyps = zip(*pairs)
    # An empty hypothesis is scored as all deletions; the placeholder keeps
    # jiwer from rejecting empty strings without changing the error count.
    hyps = [hyp if hyp else "<EMPTY>" for hyp in hyps]
    output = jiwer.process_words(list(refs), hyps)
    reference_words = output.hits + output.substitutions + output.deletions
    return WerResult(
        wer=output.wer,
        substitutions=output.substitutions,
        deletions=output.deletions,
        insertions=output.insertions,
        reference_words=reference_words,
        num_utterances=len(refs),
    )
