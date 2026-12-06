"""Similarity between summaries of ASR transcripts and of reference transcripts.

Metrics, each per window:
- summary_cosine: cosine similarity of sentence embeddings of the two
  whole summaries (meaning-level, ignores wording).
- key_point precision / recall / F1: bullets are matched across the two
  summaries by embedding similarity. Recall = share of reference key
  points that survived ASR errors; precision = share of ASR-summary
  points that are backed by the reference summary.
- BERTScore F1: token-level contextual matching, rescaled so unrelated
  text scores near 0.
- ROUGE-1/2/L F1: word and phrase overlap, the classic summary metric.

Cosine scores are only meaningful against a baseline, so the
shuffled baseline pairs each ASR summary with a summary of a *different*
window: the score you get from fluent but unrelated meeting text.
"""

import numpy as np


class SentenceEmbedder:
    """Unit-length sentence embeddings, so a dot product is cosine similarity."""

    def __init__(self, model_name: str = "sentence-transformers/all-mpnet-base-v2", device=None) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=str(device) if device else None)

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        return self.model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )

    def encode_groups(self, groups: list[list[str]]) -> list[np.ndarray]:
        """Embed every bullet in one pass, then split back into one array per window."""
        flat = [text for group in groups for text in group]
        dimension = self.model.get_sentence_embedding_dimension()
        embeddings = self.encode(flat) if flat else np.zeros((0, dimension))
        split_points = np.cumsum([len(group) for group in groups])[:-1]
        return np.split(embeddings, split_points)


def paired_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine of two (N, d) matrices of unit vectors."""
    return np.sum(a * b, axis=1)


def shuffled_pairs(count: int, seed: int = 0) -> np.ndarray:
    """A permutation with no fixed points, so no row is paired with itself."""
    if count < 2:
        raise ValueError("Need at least two windows for a shuffled baseline")
    order = np.random.default_rng(seed).permutation(count)
    partner = np.empty(count, dtype=int)
    partner[order] = np.roll(order, 1)
    return partner


def key_point_scores(
    reference_points: list[np.ndarray], hypothesis_points: list[np.ndarray], threshold: float = 0.6
) -> dict[str, np.ndarray]:
    """Per-window bullet precision / recall / F1.

    Each list item is a (num_bullets, d) array of unit embeddings. A bullet
    counts as matched if its best cosine with any bullet of the other
    summary is at least `threshold`.
    """
    precision, recall = [], []
    for ref, hyp in zip(reference_points, hypothesis_points):
        if len(ref) == 0 or len(hyp) == 0:
            both_empty = float(len(ref) == 0 and len(hyp) == 0)
            precision.append(both_empty)
            recall.append(both_empty)
            continue
        similarity = ref @ hyp.T
        recall.append(float(np.mean(similarity.max(axis=1) >= threshold)))
        precision.append(float(np.mean(similarity.max(axis=0) >= threshold)))
    precision, recall = np.array(precision), np.array(recall)
    denominator = np.where(precision + recall > 0, precision + recall, 1.0)
    return {"precision": precision, "recall": recall, "f1": 2 * precision * recall / denominator}


def rouge_f1(references: list[str], hypotheses: list[str]) -> dict[str, np.ndarray]:
    from rouge_score import rouge_scorer

    names = ["rouge1", "rouge2", "rougeL"]
    scorer = rouge_scorer.RougeScorer(names, use_stemmer=True)
    rows = [scorer.score(ref, hyp) for ref, hyp in zip(references, hypotheses)]
    return {name: np.array([row[name].fmeasure for row in rows]) for name in names}


def bertscore_f1(references: list[str], hypotheses: list[str], device=None, batch_size: int = 32) -> np.ndarray:
    from bert_score import score

    _, _, f1 = score(
        hypotheses, references, lang="en", rescale_with_baseline=True,
        device=str(device) if device else None, batch_size=batch_size, verbose=False,
    )
    return f1.numpy()


def bootstrap_mean_ci(
    values: np.ndarray, num_resamples: int = 2000, confidence: float = 0.95, seed: int = 0
) -> tuple[float, float, float]:
    """Mean and percentile bootstrap confidence interval."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(num_resamples, len(values)), replace=True).mean(axis=1)
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    return float(values.mean()), float(low), float(high)
