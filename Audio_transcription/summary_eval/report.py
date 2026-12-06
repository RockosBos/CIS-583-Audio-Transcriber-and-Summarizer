"""Tables and printed examples for the summary comparison."""

import textwrap

import numpy as np
import pandas as pd

from .metrics import bootstrap_mean_ci

METRIC_LABELS = {
    "summary_cosine": "Summary cosine (embeddings)",
    "key_point_recall": "Key-point recall",
    "key_point_precision": "Key-point precision",
    "key_point_f1": "Key-point F1",
    "bertscore_f1": "BERTScore F1 (rescaled)",
    "rouge1": "ROUGE-1 F1",
    "rouge2": "ROUGE-2 F1",
    "rougeL": "ROUGE-L F1",
}


def metric_table(results: pd.DataFrame, baselines: dict[str, np.ndarray]) -> pd.DataFrame:
    """Mean with 95% bootstrap CI per metric, next to the shuffled-window baseline."""
    rows = []
    for column, label in METRIC_LABELS.items():
        if column not in results:
            continue
        mean, low, high = bootstrap_mean_ci(results[column].to_numpy())
        row = {"metric": label, "mean": mean, "95% CI": f"[{low:.3f}, {high:.3f}]"}
        if column in baselines:
            row["shuffled baseline"] = float(np.mean(baselines[column]))
        rows.append(row)
    return pd.DataFrame(rows).set_index("metric").round(3)


def select_examples(results: pd.DataFrame, count: int = 5, column: str = "window_wer") -> list[int]:
    """Windows spread evenly over the WER range, from the cleanest to the noisiest transcript."""
    ordered = results.sort_values(column).index.to_list()
    positions = np.linspace(0, len(ordered) - 1, count).round().astype(int)
    return [ordered[p] for p in positions]


def _bullets(points: list[str]) -> str:
    return "\n".join(f"    - {p}" for p in points) if points else "    (no key points)"


def format_example(row: pd.Series, reference_points: list[str], hypothesis_points: list[str],
                   transcript_chars: int = 400) -> str:
    def clip(text: str) -> str:
        text = text.lower()
        return textwrap.fill(text if len(text) <= transcript_chars else text[:transcript_chars] + " ...",
                             width=100, initial_indent="    ", subsequent_indent="    ")

    return "\n".join([
        f"Meeting {row.meeting_id}, {row.start_time / 60:.1f}-{row.end_time / 60:.1f} min | "
        f"window WER {row.window_wer:.2f} | summary cosine {row.summary_cosine:.3f} | "
        f"key-point F1 {row.key_point_f1:.2f} | BERTScore {row.bertscore_f1:.3f}",
        "  Reference transcript:", clip(row.reference),
        "  ASR transcript:", clip(row.hypothesis),
        "  Summary of reference transcript (ground-truth summary):", _bullets(reference_points),
        "  Summary of ASR transcript:", _bullets(hypothesis_points),
    ])
