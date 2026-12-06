"""Group utterance-level transcripts into meeting windows for summarization.

AMI clips are a few seconds long, too short to summarize. Consecutive
clips of one meeting are joined into windows of roughly `max_words`
reference words, small enough that one window fits the summarizer's
512-token input. The reference and ASR text of a window always cover
exactly the same clips, so their summaries are directly comparable.
"""

import json
import os
from collections import defaultdict
from dataclasses import asdict, dataclass


@dataclass
class Utterance:
    meeting_id: str
    begin_time: float
    end_time: float
    reference: str
    hypothesis: str


@dataclass
class TranscriptWindow:
    meeting_id: str
    start_time: float
    end_time: float
    reference: str
    hypothesis: str
    num_utterances: int


def build_windows(
    utterances: list[Utterance], max_words: int = 250, min_words: int = 80
) -> list[TranscriptWindow]:
    """Split each meeting, in time order, into windows of at most `max_words` reference words.

    Windows shorter than `min_words` (usually a meeting's last few seconds)
    are dropped because their summaries say little.
    """
    by_meeting: dict[str, list[Utterance]] = defaultdict(list)
    for utterance in utterances:
        by_meeting[utterance.meeting_id].append(utterance)

    windows = []
    for meeting_id in sorted(by_meeting):
        current: list[Utterance] = []
        current_words = 0
        for utterance in sorted(by_meeting[meeting_id], key=lambda u: u.begin_time):
            words = len(utterance.reference.split())
            if current and current_words + words > max_words:
                windows.append(_make_window(meeting_id, current))
                current, current_words = [], 0
            current.append(utterance)
            current_words += words
        if current:
            windows.append(_make_window(meeting_id, current))
    return [w for w in windows if len(w.reference.split()) >= min_words]


def _make_window(meeting_id: str, utterances: list[Utterance]) -> TranscriptWindow:
    return TranscriptWindow(
        meeting_id=meeting_id,
        start_time=utterances[0].begin_time,
        end_time=max(u.end_time for u in utterances),
        reference=" ".join(u.reference for u in utterances if u.reference),
        hypothesis=" ".join(u.hypothesis for u in utterances if u.hypothesis),
        num_utterances=len(utterances),
    )


def save_utterances(path: str, utterances: list[Utterance]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as file:
        json.dump([asdict(u) for u in utterances], file)


def load_utterances(path: str) -> list[Utterance]:
    with open(path) as file:
        return [Utterance(**record) for record in json.load(file)]
