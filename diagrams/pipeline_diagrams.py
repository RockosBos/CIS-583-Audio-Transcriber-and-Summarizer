"""Diagrams for the summarizer (T5-base) and the end-to-end pipeline.

Summarizer settings come from Summarizer/config.py and summary_eval/summarizer.py;
results are the test-set numbers from the evaluation notebooks.
"""

from diagram_style import DECODER, ENCODER, INPUT, METRIC, OUTPUT, Diagram, front_end


def summarizer_diagram() -> Diagram:
    d = Diagram("Summarizer: T5-base fine-tuned to list key points")
    front_end(
        d,
        [("Transcript", 22, True), ("~250-word", 17, False), ("window", 17, False)],
        [("Prompt + cleanup", 20, True), ("lowercase, keep \"I\"", 17, False),
         ("prepend \"list key", 17, False), ("points ...\" prompt", 17, False)],
        [("Tokenizer", 21, True), ("SentencePiece", 17, False), ("32,128 tokens", 17, False),
         ("max 512 input", 17, False), ("tokens", 17, False)],
        stem_colors=INPUT,
    )
    d.stack(730, 205, 330, 420, ENCODER, "T5 encoder", "x 12 blocks, d = 768",
            ["RMS LayerNorm", "Self-attention (12 heads)", "RMS LayerNorm", "Feed-forward (3072)"])

    d.stack(1120, 250, 260, 440, DECODER, "T5 decoder", "x 12 blocks, d = 768",
            ["Masked self-attention", "Cross-attention", "Feed-forward (3072)"], layer_height=54, gap=16)
    d.arrow(1060, 442, 1144, 442)
    d.box(1420, 380, 150, 210, OUTPUT, [("Key-point", 19, True), ("bullets", 19, True),
                                        ("32,128-token", 16, False), ("softmax, split", 16, False),
                                        ("at <extra_id_0>", 16, False)])
    d.arrow(1380, 485, 1420, 485)
    d.box(1120, 735, 260, 62, INPUT, [("<pad> + previous tokens", 17, False)], radius=8)
    d.arrow(1250, 735, 1250, 690)

    d.footer("220M parameters  |  Fine-tuned on 10k CNN/DailyMail articles, 3 epochs  |  "
             "Beam search (4 beams), up to 128 output tokens")
    return d


# Five equal columns across the slide for the pipeline overview.
COLUMN_X = [40, 350, 660, 970, 1280]
COLUMN_WIDTH = 270
TOP_ROW_Y, BOTTOM_ROW_Y, ROW_HEIGHT = 170, 540, 150
METRIC_Y, METRIC_HEIGHT = 385, 100


def _column_center(column: int) -> float:
    return COLUMN_X[column] + COLUMN_WIDTH / 2


def _row_box(d: Diagram, column: int, row_y: int, colors, lines) -> None:
    d.box(COLUMN_X[column], row_y, COLUMN_WIDTH, ROW_HEIGHT, colors, lines)


def _row_arrows(d: Diagram, row_y: int, first_column: int) -> None:
    _row_arrows_at(d, row_y + ROW_HEIGHT / 2, first_column)


def _metric_between_rows(d: Diagram, column: int, lines) -> None:
    """Green comparison box with arrows coming in from the rows above and below."""
    x, center = COLUMN_X[column], _column_center(column)
    d.box(x, METRIC_Y, COLUMN_WIDTH, METRIC_HEIGHT, METRIC, lines)
    d.arrow(center, TOP_ROW_Y + ROW_HEIGHT, center, METRIC_Y)
    d.arrow(center, BOTTOM_ROW_Y, center, METRIC_Y + METRIC_HEIGHT)


def simple_pipeline_diagram() -> Diagram:
    """Untitled one-row strip of the system, sized to sit under a slide title."""
    d = Diagram(height=300)
    row_y, row_height = 60, 180
    boxes = [
        (INPUT, [("Meeting audio", 24, True)]),
        (ENCODER, [("ASR model", 24, True), ("trained-from-scratch", 18, False),
                   ("Conformer, or fine-tuned", 18, False), ("Whisper-small", 18, False)]),
        (INPUT, [("Transcript", 24, True)]),
        (DECODER, [("Summarizer", 24, True), ("T5-base", 18, False)]),
        (OUTPUT, [("Summary", 24, True), ("bullet points", 24, True)]),
    ]
    for column, (colors, lines) in enumerate(boxes):
        d.box(COLUMN_X[column], row_y, COLUMN_WIDTH, row_height, colors, lines)
    _row_arrows_at(d, row_y + row_height / 2)
    return d


def _row_arrows_at(d: Diagram, middle: float, first_column: int = 0) -> None:
    for column in range(first_column, len(COLUMN_X) - 1):
        d.arrow(COLUMN_X[column] + COLUMN_WIDTH, middle, COLUMN_X[column + 1], middle)


def pipeline_diagram() -> Diagram:
    d = Diagram("Pipeline: meeting audio to key-point summaries, and how we evaluate it")

    _row_box(d, 0, TOP_ROW_Y, INPUT, [("Meeting audio", 22, True), ("AMI corpus, 16 kHz", 17, False)])
    _row_box(d, 1, TOP_ROW_Y, ENCODER, [("ASR model", 22, True), ("from-scratch Conformer", 17, False),
                                        ("or fine-tuned Whisper-small", 17, False)])
    _row_box(d, 2, TOP_ROW_Y, INPUT, [("ASR transcript", 22, True), ("lowercased text, split", 17, False),
                                      ("into ~250-word windows", 17, False)])
    _row_box(d, 3, TOP_ROW_Y, DECODER, [("Summarizer", 22, True), ("T5-base", 17, False)])
    _row_box(d, 4, TOP_ROW_Y, OUTPUT, [("Summary bullets", 22, True), ("from ASR transcript", 17, False)])
    _row_arrows(d, TOP_ROW_Y, first_column=0)

    _row_box(d, 2, BOTTOM_ROW_Y, INPUT, [("Ground-truth transcript", 20, True),
                                         ("human annotation,", 17, False), ("same windows", 17, False)])
    _row_box(d, 3, BOTTOM_ROW_Y, DECODER, [("Summarizer", 22, True), ("same T5-base model", 17, False)])
    _row_box(d, 4, BOTTOM_ROW_Y, OUTPUT, [("Reference bullets", 22, True),
                                          ("from ground truth", 17, False)])
    _row_arrows(d, BOTTOM_ROW_Y, first_column=2)

    _metric_between_rows(d, 2, [("Word error rate", 20, True), ("(WER)", 17, False)])
    _metric_between_rows(d, 4, [("Summary similarity", 20, True), ("cosine, key-point F1,", 16, False),
                                ("BERTScore, ROUGE", 16, False)])

    d.box(COLUMN_X[0], BOTTOM_ROW_Y - 20, COLUMN_X[1] + COLUMN_WIDTH - COLUMN_X[0], ROW_HEIGHT + 40, INPUT,
          [("Test-set results", 21, True),
           ("From-scratch: WER 0.252, key-point F1 0.45", 17, False),
           ("Whisper-small: WER 0.099, key-point F1 0.66", 17, False),
           ("Lower WER gives summaries closer", 17, False),
           ("to the ground-truth summaries", 17, False)])

    d.footer("Both transcripts are lowercased (except \"I\") and cut into the same windows, "
             "so the only difference is ASR errors")
    return d
