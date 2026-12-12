"""Draw slide-ready diagrams for the report: both ASR models, the summarizer
and the end-to-end pipeline.

Writes SVG (editable) and PNG (for PowerPoint) files to report/diagrams/:
    python report/make_diagrams.py

Layer sizes come from asr/config.py (from-scratch model) and the
openai/whisper-small configuration.
"""

from diagram_style import CTC, DECODER, ENCODER, INPUT, OUTPUT, Diagram, front_end, save_diagram
from pipeline_diagrams import pipeline_diagram, simple_pipeline_diagram, summarizer_diagram

def from_scratch_diagram() -> Diagram:
    d = Diagram("ASR Model Trained From-Scratch")
    front_end(
        d,
        [("Audio", 24, True)],
        [("Log-Mel spectrogram", 20, True), ("Mel scale", 17, False),
         ("SpecAugment in training:", 17, False), ("frequency and time masks", 17, False)],
        [("Subsampling", 21, True), ("convolution", 17, False), ("shortens the audio", 17, False)],
    )
    d.stack(730, 140, 330, 600, ENCODER, "Conformer encoder", "x 12 blocks",
            ["0.5 feed-forward", "Multi-head self-attention",
             "Convolution", "0.5 feed-forward"],
            gap=78)

    d.box(1120, 150, 210, 120, CTC, [("CTC head", 22, True), ("one label per frame", 17, False)])
    d.box(1370, 150, 200, 120, OUTPUT, [("Collapsed to tokens", 19, True), ("repeats and blanks", 16, False),
                                        ("removed", 16, False)])
    d.arrow(1060, 210, 1120, 210)
    d.arrow(1330, 210, 1370, 210)

    d.stack(1120, 330, 260, 360, DECODER, "Transformer decoder", "x 6 layers",
            ["Masked self-attention", "Cross-attention", "Feed-forward"], layer_height=54, gap=16)
    d.arrow(1060, 522, 1144, 522)
    d.box(1420, 440, 150, 150, OUTPUT, [("Next subword", 19, True), ("token", 19, True)])
    d.arrow(1380, 515, 1420, 515)
    d.box(1120, 735, 260, 62, INPUT, [("Previous subwords", 17, False)], radius=8)
    d.arrow(1250, 735, 1250, 690)

    d.footer("Loss = 0.3 x CTC + 0.7 x cross-entropy")
    return d


def whisper_diagram() -> Diagram:
    d = Diagram("Fine-Tuned Whisper-Small")
    front_end(
        d,
        [("Audio", 24, True)],
        [("Log-Mel spectrogram", 20, True), ("Mel scale", 17, False),
         ("padded to 30 seconds", 17, False)],
        [("Subsampling", 21, True), ("convolution", 17, False), ("shortens the audio", 17, False)],
    )
    d.stack(730, 205, 330, 420, ENCODER, "Transformer encoder", "x 12 blocks",
            ["LayerNorm", "Multi-head self-attention", "LayerNorm", "Feed-forward"])

    d.stack(1120, 250, 260, 440, DECODER, "Transformer decoder", "x 12 layers",
            ["Masked self-attention", "Cross-attention", "Feed-forward"], layer_height=54, gap=16)
    d.arrow(1060, 442, 1144, 442)
    d.box(1420, 400, 150, 170, OUTPUT, [("Next subword", 19, True), ("token", 19, True)])
    d.arrow(1380, 485, 1420, 485)
    d.box(1080, 735, 340, 70, INPUT, [("Task prompt, then previous tokens", 16, False)], radius=8)
    d.arrow(1250, 735, 1250, 690)

    d.footer("244M parameters  |  Pretrained on 680,000 hours of audio, then fine-tuned on AMI")
    return d


def main() -> None:
    save_diagram("from_scratch_architecture", from_scratch_diagram())
    save_diagram("whisper_small_architecture", whisper_diagram())
    save_diagram("summarizer_architecture", summarizer_diagram())
    save_diagram("pipeline_overview", pipeline_diagram())
    save_diagram("pipeline_simple", simple_pipeline_diagram())


if __name__ == "__main__":
    main()
