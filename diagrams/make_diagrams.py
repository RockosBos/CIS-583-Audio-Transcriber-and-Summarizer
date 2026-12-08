"""Draw slide-ready diagrams for the report: both ASR models, the summarizer
and the end-to-end pipeline.

Writes SVG (editable) and PNG (for PowerPoint) files to report/diagrams/:
    python report/make_diagrams.py

Layer sizes come from asr/config.py (from-scratch model) and the
openai/whisper-small configuration.
"""

from diagram_style import CTC, DECODER, ENCODER, INPUT, OUTPUT, Diagram, front_end, save_diagram
from pipeline_diagrams import pipeline_diagram, simple_pipeline_diagram, summarizer_diagram

AUDIO_SOURCE = [("Audio", 24, True), ("16 kHz waveform", 17, False)]


def from_scratch_diagram() -> Diagram:
    d = Diagram("From-scratch model: Conformer encoder + joint CTC / attention decoder")
    front_end(
        d,
        AUDIO_SOURCE,
        [("Log-Mel features", 21, True), ("80 bins, 10 ms hop", 17, False),
         ("normalized per clip", 17, False), ("SpecAugment", 17, False), ("(training only)", 17, False)],
        [("Conv2d subsampling", 19, True), ("2 x conv 3x3, stride 2", 17, False),
         ("4x fewer frames", 17, False), ("-> 256-dim", 17, False), ("+ positional encoding", 17, False)],
    )
    d.stack(730, 140, 330, 600, ENCODER, "Conformer encoder", "x 12 blocks, d = 256",
            ["1/2 Feed-forward (1024)", "Self-attention (4 heads)",
             "Convolution (kernel 31)", "1/2 Feed-forward (1024)", "LayerNorm"])

    d.box(1120, 150, 210, 120, CTC, [("CTC head", 22, True), ("Linear layer", 17, False)])
    d.box(1370, 150, 200, 120, OUTPUT, [("Per-frame tokens", 19, True), ("collapse repeats,", 16, False),
                                        ("drop blanks", 16, False)])
    d.arrow(1060, 210, 1120, 210)
    d.arrow(1330, 210, 1370, 210)

    d.stack(1120, 330, 260, 360, DECODER, "Transformer decoder", "x 6 layers, d = 256",
            ["Masked self-attention", "Cross-attention", "Feed-forward (1024)"], layer_height=54, gap=16)
    d.arrow(1060, 522, 1144, 522)
    d.box(1420, 440, 150, 150, OUTPUT, [("Linear +", 19, True), ("softmax", 19, True),
                                        ("500 subword", 16, False), ("tokens", 16, False)])
    d.arrow(1380, 515, 1420, 515)
    d.box(1120, 735, 260, 62, INPUT, [("Previous tokens (<sos>, ...)", 17, False)], radius=8)
    d.arrow(1250, 735, 1250, 690)

    d.footer("26.8M parameters  |  Loss = 0.3 x CTC + 0.7 x cross-entropy  |  "
             "Decoding: greedy, or beam search with CTC rescoring")
    return d


def whisper_diagram() -> Diagram:
    d = Diagram("Whisper-small (fine-tuned on AMI): Transformer encoder-decoder")
    front_end(
        d,
        AUDIO_SOURCE,
        [("Log-Mel features", 21, True), ("80 bins, 10 ms hop", 17, False),
         ("padded to 30 s", 17, False), ("(3,000 frames)", 17, False)],
        [("Conv1d stem", 21, True), ("2 x conv, kernel 3", 17, False),
         ("2nd has stride 2", 17, False), ("-> 1,500 x 768", 17, False), ("+ sinusoidal positions", 17, False)],
    )
    d.stack(730, 205, 330, 420, ENCODER, "Transformer encoder", "x 12 blocks, d = 768",
            ["LayerNorm", "Self-attention (12 heads)", "LayerNorm", "Feed-forward (3072)"])

    d.stack(1120, 250, 260, 440, DECODER, "Transformer decoder", "x 12 blocks, d = 768",
            ["Masked self-attention", "Cross-attention", "Feed-forward (3072)"], layer_height=54, gap=16)
    d.arrow(1060, 442, 1144, 442)
    d.box(1420, 400, 150, 170, OUTPUT, [("Linear +", 19, True), ("softmax", 19, True),
                                        ("51,865 BPE", 16, False), ("tokens", 16, False)])
    d.arrow(1380, 485, 1420, 485)
    d.box(1080, 735, 340, 70, INPUT, [("<|startoftranscript|> <|en|> <|transcribe|>", 15, False),
                                      ("<|notimestamps|> + previous tokens", 15, False)], radius=8)
    d.arrow(1250, 735, 1250, 690)

    d.footer("244M parameters  |  Pretrained on 680,000 h of web audio, fine-tuned on 77 h of AMI  |  "
             "Decoding: greedy")
    return d


def main() -> None:
    save_diagram("from_scratch_architecture", from_scratch_diagram())
    save_diagram("whisper_small_architecture", whisper_diagram())
    save_diagram("summarizer_architecture", summarizer_diagram())
    save_diagram("pipeline_overview", pipeline_diagram())
    save_diagram("pipeline_simple", simple_pipeline_diagram())


if __name__ == "__main__":
    main()
