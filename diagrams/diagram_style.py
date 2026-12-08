"""Shared drawing helpers and colour palette for the slide diagrams."""

import shutil
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

WIDTH, HEIGHT = 1600, 900
FONT = "Liberation Sans, Arial, Helvetica, sans-serif"
OUTPUT_DIR = Path(__file__).parent / "diagrams"

# (fill, stroke) per component type, shared by all diagrams so the slides match.
INPUT = ("#eef1f5", "#7d8a9c")
ENCODER = ("#dbe8f7", "#2f5d8a")
CTC = ("#e3f2e1", "#3f7d3a")
METRIC = CTC
DECODER = ("#fdebd8", "#b8661b")
OUTPUT = ("#ece4f5", "#6b4c9a")
LAYER = ("#ffffff", "#9aa6b5")
TEXT = "#1d2733"
MUTED = "#4a5868"


class Diagram:
    def __init__(self, title: str = "", height: int = HEIGHT) -> None:
        self.height = height
        self.parts = [f'<rect width="{WIDTH}" height="{height}" fill="#ffffff"/>']
        if title:
            self.parts.append(
                f'<text x="{WIDTH / 2}" y="62" text-anchor="middle" font-size="34" '
                f'font-weight="bold" fill="{TEXT}">{escape(title)}</text>'
            )

    def box(self, x, y, w, h, colors, lines, radius=12):
        """Rounded box with centered lines; each line is (text, size, bold)."""
        fill, stroke = colors
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="2.5"/>'
        )
        line_height = [size * 1.3 for _, size, _ in lines]
        cursor = y + h / 2 - sum(line_height) / 2
        for (text, size, bold), step in zip(lines, line_height):
            cursor += step
            weight = "bold" if bold else "normal"
            color = TEXT if bold else MUTED
            self.parts.append(
                f'<text x="{x + w / 2}" y="{cursor - step * 0.28:.1f}" text-anchor="middle" '
                f'font-size="{size}" font-weight="{weight}" fill="{color}">{escape(text)}</text>'
            )

    def stack(self, x, y, w, h, colors, title, subtitle, layers, layer_height=58, gap=18):
        """Container box (e.g. "Encoder x12") holding one block's layers top to bottom."""
        fill, stroke = colors
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="3"/>'
        )
        self.parts.append(
            f'<text x="{x + w / 2}" y="{y + 40}" text-anchor="middle" font-size="23" '
            f'font-weight="bold" fill="{TEXT}">{escape(title)}</text>'
        )
        self.parts.append(
            f'<text x="{x + w / 2}" y="{y + 70}" text-anchor="middle" font-size="19" '
            f'fill="{MUTED}">{escape(subtitle)}</text>'
        )
        top = y + 95
        for index, layer in enumerate(layers):
            layer_y = top + index * (layer_height + gap)
            self.box(x + 24, layer_y, w - 48, layer_height, LAYER, [(layer, 18, False)], radius=8)
            if index:
                self.arrow(x + w / 2, layer_y - gap, x + w / 2, layer_y, small=True)

    def arrow(self, x1, y1, x2, y2, label=None, small=False):
        marker = "head-small" if small else "head"
        width = 2 if small else 3
        self.parts.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{MUTED}" '
            f'stroke-width="{width}" marker-end="url(#{marker})"/>'
        )
        if label:
            self.parts.append(
                f'<text x="{(x1 + x2) / 2}" y="{min(y1, y2) - 10}" text-anchor="middle" '
                f'font-size="16" fill="{MUTED}">{escape(label)}</text>'
            )

    def footer(self, text):
        self.parts.append(
            f'<text x="{WIDTH / 2}" y="{self.height - 32}" text-anchor="middle" font-size="20" '
            f'fill="{TEXT}">{escape(text)}</text>'
        )

    def svg(self) -> str:
        markers = "".join(
            f'<marker id="{name}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="{size}" '
            f'markerHeight="{size}" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{MUTED}"/></marker>'
            for name, size in (("head", 7), ("head-small", 5))
        )
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{self.height}" '
            f'viewBox="0 0 {WIDTH} {self.height}" font-family="{FONT}"><defs>{markers}</defs>'
            + "".join(self.parts) + "</svg>"
        )


def front_end(d: Diagram, source_lines, preprocess_lines, stem_lines, stem_colors=ENCODER):
    """Three boxes feeding the encoder from the left, shared by every model diagram."""
    d.box(40, 355, 170, 120, INPUT, source_lines)
    d.box(250, 320, 200, 190, INPUT, preprocess_lines)
    d.box(490, 320, 200, 190, stem_colors, stem_lines)
    d.arrow(210, 415, 250, 415)
    d.arrow(450, 415, 490, 415)
    d.arrow(690, 415, 730, 415)


def save_diagram(name: str, diagram: Diagram) -> None:
    """Write <name>.svg and, if rsvg-convert is installed, a 2x-resolution <name>.png."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    svg_path = OUTPUT_DIR / f"{name}.svg"
    svg_path.write_text(diagram.svg(), encoding="utf-8")
    converter = shutil.which("rsvg-convert")
    if converter is None:
        print("wrote", svg_path, "(install rsvg-convert for PNG output)")
        return
    png_path = svg_path.with_suffix(".png")
    subprocess.run([converter, "-z", "2", "-o", str(png_path), str(svg_path)], check=True)
    print("wrote", svg_path, "and", png_path)
