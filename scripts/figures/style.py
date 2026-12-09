"""
Shared style for presentation figures. The values here are the ones written down in
presentation/STYLE_GUIDE.md; change them in both places.

Figures are drawn at the real slide size of presentation.odp (28 x 15.75 cm), so a font
size in points here is the size the audience sees when the SVG is placed full-slide.
"""

from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SLIDE_W_IN, SLIDE_H_IN = 28 / 2.54, 15.75 / 2.54  # 11.02 x 6.20 in
DPI = 220  # PNG: ~2425 x 1364 px

FONT = "Liberation Sans"  # the deck's font
MONO = "DejaVu Sans Mono"

# Text sizes in pt (= pt on the slide).
SIZE = {
    "title": 22,
    "subtitle": 11,
    "section": 13,
    "group": 7.5,  # UPPERCASE group label
    "body": 9,  # row labels, table text, facts
    "value": 8.5,  # numbers next to bars
    "panel": 9.5,  # title above an image panel
    "caption": 8,  # captions, axis labels, footnotes
    "segment": 7.5,  # label inside a stacked-bar segment
    "tick": 7,  # smallest: heatmap gene labels, colorbar ticks
}

COLOR = {
    # neutrals
    "text": "#191919",
    "text2": "#666666",
    "track": "#f3f3f3",
    "mid": "#f2f2f2",
    "bg": "#ffffff",
    # one hue per data source, with a light -> dark ramp
    "ct": "#257de0",
    "ct_ramp": ["#bcd7f6", "#7fb2ec", "#257de0", "#165296"],
    "clinical": "#f47230",
    "clinical_ramp": ["#fbd0b8", "#f7a275", "#f47230", "#b04a14"],
    "rna": "#008a17",
    # fixed meanings
    "mask": "#00ff00",
    "highlight": "#f2a600",
    "adeno": "#00b894",
    "squamous": "#6a4ce2",
    "nos": "#c8c8c8",
    "heat_low": "#257de0",
    "heat_high": "#ec4647",
    # one color per model (results slides)
    "m_baseline": "#f47230",  # orange (= clinical): clinical low-rank baseline
    "m_transformer": "#f2c80f",  # warm yellow: transformer
    "m_lowrank": "#c474f9",  # lilac: low-rank residual model with FMCIB
    "sig_both": "#191919",  # scatter: gene significant in both models
    "sig_neither": "#d6d6d6",  # scatter: significant in neither
}

MARGIN_X = 0.03  # left/right content edge as a fraction of the width


def setup():
    """Apply the shared rcParams. Call before creating figures."""
    matplotlib.rcParams.update(
        {
            "font.family": FONT,
            "text.color": COLOR["text"],
            "axes.edgecolor": COLOR["text2"],
            "savefig.facecolor": COLOR["bg"],
            "figure.facecolor": COLOR["bg"],
            "svg.fonttype": "none",  # keep text as text in the SVG, editable in Impress
        }
    )


def new_slide():
    setup()
    return plt.figure(figsize=(SLIDE_W_IN, SLIDE_H_IN), dpi=DPI)


def slide_title(fig, title, subtitle=None, show=True, underline=None):
    """Title + one-line subtitle in the top-left corner. Returns the y where content can start.

    underline: a color; draws a 3-pt line in it under the title, as long as the title text
    (Models slides: the model's color, e.g. COLOR["m_transformer"]).
    """
    if not show:
        return 0.95
    t = fig.text(MARGIN_X, 0.945, title, fontsize=SIZE["title"], weight="bold", va="center")
    if underline:
        bb = t.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        fig.add_artist(plt.Line2D([bb.x0, bb.x1], [0.911] * 2, color=underline, lw=3, solid_capstyle="butt",
                                  transform=fig.transFigure))
    if subtitle:
        fig.text(MARGIN_X, 0.878 if underline else 0.885, subtitle, fontsize=SIZE["subtitle"],
                 color=COLOR["text2"], va="center")
    return 0.815


def section_heading(fig, x0, x1, y, text, color):
    """Bold heading with a 3-pt rule in the data-source color under it."""
    fig.text(x0, y, text, fontsize=SIZE["section"], weight="bold", va="bottom")
    fig.add_artist(plt.Line2D([x0, x1], [y - 0.008] * 2, color=color, lw=3, transform=fig.transFigure))


def save(fig, out):
    """Write <out>.png and <out>.svg."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"))
    fig.savefig(out.with_suffix(".svg"))
    print(f"wrote {out.with_suffix('.png')} and .svg")


# ---------- numbers ----------
MINUS = "−"  # typographic minus for signed values


def rnd(v, nd=3):
    """Round half up from the value as written in the CSV, so 0.2345 -> 0.235 as in the thesis tables
    (Python's float formatting gives 0.234)."""
    return float(Decimal(repr(float(v))).quantize(Decimal(10) ** -nd, rounding=ROUND_HALF_UP))


def pct(v, nd=1):
    """Fraction -> percent text, rounded half up: 0.2045 -> "20.5%"."""
    return f"{rnd(100 * float(v), nd):.{nd}f}%"


def signed(v, nd=3):
    """Signed value with a typographic minus, rounded half up: -0.0102 -> "−0.010"."""
    return f"{rnd(v, nd):+.{nd}f}".replace("-", MINUS)
