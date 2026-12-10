"""
Helpers for the text-led intro slides (intro_*_slide.py): bigger body text than the figure
slides, since these slides carry a few sentences instead of a chart.

Sizes (pt): lead 13 bold, detail 11 text-secondary, big number 34 bold. Sources go in one
8-pt footer line at the bottom left.
"""

from scripts.figures.style import COLOR, MARGIN_X, SIZE

LEAD = 13  # bold first line of a point
DETAIL = 11  # grey explanation under it
BIG = 34  # big number


def point(fig, x, y, lead, detail=None, marker=None, line=0.044):
    """A bold lead line and an optional grey detail (may contain \\n). An optional colored
    square marker sits left of the lead. Returns the y under the point."""
    if marker:
        fig.patches.append(_square(fig, x - 0.025, y - 0.028, marker))
    fig.text(x, y, lead, fontsize=LEAD, weight="bold", va="top")
    y -= line
    if detail:
        fig.text(x, y, detail, fontsize=DETAIL, color=COLOR["text2"], va="top", linespacing=1.35)
        y -= line * 0.95 * (detail.count("\n") + 1)
    return y - 0.025


def big_number(fig, x, y, number, label, sub=None):
    fig.text(x, y, number, fontsize=BIG, weight="bold", va="top")
    fig.text(x, y - 0.10, label, fontsize=LEAD, va="top", linespacing=1.3)
    if sub:
        fig.text(x, y - 0.10 - 0.05 * (label.count("\n") + 1), sub, fontsize=DETAIL - 1, color=COLOR["text2"],
                 va="top", linespacing=1.3)


def sources(fig, text):
    fig.text(MARGIN_X, 0.035, text, fontsize=SIZE["caption"], color=COLOR["text2"], va="bottom")


def _square(fig, x, y, color, s=0.011):
    from matplotlib.patches import Rectangle

    from scripts.figures.style import SLIDE_H_IN, SLIDE_W_IN

    return Rectangle((x, y), s, s * SLIDE_W_IN / SLIDE_H_IN, color=color, transform=fig.transFigure)
