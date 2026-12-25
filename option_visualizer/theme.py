"""
Visual identity shared with Strategy Forge (github.com/CalaveraJack/strategy_forge): warm black, Sarif gold, thin brass lines, square corners
and one angular motif, the corner bracket.
"""

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

BACKGROUND = "#0c0a07"
PANEL = "#15120d"
PANEL_2 = "#1d1911"
TEXT = "#efe5cf"
MUTED = "#a39881"
BORDER = "#3a3020"
GRID = "#2a2418"

GOLD = "#e3a33b"
EMBER = "#e2773a"
BRASS = "#b9a45a"
GREEN = "#3ca17b"
RED = "#c9593d"

KNOCKED = {"in": GREEN, "out": RED}


def calc_display_font() -> str:
    """
    This function picks the display font: Rajdhani if installed, else Segoe UI, else matplotlib's default.

    Parameters
    ----------
    None

    Returns
    -------
    str
        Font family name.
    """
    installed = {font.name for font in font_manager.fontManager.ttflist}
    for family in ("Rajdhani", "Segoe UI"):
        if family in installed:
            return family
    return "DejaVu Sans"


RC_PARAMS = {
    "figure.facecolor": BACKGROUND,
    "axes.facecolor": PANEL,
    "axes.edgecolor": BORDER,
    "axes.labelcolor": MUTED,
    "axes.titlecolor": TEXT,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": TEXT,
    "font.family": calc_display_font(),
    "legend.facecolor": PANEL_2,
    "legend.edgecolor": BORDER,
    "legend.labelcolor": TEXT,
    "legend.fancybox": False,
    "savefig.facecolor": BACKGROUND,
}


def draw_corner_bracket(figure: plt.Figure, ax: plt.Axes, size: float = 0.012) -> None:
    """
    This function draws the corner bracket motif on the top-left corner of a panel.

    Parameters
    ----------
    figure : plt.Figure
        Figure holding the panel.
    ax : plt.Axes
        Panel to mark.
    size : float
        Arm length as a fraction of the figure width.

    Returns
    -------
    None
        The bracket is added to the figure.
    """
    box = ax.get_position()
    width, height = figure.get_size_inches()
    arm_x, arm_y = size, size * width / height

    figure.add_artist(
        Line2D(
            [box.x0, box.x0, box.x0 + arm_x],
            [box.y1 - arm_y, box.y1, box.y1],
            color=EMBER, linewidth=2, solid_joinstyle="miter", transform=figure.transFigure,
        )
    )
