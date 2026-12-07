"""Save each notebook figure in presentation-ready raster and vector formats."""

from pathlib import Path

import matplotlib as mpl
from matplotlib import pyplot as plt


def style():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 13, "axes.labelsize": 13,
        "axes.titleweight": "semibold", "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#193142", "text.color": "#193142", "figure.facecolor": "white",
        "savefig.facecolor": "white", "axes.axisbelow": True, "figure.dpi": 115,
        "svg.hashsalt": "closed-loop-surrogates-v3", "svg.fonttype": "none",
    })


def show(figure, name, folder=Path("assets/slides")):
    """Export at twice a 120-pixel-per-inch slide preview, then display inline."""
    folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(folder / f"{name}.png", dpi=240)
    figure.savefig(folder / f"{name}.svg", metadata={"Date": None})
    plt.show()
    plt.close(figure)
