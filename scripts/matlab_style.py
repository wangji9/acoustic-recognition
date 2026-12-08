"""Shared MATLAB-style publication plotting configuration and helpers."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Classic MATLAB R2014b+ color order
MATLAB_BLUE = "#0072BD"
MATLAB_ORANGE = "#D95319"
MATLAB_YELLOW = "#EDB120"
MATLAB_PURPLE = "#7E2F8E"
MATLAB_GREEN = "#77AC30"
MATLAB_CYAN = "#4DBEEE"
MATLAB_CRIMSON = "#A2142F"
MATLAB_PALETTE = [
    MATLAB_BLUE, MATLAB_ORANGE, MATLAB_YELLOW,
    MATLAB_PURPLE, MATLAB_GREEN, MATLAB_CYAN, MATLAB_CRIMSON,
]


def apply_matlab_style():
    """Apply crisp, boxed-axes MATLAB publication styling."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "normal",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#222222",
        "axes.linewidth": 0.9,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.grid": True,
        "grid.color": "#cbd5e1",
        "grid.linestyle": "-",
        "grid.linewidth": 0.55,
        "grid.alpha": 0.45,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.frameon": False,
        "legend.fontsize": 8.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
    })


def save_matlab_fig(fig, png_path: Path, also_pdf: bool = True):
    """Atomically save a 300-DPI PNG (and optional vector PDF) figure."""
    png_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_png = png_path.with_name(png_path.stem + ".tmp.png")
    fig.savefig(tmp_png, format="png", dpi=300, bbox_inches="tight", facecolor="white")
    os.replace(tmp_png, png_path)
    if also_pdf:
        pdf_path = png_path.with_suffix(".pdf")
        tmp_pdf = png_path.with_name(png_path.stem + ".tmp.pdf")
        fig.savefig(tmp_pdf, format="pdf", bbox_inches="tight", facecolor="white")
        os.replace(tmp_pdf, pdf_path)
    plt.close(fig)
