"""Matplotlib style and the small helpers every plot module shares."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

# Colours used across the figures
BLUE = "#3498db"  # training time / in-situ-3dgrut / 1K
RED = "#e74c3c"  # Grendel-GS / 2K
GREEN = "#2ecc71"
PURPLE = "#9b59b6"  # quality

# Upper y limit of PSNR axes in the scaling plots (dB)
PSNR_AXIS_MAX = 60


def setup_plot_style() -> None:
    """Configure matplotlib style for consistent plots."""
    plt.style.use("seaborn-v0_8-white")
    plt.rcParams.update({
        "figure.figsize": (10, 6),
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "legend.fontsize": 10,
        "figure.dpi": 150,
        "axes.grid": False,
    })


def save_figure(fig, path: Path, *, dpi: Optional[int] = None, bbox_inches: Optional[str] = None) -> Path:
    """Apply the tight layout, write the figure to ``path``, close it and return the path."""
    fig.tight_layout()
    kwargs = {}
    if dpi is not None:
        kwargs["dpi"] = dpi
    if bbox_inches is not None:
        kwargs["bbox_inches"] = bbox_inches
    fig.savefig(path, **kwargs)
    plt.close(fig)
    return path


def tab10(n: int = 10) -> np.ndarray:
    return plt.cm.tab10(np.linspace(0, 1, n))
