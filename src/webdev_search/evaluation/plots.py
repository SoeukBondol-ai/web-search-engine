"""Figures for the report, in black and gray so they print well."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np


def length_histogram(lengths: Sequence[int], path: Path) -> None:
    """Document lengths in tokens. Documents beyond the 99th percentile share the last bar."""
    from matplotlib.figure import Figure

    values = np.asarray(lengths)
    limit = float(np.percentile(values, 99))
    median = float(np.median(values))
    figure = Figure(figsize=(6.5, 3.2), dpi=200, layout="constrained")
    axes = figure.subplots()
    axes.hist(np.minimum(values, limit), bins=40, color="0.55", edgecolor="white", linewidth=0.6)
    axes.axvline(median, color="black", linewidth=1.2)
    axes.annotate(
        f"median {median:,.0f}",
        (median, 1),
        xycoords=("data", "axes fraction"),
        xytext=(5, -10),
        textcoords="offset points",
        fontsize=9,
    )
    axes.set_xlabel(f"Document length in tokens (last bar: {limit:,.0f} or more)")
    axes.set_ylabel("Documents")
    axes.spines[["top", "right"]].set_visible(False)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
