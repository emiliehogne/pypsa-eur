#!/usr/bin/env python
"""
Illustration of load shifting for the Problem Description (fig:problem_shifting).

The figure is a schematic, not a model result: it shows one flexible appliance
group over one day, with an evening peak that is delayed to the night. The load
profile and the shift are made up for the illustration and defined below, so
the figure looks the same every time it is made.

Run on the Mac, conda env thesis-plots, from the repo root (pypsa-eur):

    python thesis-tools/problem_description.py

Writes thesis-tools/figures/3_problem_shifting.pdf (and .png).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).parent))
import plot_style as ps  # noqa: E402

HOURS = np.arange(24)
SHIFT_TIME = 4          # maximum shift time S in the illustration [h]
FROM_HOURS = [16, 17, 18]  # hours where load is reduced
DELAY = 4               # every reduced MWh is recovered this many hours later (= S)
SHARE = 0.45            # share of the load in FROM_HOURS that is shifted


def baseline():
    """Illustrative daily load of one appliance group [MW]: a small morning peak
    and a larger evening peak on top of a flat base."""
    h = HOURS
    return (1.0 + 1.2 * np.exp(-((h - 8) / 1.6) ** 2)
            + 2.4 * np.exp(-((h - 17) / 1.8) ** 2))


def shifted(base):
    """Load after shifting: SHARE of the load in FROM_HOURS is delayed by DELAY hours,
    so the total over the day is unchanged."""
    load = base.copy()
    for h in FROM_HOURS:
        moved = SHARE * base[h]
        load[h] -= moved
        load[(h + DELAY) % 24] += moved
    assert np.isclose(load.sum(), base.sum())
    return load


def plot():
    ps.apply_style()
    base = baseline()
    dr = shifted(base)
    x = HOURS
    fig, ax = ps.new_fig("full")
    down, up = dr < base - 1e-9, dr > base + 1e-9
    ax.bar(x[down], (base - dr)[down], 1.0, bottom=dr[down], color=ps.DR, alpha=0.25,
           linewidth=0, label="Downward shift (load reduced)")
    ax.bar(x[up], (dr - base)[up], 1.0, bottom=base[up], color=ps.DR, alpha=0.6,
           linewidth=0, label="Upward shift (load recovered)")
    ax.step(x, base, where="mid", color=ps.NO_DR, ls="--", label="Load without DR")
    ax.step(x, dr, where="mid", color=ps.DR, label="Load with DR")

    # shift time: from the first reduced hour to the latest hour it may be recovered
    y = max(base.max(), dr.max()) * 1.12
    h0 = FROM_HOURS[0]
    ax.annotate("", xy=(h0 - 0.5 + SHIFT_TIME, y), xytext=(h0 - 0.5, y),
                arrowprops=dict(arrowstyle="->", color=ps.TEXT, lw=1.0))
    ax.text(h0 - 0.5 + SHIFT_TIME / 2, y * 1.02, f"Shift time $S$ = {SHIFT_TIME} h",
            ha="center", va="bottom", fontsize=8)

    ax.set_xlim(-0.5, 23.5)
    ax.set_ylim(0, y * 1.15)
    ax.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Load of one appliance group")
    ax.set_yticks([])
    ax.grid(False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    ps.save_fig(fig, "3_problem_shifting", png=True)


if __name__ == "__main__":
    plot()
