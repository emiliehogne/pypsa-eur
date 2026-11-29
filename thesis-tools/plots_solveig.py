#!/usr/bin/env python
"""
Figures for 8.2.1 and 8.2.2 (Solveig), in the shared style from plot_style.py.

Run on the Mac from the repo root (the pypsa-eur folder), on branch
plots-solveig:

    python thesis-tools/plots_solveig.py

Reads:  thesis-tools/data_2050/*.csv  (output of extract_2050_results.py, made
        on Solstorm and copied here; see the top of that script)
Writes: thesis-tools/figures/8_2_1_capacity_generation.pdf (and .png)

Storage capacity is electric output: pumped hydro, battery discharger times
BATTERY_DISCHARGER_EFF and fuel cell times FUEL_CELL_EFF. Both efficiencies are
checked in EU150_2050_expansion_nodr (n.links.efficiency: "battery discharger"
0.98, "H2 Fuel Cell" 0.5).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).parent))
import plot_style as ps  # noqa: E402

DATA = Path("thesis-tools/data_2050")
FUEL_CELL_EFF = 0.5  # electric output per MW hydrogen input, checked in the 2050 network
BATTERY_DISCHARGER_EFF = 0.98  # electric output per MW from the battery, checked in the 2050 network
YEARS = {"2025": "2025", "2050": "2050"}


# ------------------------------------------------------------------ 8.2.1
def capacity_and_generation():
    """Installed capacity and annual generation per technology group, 2025 vs 2050."""
    print("8.2.1 capacity and generation mix")
    cap = pd.read_csv(DATA / "capacities.csv")

    def cap_year(y):
        c = cap[cap.run == int(y)] if cap.run.dtype != object else cap[cap.run == y]
        gen = c[c.component.isin(["Generator", "StorageUnit"])].set_index("carrier").opt
        s = gen.copy()
        links = c[c.component == "Link"].set_index("carrier").opt
        s["battery"] = links.get("battery discharger", 0.0) * BATTERY_DISCHARGER_EFF
        s["H2"] = links.get("H2 Fuel Cell", 0.0) * FUEL_CELL_EFF
        return s

    caps = pd.DataFrame({y: cap_year(y) for y in YEARS}).fillna(0).T
    caps = ps.group_carriers(caps)

    g = pd.read_csv(DATA / "generation.csv")
    g = g[g.run.isin(["2025_nodr", "2050_nodr"])]
    gen = g.pivot_table(index="run", columns="carrier", values="generation_TWh").fillna(0)
    # primary generation only: output from storage would count the same energy twice
    gen = gen.drop(columns=["PHS", "battery discharger", "H2 Fuel Cell"], errors="ignore")
    gen.index = [i[:4] for i in gen.index]
    gen = ps.group_carriers(gen)

    fig, axes = ps.pair_fig()
    for ax, df, unit in [(axes[0], caps, "Installed capacity [GW]"),
                         (axes[1], gen, "Annual generation [TWh]")]:
        bottom = np.zeros(len(df))
        x = np.arange(len(df))
        for col in df.columns:
            v = df[col].values
            if np.allclose(v, 0):
                continue
            ax.bar(x, v, 0.55, bottom=bottom, color=ps.TECH_COLORS[col], label=col,
                   edgecolor="white", linewidth=0.4)
            bottom += v
        ax.set_xticks(x, df.index)
        ax.set_ylabel(unit)
        ax.grid(axis="x", visible=False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="center left", bbox_to_anchor=(1.0, 0.5))
    ps.save_fig(fig, "8_2_1_capacity_generation", png=True)
    return caps, gen


if __name__ == "__main__":
    ps.apply_style()
    caps, gen = capacity_and_generation()
    print(caps.round(0)); print(gen.round(0))
