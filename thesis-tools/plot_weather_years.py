#!/usr/bin/env python
"""Figure and table for the weather years (Section 6.2)."""

import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).parent))
import plot_style as ps  # noqa: E402

VRE = ["onwind", "offwind-ac", "offwind-dc", "offwind-float", "solar", "solar-hsat"]
LABELS = {2010: "2010 (low wind)", 2013: "2013 (normal wind)", 2020: "2020 (high wind)"}
DATA = Path(__file__).parent / "data" / "weather_years"


def plot():
    ps.apply_style()
    m = pd.read_csv(DATA / "available_monthly.csv")
    m["total"] = m[[c for c in VRE if c in m.columns]].sum(axis=1)
    tab = m.pivot(index="month", columns="year", values="total")
    annual = tab.sum()
    check = pd.read_csv(DATA / "check.csv").set_index("year")
    for y in annual.index:
        assert abs(annual[y] - check.at[y, "available_wind_solar_TWh"]) < 1e-6, y

    fig, ax = ps.new_fig("full")
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    for y, marker, color in zip(sorted(tab.columns), ["o", "s", "^"], ps.sequential(3)):
        total = f"{annual[y]:,.0f}".replace(",", " ")
        ax.plot(range(1, 13), tab[y].values, marker=marker, markersize=5, color=color,
                label=f"{LABELS[y]}: {total} TWh/yr")
    ax.set_xticks(range(1, 13), months)
    ax.set_ylabel("Available wind + solar energy [TWh/month]")
    ax.legend()
    ps.save_fig(fig, "6_2_weather_years_monthly", png=True)

    ref = annual[2013]
    rows = []
    for k, y in enumerate(sorted(annual.index), start=1):
        rel = "--" if y == 2013 else f"${100 * (annual[y] / ref - 1):+.1f}$\\,\\%"
        name = LABELS[y]
        val = f"{annual[y]:,.0f}".replace(",", "\\,")
        rows.append(f"        Scenario {k} & {name} & {val} & {rel} \\\\")
    tex = "\n".join([
        "\\begin{table}[htbp]",
        "    \\centering",
        "    \\caption{Total available wind and solar energy in the three weather years,",
        "             calculated with the installed capacities for 2025.}",
        "    \\label{tab:weather_years}",
        "    \\begin{tabular}{llrr}",
        "        \\toprule",
        "        Scenario & Weather year & Wind and solar [TWh/yr] & Relative to 2013 \\\\",
        "        \\midrule",
        *rows,
        "        \\bottomrule",
        "    \\end{tabular}",
        "\\end{table}",
        "",
    ])
    ps.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    (ps.TABLE_DIR / "6_2_weather_years.tex").write_text(tex)
    print(annual.round(1).to_string())
    print("2020 vs 2010: {:+.1f} %".format(100 * (annual[2020] / annual[2010] - 1)))
    print("2013 vs 2010: {:+.1f} %, 2013 vs 2020: {:+.1f} %".format(
        100 * (annual[2013] / annual[2010] - 1), 100 * (annual[2013] / annual[2020] - 1)))


if __name__ == "__main__":
    plot()
