#!/usr/bin/env python
"""Hourly dispatch in Germany for two winter and two summer days, with and without DR (Section 8.1.6).

Reads thesis-tools/data/<run>/dispatch_<country>.csv, written on Solstorm by
8_1_6_extract.py, for the base DR run and the no-DR run. The country and
the first day of each window are read from thesis-tools/data/node_dispatch_choice.csv.
Run from the repository root:

    python thesis-tools/8_1_6_figure.py
    python thesis-tools/8_1_6_figure.py --winter 2013-01-08 --summer 2013-07-23

Writes thesis-tools/figures/8_1_6_figure.pdf (and .png) and prints the
numbers used in the text for each window.

Layout: winter on the left, summer on the right.
    Upper panels: generation per technology, storage discharge and net import above
        zero; net export and storage charging below zero; demand with and without DR
        as lines.
    Lower panels: net DR shift [GW] as bars on the left axis (positive = demand moved
        into the hour) and the price with and without DR [€/MWh] on the right axis.
The price is the average of the nodal prices in the country weighted by demand
without DR, and import/export is the flow across the national border.

The lower panels use two y-axes, an exception to the plot_style rules.
"""

import argparse
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

sys.path.append(str(Path(__file__).parent))
import plot_style as ps  # noqa: E402

DATA = Path(__file__).parent / "data"
HOURS = 48
SEASONS = ("winter", "summer")
TITLES = {"winter": "Winter, {:%d}–{:%d %B}", "summer": "Summer, {:%d}–{:%d %B}"}
# Legend names for import/export
RENAME = {"Imports": "Net import from other countries",
          "Exports": "Net export to other countries"}


def read(run: str, ident: str, start: pd.Timestamp) -> pd.DataFrame:
    df = pd.read_csv(DATA / run / f"dispatch_{ident}.csv", index_col=0, parse_dates=True)
    df = df.loc[start: start + pd.Timedelta(hours=HOURS - 1)]
    if len(df) != HOURS:
        raise SystemExit(f"{run}: only {len(df)} hours from {start:%Y-%m-%d}")
    return df


def dispatch_panel(ax, df: pd.DataFrame) -> list:
    """Dispatch with DR, drawn with ps.dispatch_plot plus storage charging below zero.
    Returns the legend entries as (handle, label) and removes the panel legend."""
    gw = df.drop(columns="price") / 1e3  # MW -> GW
    gen = gw.filter(like="gen:").rename(columns=lambda c: c[len("gen:"):])
    su = gw.filter(like="su:").rename(columns=lambda c: c[len("su:"):])
    gen = gen.add(su.clip(lower=0), fill_value=0)
    gen = gen.loc[:, gen.abs().sum() > 1e-6]
    charging = (-su.clip(upper=0)).sum(axis=1)
    if gw.load_shedding.max() > 1e-3:
        print("  NOTE: load shedding in the window, not drawn")

    imports = gw.net_import.clip(lower=0)
    exports = (-gw.net_import).clip(lower=0)
    demand = gw.load + gw.dr_up - gw.dr_down
    ps.dispatch_plot(ps.group_carriers(gen), demand, demand_nodr=gw.load, ax=ax,
                     imports=imports if imports.max() > 1e-6 else None,
                     exports=exports if exports.max() > 1e-6 else None)

    # Storage charging below the exports (added here so plot_style stays unchanged)
    patch = None
    if charging.max() > 1e-6:
        patch = ax.fill_between(charging.index, -exports.values, -exports.values - charging.values,
                                facecolor=ps.TECH_COLORS["Storage"], alpha=0.5,
                                edgecolor="white", linewidth=0.3)

    # ps.dispatch_plot makes its own legend; keep its entries and order, rename
    # import/export and put storage charging before the demand lines
    leg = ax.get_legend()
    handles = list(getattr(leg, "legend_handles", None) or leg.legendHandles)  # mpl < 3.7
    labels = [RENAME.get(t.get_text(), t.get_text()) for t in leg.get_texts()]
    leg.remove()
    if patch is not None:
        i = next(k for k, lab in enumerate(labels) if lab.startswith("Demand"))
        handles.insert(i, patch)
        labels.insert(i, "Storage charging")
    return list(zip(handles, labels))


def dr_price_panel(ax, dr: pd.DataFrame, nodr: pd.DataFrame) -> list:
    """Net DR shift [GW] as bars on the left axis, prices [€/MWh] on the right axis.
    Returns the legend entries as (handle, label)."""
    net = (dr.dr_up - dr.dr_down) / 1e3
    ax.bar(net.index, net.values, width=0.85 / 24, color=ps.DR, alpha=0.35,
           label="Net DR shift (left axis)")
    ax.axhline(0, color="#b0b0b0", lw=0.6)
    lim = max(net.abs().max() * 1.15, 1e-3)
    ax.set_ylim(-lim, lim)
    ax.set_ylabel("Net DR shift [GW]")

    ax2 = ax.twinx()
    ax2.plot(nodr.index, nodr.price.values, color=ps.NO_DR, label="Price without DR (right axis)")
    ax2.plot(dr.index, dr.price.values, color=ps.DR, label="Price with DR (right axis)")
    ax2.set_ylabel("Average price [€/MWh]")
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    return list(zip(h2 + h1, l2 + l1))


def summary(nodr: pd.DataFrame, dr: pd.DataFrame) -> None:
    """Numbers for the text."""
    print(f"  shifted in the window: {dr.dr_down.sum() / 1e3:.2f} GWh")
    demand = dr.load + dr.dr_up - dr.dr_down
    print(f"  peak demand: {nodr.load.max() / 1e3:.2f} GW without DR, "
          f"{demand.max() / 1e3:.2f} GW with DR")
    for name, p in [("without DR", nodr.price), ("with DR", dr.price)]:
        print(f"  price {name}: min {p.min():.1f}, average {p.mean():.1f}, "
              f"max {p.max():.1f} €/MWh")


def main() -> None:
    choice = pd.read_csv(DATA / "node_dispatch_choice.csv").iloc[0]
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    for season in SEASONS:
        ap.add_argument(f"--{season}", default=choice[season],
                        help=f"first day of the {season} window, YYYY-MM-DD")
    a = ap.parse_args()
    ident = choice["id"]

    ps.apply_style()
    # The repository's matplotlibrc (from PyPSA-Eur) turns on figure.autolayout, which
    # moves the panels under the legends when the figure is saved. Turned off here only.
    plt.rcParams["figure.autolayout"] = False
    fig, axes = plt.subplots(2, 2, figsize=(ps.TEXTWIDTH_IN, ps.TEXTWIDTH_IN * 0.95),
                             gridspec_kw={"height_ratios": [3, 2]}, sharex="col", layout="none")
    fig.subplots_adjust(left=0.08, right=0.92, top=0.96, bottom=0.125, wspace=0.42, hspace=0.40)

    dispatch_legends = []
    for col, season in enumerate(SEASONS):
        start = pd.Timestamp(getattr(a, season))
        print(f"8.1.6 {season}: {ident}, {start:%d %b} + {HOURS} h")
        nodr = read(choice.nodr, ident, start)
        dr = read(choice.base, ident, start)
        ax_d, ax_p = axes[0, col], axes[1, col]
        dispatch_legends.append(dispatch_panel(ax_d, dr))
        price_legend = dr_price_panel(ax_p, dr, nodr)
        summary(nodr, dr)

        end = start + pd.Timedelta(hours=HOURS - 1)
        ax_d.set_title(TITLES[season].format(start, end), loc="center")
        ax_p.set_xlim(dr.index[0], dr.index[-1])  # twinx otherwise adds margins at the ends
        ax_p.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
        ax_p.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))

    for ax in axes[1]:
        plt.setp(ax.get_xticklabels(), rotation=0, ha="center", visible=True)
    for ax in axes[0]:
        plt.setp(ax.get_xticklabels(), visible=False)

    # Same y-axis in both dispatch panels, so winter and summer can be compared
    lo = min(ax.get_ylim()[0] for ax in axes[0])
    hi = max(ax.get_ylim()[1] for ax in axes[0])
    for ax in axes[0]:
        ax.set_ylim(lo, hi)

    # One dispatch legend: summer order, plus the entries that only appear in winter
    merged = list(dispatch_legends[1])
    for h, lab in dispatch_legends[0]:
        if lab not in [m[1] for m in merged]:
            i = next(k for k, m in enumerate(merged) if m[1].startswith("Demand"))
            merged.insert(i, (h, lab))

    # Dispatch legend centred between the two rows, DR and price legend below the figure
    left = axes[0, 0].get_position().x0
    middle = (left + axes[0, 1].get_position().x1) / 2
    gap = (axes[0, 0].get_position().y0 + axes[1, 0].get_position().y1) / 2
    fig.legend(*zip(*merged), ncols=4, loc="center", bbox_to_anchor=(middle, gap),
               columnspacing=1.2)
    fig.legend(*zip(*price_legend), ncols=3, loc="upper left", bbox_to_anchor=(left, 0.14),
               columnspacing=1.2)

    path = ps.save_fig(fig, "8_1_6_figure", png=True)
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
