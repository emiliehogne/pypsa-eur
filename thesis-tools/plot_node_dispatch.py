#!/usr/bin/env python
"""
Figur 8.1.6: timedrift for én node over to dager i januar, uten og med DR.

Kjøres på Mac fra repo-roten, etter at extract_node_dispatch.py er kjørt på
Solstorm og thesis-tools/data/ er hentet ned:

    python thesis-tools/plot_node_dispatch.py
    python thesis-tools/plot_node_dispatch.py --start 2013-01-22   # andre dager i januar

Node, startdato og kjøringer leses fra thesis-tools/data/node_dispatch_choice.csv.
Skriver thesis-tools/figures/8_1_6_dispatch_<node>.pdf (og .png), og skriver ut
noen tall for vinduet som kan brukes i teksten.

Tre paneler med felles tidsakse: drift uten DR, drift med DR (samme y-akse) og
nodeprisen med og uten DR. Over null: produksjon per teknologi, utladning fra
hydro og PHS, og import. Under null: eksport og pumping. Toppen av stabelen er
derfor etterspørsel + eksport + pumping, ikke bare etterspørselen (linjen).
"""

import argparse
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

sys.path.append(str(Path(__file__).parent))
import plot_style as ps  # noqa: E402

DATA = Path("thesis-tools/data")
HOURS = 48


def read(run: str, node: str, start: pd.Timestamp) -> pd.DataFrame:
    df = pd.read_csv(DATA / run / f"node_dispatch_{node.replace(' ', '_')}.csv",
                     index_col=0, parse_dates=True)
    return df.loc[start: start + pd.Timedelta(hours=HOURS - 1)]


def panel(df: pd.DataFrame, ax, with_dr: bool) -> None:
    gw = df.drop(columns="price") / 1e3  # MW -> GW
    gen = gw.filter(like="gen:").rename(columns=lambda c: c[len("gen:"):])
    su = gw.filter(like="su:").rename(columns=lambda c: c[len("su:"):])
    gen = gen.add(su.clip(lower=0), fill_value=0)
    gen = gen.loc[:, gen.abs().sum() > 1e-6]
    charging = (-su.clip(upper=0)).sum(axis=1)
    if gw.load_shedding.max() > 0:
        print("  OBS: lastfrakobling i vinduet, ikke tegnet i figuren")

    exports = (-gw.net_import).clip(lower=0)
    common = dict(imports=gw.net_import.clip(lower=0), exports=exports, ax=ax)
    if with_dr:
        demand = gw.load + gw.dr_up - gw.dr_down
        ps.dispatch_plot(ps.group_carriers(gen), demand, demand_nodr=gw.load, **common)
    else:
        # Linjen heter "Demand with DR" i plot_style, men legenden i dette panelet fjernes
        ps.dispatch_plot(ps.group_carriers(gen), gw.load, **common)

    # Pumping tegnes under null, under eksporten. Gjøres her og ikke i plot_style,
    # så plot_style er uendret for de andre.
    if charging.max() > 0:
        ax.fill_between(charging.index, -exports.values, -exports.values - charging.values,
                        facecolor=ps.TECH_COLORS["Storage"], alpha=0.5, edgecolor="white",
                        linewidth=0.3, label="Storage charging")
        leg = ax.get_legend()
        old = getattr(leg, "legend_handles", None) or leg.legendHandles  # matplotlib < 3.7
        handles = list(old) + [ax.collections[-1]]
        labels = [t.get_text() for t in leg.get_texts()] + ["Storage charging"]
        ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.01, 1), ncols=1)


def summary(nodr: pd.DataFrame, dr: pd.DataFrame) -> None:
    """Tall for vinduet, til teksten."""
    print(f"  flyttet i vinduet: {dr.dr_down.sum() / 1e3:.2f} GWh ned, "
          f"{dr.dr_up.sum() / 1e3:.2f} GWh opp")
    demand = dr.load + dr.dr_up - dr.dr_down
    print(f"  høyeste etterspørsel: {nodr.load.max() / 1e3:.2f} GW uten DR, "
          f"{demand.max() / 1e3:.2f} GW med DR")
    for name, p in [("uten DR", nodr.price), ("med DR", dr.price)]:
        print(f"  pris {name}: min {p.min():.1f}, snitt {p.mean():.1f}, "
              f"maks {p.max():.1f} €/MWh")


def main() -> None:
    choice = pd.read_csv(DATA / "node_dispatch_choice.csv").iloc[0]
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--node", default=choice.node)
    ap.add_argument("--start", default=choice.start, help="første dag, YYYY-MM-DD")
    a = ap.parse_args()
    start = pd.Timestamp(a.start)
    print(f"8.1.6 Drift i {a.node}, {start:%d %b} + {HOURS} t")

    nodr = read(choice.nodr, a.node, start)
    dr = read(choice.base, a.node, start)

    ps.apply_style()
    fig, (ax_nodr, ax_dr, ax_p) = plt.subplots(
        3, 1, figsize=(ps.TEXTWIDTH_IN, ps.TEXTWIDTH_IN * 1.15), sharex=True,
        gridspec_kw={"height_ratios": [3, 3, 2]})
    panel(nodr, ax_nodr, with_dr=False)
    panel(dr, ax_dr, with_dr=True)
    ps.price_timeseries(dr.price, nodr.price, ax=ax_p)

    # Felles y-akse for de to driftspanelene, så de kan sammenlignes direkte
    lo = min(ax_nodr.get_ylim()[0], ax_dr.get_ylim()[0])
    hi = max(ax_nodr.get_ylim()[1], ax_dr.get_ylim()[1])
    for ax in (ax_nodr, ax_dr):
        ax.set_ylim(lo, hi)
    ax_nodr.get_legend().remove()  # legenden i panelet med DR har også DR-linjene
    ax_nodr.set_title("Without DR", loc="left")
    ax_dr.set_title("With DR (base case)", loc="left")

    ax_p.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
    ax_p.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    plt.setp(ax_p.get_xticklabels(), rotation=0, ha="center")
    ax_p.set_xlabel("Time (UTC)")

    summary(nodr, dr)
    path = ps.save_fig(fig, f"8_1_6_dispatch_{a.node.replace(' ', '_')}", png=True)
    print(f"  lagret: {path}")


if __name__ == "__main__":
    main()
