#!/usr/bin/env python
"""
Figur 8.1.6: timedrift for et land (eller én node) over to typiske arbeidsdager om
vinteren og to om sommeren, med DR.

Kjøres på Mac fra repo-roten, etter at extract_node_dispatch.py er kjørt på
Solstorm og thesis-tools/data/ er hentet ned:

    python thesis-tools/plot_dispatch.py
    python thesis-tools/plot_dispatch.py --winter 2013-01-08 --summer 2013-07-23

Land/node og startdager leses fra thesis-tools/data/node_dispatch_choice.csv. Hele året
er hentet ut, så andre dager kan prøves med --winter/--summer uten ny kjøring på
Solstorm. Skriver thesis-tools/figures/8_1_6_dispatch_<id>_winter.pdf og ..._summer.pdf
(og .png), og skriver ut noen tall for hvert vindu til teksten.

To paneler med felles tidsakse:
    1. drift med DR: over null produksjon per teknologi, utladning fra lager og netto
       import; under null netto eksport og pumping. Toppen av stabelen er derfor
       etterspørsel + eksport + pumping. Linjene er etterspørselen med og uten DR.
    2. netto DR-flytting [GW] som søyler på venstre akse (+ = etterspørsel flyttet inn
       i timen) og prisen med og uten DR [€/MWh] som linjer på høyre akse.

Panel 2 har to y-akser, som er et unntak fra regelen i plot_style. For et land er
prisen snittet av nodeprisene veid med etterspørselen (skriv det i figurteksten), og
import/eksport er bare flyt over grensen.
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
SEASONS = ("winter", "summer")
# Navn på import/eksport i legenden. For en node er det flyt fra andre noder, også innenlands.
RENAME = {
    "country": {"Imports": "Net import from other countries",
                "Exports": "Net export to other countries"},
    "node": {"Imports": "Net inflow from other nodes",
             "Exports": "Net outflow to other nodes"},
}
LEGEND_X = 1.12  # legendene til høyre for høyre y-akse


def read(run: str, ident: str, start: pd.Timestamp) -> pd.DataFrame:
    df = pd.read_csv(DATA / run / f"dispatch_{ident}.csv", index_col=0, parse_dates=True)
    return df.loc[start: start + pd.Timedelta(hours=HOURS - 1)]


def dispatch_panel(ax, df: pd.DataFrame, level: str) -> None:
    """Drift med DR. Bruker ps.dispatch_plot og legger til pumping under null."""
    gw = df.drop(columns="price") / 1e3  # MW -> GW
    gen = gw.filter(like="gen:").rename(columns=lambda c: c[len("gen:"):])
    su = gw.filter(like="su:").rename(columns=lambda c: c[len("su:"):])
    gen = gen.add(su.clip(lower=0), fill_value=0)
    gen = gen.loc[:, gen.abs().sum() > 1e-6]
    charging = (-su.clip(upper=0)).sum(axis=1)
    if gw.load_shedding.max() > 1e-3:
        print("  OBS: lastfrakobling i vinduet, ikke tegnet i figuren")

    imports = gw.net_import.clip(lower=0)
    exports = (-gw.net_import).clip(lower=0)
    demand = gw.load + gw.dr_up - gw.dr_down
    ps.dispatch_plot(ps.group_carriers(gen), demand, demand_nodr=gw.load, ax=ax,
                     imports=imports if imports.max() > 1e-6 else None,
                     exports=exports if exports.max() > 1e-6 else None)

    # Pumping under null, under eksporten (gjøres her så plot_style er uendret)
    patch = None
    if charging.max() > 1e-6:
        patch = ax.fill_between(charging.index, -exports.values, -exports.values - charging.values,
                                facecolor=ps.TECH_COLORS["Storage"], alpha=0.5,
                                edgecolor="white", linewidth=0.3)

    # Ny legende: nye navn på import/eksport, og pumping før etterspørselslinjene
    leg = ax.get_legend()
    handles = list(getattr(leg, "legend_handles", None) or leg.legendHandles)  # mpl < 3.7
    labels = [RENAME[level].get(t.get_text(), t.get_text()) for t in leg.get_texts()]
    if patch is not None:
        i = next(k for k, lab in enumerate(labels) if lab.startswith("Demand"))
        handles.insert(i, patch)
        labels.insert(i, "Storage charging")
    ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(LEGEND_X, 1), ncols=1)


def dr_price_panel(ax, dr: pd.DataFrame, nodr: pd.DataFrame, level: str) -> None:
    """DR-søyler [GW] på venstre akse, priser [€/MWh] på høyre akse."""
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
    ax2.set_ylabel("Average price [€/MWh]" if level == "country" else "Price [€/MWh]")
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h2 + h1, l2 + l1, loc="upper left", bbox_to_anchor=(LEGEND_X, 1), ncols=1)


def summary(nodr: pd.DataFrame, dr: pd.DataFrame) -> None:
    """Tall for vinduet, til teksten."""
    print(f"  flyttet i vinduet: {dr.dr_down.sum() / 1e3:.2f} GWh")
    demand = dr.load + dr.dr_up - dr.dr_down
    print(f"  høyeste etterspørsel: {nodr.load.max() / 1e3:.2f} GW uten DR, "
          f"{demand.max() / 1e3:.2f} GW med DR")
    for name, p in [("uten DR", nodr.price), ("med DR", dr.price)]:
        print(f"  pris {name}: min {p.min():.1f}, snitt {p.mean():.1f}, "
              f"maks {p.max():.1f} €/MWh")


def figure(choice, start: pd.Timestamp, season: str) -> None:
    ident = choice["id"]
    print(f"8.1.6 {season}: {ident}, {start:%d %b} + {HOURS} t")
    nodr = read(choice.nodr, ident, start)
    dr = read(choice.base, ident, start)
    if len(dr) != HOURS:
        raise SystemExit(f"Fant bare {len(dr)} timer fra {start:%Y-%m-%d}")

    fig, (ax_d, ax_p) = plt.subplots(
        2, 1, figsize=(ps.TEXTWIDTH_IN, ps.TEXTWIDTH_IN * 0.9), sharex=True,
        gridspec_kw={"height_ratios": [3, 2]})
    dispatch_panel(ax_d, dr, choice.level)
    dr_price_panel(ax_p, dr, nodr, choice.level)

    ax_p.set_xlim(dr.index[0], dr.index[-1])  # twinx legger ellers til marg i endene
    ax_p.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
    ax_p.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    plt.setp(ax_p.get_xticklabels(), rotation=0, ha="center")
    ax_p.set_xlabel("Time (UTC)")

    summary(nodr, dr)
    path = ps.save_fig(fig, f"8_1_6_dispatch_{ident}_{season}", png=True)
    print(f"  lagret: {path}")


def main() -> None:
    choice = pd.read_csv(DATA / "node_dispatch_choice.csv").iloc[0]
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    for season in SEASONS:
        ap.add_argument(f"--{season}", default=choice[season],
                        help=f"første dag i {season}-vinduet, YYYY-MM-DD")
    a = ap.parse_args()

    ps.apply_style()
    for season in SEASONS:
        figure(choice, pd.Timestamp(getattr(a, season)), season)


if __name__ == "__main__":
    main()
