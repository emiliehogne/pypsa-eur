#!/usr/bin/env python
"""
Figur 8.1.6: timedrift for et helt land (eller én node) over to dager om vinteren
og to dager om sommeren, uten og med DR.

Kjøres på Mac fra repo-roten, etter at extract_node_dispatch.py er kjørt på
Solstorm og thesis-tools/data/ er hentet ned:

    python thesis-tools/plot_node_dispatch.py
    python thesis-tools/plot_node_dispatch.py --winter 2013-01-22 --summer 2013-07-08

Land/node og startdager leses fra thesis-tools/data/node_dispatch_choice.csv. Hele
året er hentet ut, så andre dager kan prøves med --winter/--summer uten ny kjøring på
Solstorm. Skriver thesis-tools/figures/8_1_6_dispatch_<id>_winter.pdf og
..._summer.pdf (og .png), og skriver ut noen tall for hvert vindu til teksten.
For et land er prisen snittet av nodeprisene veid med etterspørselen (skriv det i
figurteksten), og import/eksport er bare flyt over grensen.

Fire paneler med felles tidsakse:
    1. drift uten DR
    2. drift med DR (samme y-akse som 1)
    3. netto DR-flytting (opp = etterspørsel flyttet inn i timen)
    4. prisen med og uten DR
I driftspanelene: over null produksjon per teknologi, utladning fra hydro og PHS, og
netto import. Under null netto eksport og pumping. Toppen av stabelen er derfor
etterspørsel + eksport + pumping, ikke bare etterspørselen (linjen).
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
LEVEL = "country"  # settes i main() fra valgfila


def read(run: str, ident: str, start: pd.Timestamp) -> pd.DataFrame:
    df = pd.read_csv(DATA / run / f"dispatch_{ident}.csv", index_col=0, parse_dates=True)
    return df.loc[start: start + pd.Timedelta(hours=HOURS - 1)]


def relegend(ax, charging) -> None:
    """Nye navn på import/eksport, og pumping med i legenden hvis den er tegnet."""
    leg = ax.get_legend()
    handles = list(getattr(leg, "legend_handles", None) or leg.legendHandles)
    labels = [RENAME[LEVEL].get(t.get_text(), t.get_text()) for t in leg.get_texts()]
    if charging is not None:
        i = next(k for k, lab in enumerate(labels) if lab.startswith("Demand"))
        handles.insert(i, charging)
        labels.insert(i, "Storage charging")
    ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.01, 1), ncols=1)


def panel(df: pd.DataFrame, ax, with_dr: bool) -> None:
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
    common = dict(imports=imports if imports.max() > 1e-6 else None,
                  exports=exports if exports.max() > 1e-6 else None, ax=ax)
    if with_dr:
        demand = gw.load + gw.dr_up - gw.dr_down
        ps.dispatch_plot(ps.group_carriers(gen), demand, demand_nodr=gw.load, **common)
    else:
        # Linjen heter "Demand with DR" i plot_style, men legenden i dette panelet fjernes
        ps.dispatch_plot(ps.group_carriers(gen), gw.load, **common)

    # Pumping tegnes under null, under utflyten. Gjøres her og ikke i plot_style,
    # så plot_style er uendret for de andre.
    patch = None
    if charging.max() > 1e-6:
        patch = ax.fill_between(charging.index, -exports.values, -exports.values - charging.values,
                                facecolor=ps.TECH_COLORS["Storage"], alpha=0.5,
                                edgecolor="white", linewidth=0.3)
    relegend(ax, patch)


def dr_panel(df: pd.DataFrame, ax) -> None:
    """Netto DR-flytting [GW]: + = etterspørsel flyttet inn i timen, - = ut."""
    net = (df.dr_up - df.dr_down) / 1e3
    ax.bar(net.index, net.values, width=0.85 / 24, color=ps.DR, label="Net DR shift")
    ax.axhline(0, color="#b0b0b0", lw=0.6)
    lim = max(net.abs().max() * 1.15, 1e-3)
    ax.set_ylim(-lim, lim)
    ax.set_ylabel("DR [GW]")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), ncols=1)


def summary(nodr: pd.DataFrame, dr: pd.DataFrame) -> None:
    """Tall for vinduet, til teksten."""
    print(f"  flyttet i vinduet: {dr.dr_down.sum() / 1e3:.2f} GWh")
    demand = dr.load + dr.dr_up - dr.dr_down
    print(f"  høyeste etterspørsel: {nodr.load.max() / 1e3:.2f} GW uten DR, "
          f"{demand.max() / 1e3:.2f} GW med DR")
    share = nodr.net_import.clip(lower=0).sum() / nodr.load.sum() * 100
    print(f"  netto import (uten DR, timer med import): {share:.0f} % av etterspørselen")
    for name, p in [("uten DR", nodr.price), ("med DR", dr.price)]:
        print(f"  pris {name}: min {p.min():.1f}, snitt {p.mean():.1f}, "
              f"maks {p.max():.1f} €/MWh")


def figure(choice, ident: str, start: pd.Timestamp, season: str) -> None:
    print(f"8.1.6 {season}: {ident}, {start:%d %b} + {HOURS} t")
    nodr = read(choice.nodr, ident, start)
    dr = read(choice.base, ident, start)
    if len(dr) != HOURS:
        raise SystemExit(f"Fant bare {len(dr)} timer fra {start:%Y-%m-%d}")

    fig, (ax_nodr, ax_dr, ax_shift, ax_p) = plt.subplots(
        4, 1, figsize=(ps.TEXTWIDTH_IN, ps.TEXTWIDTH_IN * 1.35), sharex=True,
        gridspec_kw={"height_ratios": [3, 3, 1.3, 2]})
    panel(nodr, ax_nodr, with_dr=False)
    panel(dr, ax_dr, with_dr=True)
    dr_panel(dr, ax_shift)
    ylabel = "Mean price [€/MWh]" if LEVEL == "country" else "Price [€/MWh]"
    ps.price_timeseries(dr.price, nodr.price, ax=ax_p, ylabel=ylabel)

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
    path = ps.save_fig(fig, f"8_1_6_dispatch_{ident}_{season}", png=True)
    print(f"  lagret: {path}")


def main() -> None:
    global LEVEL
    choice = pd.read_csv(DATA / "node_dispatch_choice.csv").iloc[0]
    LEVEL = choice.level
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    for season in SEASONS:
        ap.add_argument(f"--{season}", default=choice[season],
                        help=f"første dag i {season}-vinduet, YYYY-MM-DD")
    a = ap.parse_args()

    ps.apply_style()
    for season in SEASONS:
        figure(choice, choice["id"], pd.Timestamp(getattr(a, season)), season)


if __name__ == "__main__":
    main()
