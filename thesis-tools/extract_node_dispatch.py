#!/usr/bin/env python
"""
Hent ut timedrift for én representativ node, til figur 8.1.6 (drift uten og med DR,
to dager om vinteren og to dager om sommeren).

Kjøres på Solstorm (der nettverkene ligger), på en compute-node, fra egen repo:

    pixi run python thesis-tools/extract_node_dispatch.py --results /home/emililho/pypsa-eur-thesis/results
    pixi run python thesis-tools/extract_node_dispatch.py --results ... --node "DE2 9AC"
    pixi run python thesis-tools/extract_node_dispatch.py --results ... --winter 2013-01-10 --summer 2013-07-15

Valg av node (uten --node): blant AC-nodene i --country (standard DE) velges noden
som ligger nærmest medianen i landet på tre mål samtidig, målt i rangering
(persentil):
    - etterspørsel per år
    - andel av etterspørselen som flyttes av DR (basecaset)
    - netto import fra andre noder som andel av etterspørselen (basecaset)
Kandidatene skrives ut, og hele tabellen lagres, så en annen node kan velges med --node.

Valg av dager (uten --winter/--summer): blant alle 48-timersvinduer (start kl. 00 UTC)
i januar og i juli velges vinduet der energien DR flytter i noden er nærmest
medianen for måneden, altså et typisk vindu og ikke det mest ekstreme. De mest
aktive vinduene skrives også ut.

Leser <results>/<run>/networks/solved_2025.nc for --base og --nodr (--results er
standard "results", men kan peke til en annens mappe). Skriver alltid til
thesis-tools/data/ i mappen skriptet kjøres fra:

    node_ranking_<land>.csv             mål per node og avstand fra medianen (base)
    node_dispatch_choice.csv            valgt node og startdager (leses av plottet)
    <run>/node_dispatch_<node>.csv      timeserier for hele året [MW], begge kjøringer

Kolonner i node_dispatch: gen:<carrier> (generatorer), su:<carrier> (hydro og PHS,
positiv = produksjon, negativ = pumping), net_import (fra andre noder), load,
load_shedding, dr_up, dr_down, price [€/MWh]. Balansen i noden sjekkes og skrives ut:
produksjon + lager + netto import + lastfrakobling = last + dr_up - dr_down.
"""

import argparse
from pathlib import Path

import pandas as pd
import pypsa

OUT = Path("thesis-tools/data")
HOURS = 48                            # lengden på vinduet i figuren
SEASONS = {"winter": 1, "summer": 7}  # måned for hvert vindu


def safe(node: str) -> str:
    return node.replace(" ", "_")


def load_network(results: str, run: str) -> pypsa.Network:
    fn = f"{results}/{run}/networks/solved_2025.nc"
    print(f"--- {run}: leser {fn}")
    return pypsa.Network(fn)


def branches(n: pypsa.Network):
    """Linjer, transformatorer og linker som er handel mellom noder (ikke DR)."""
    return [(n.lines, n.lines_t), (n.transformers, n.transformers_t),
            (n.links[~n.links.carrier.str.startswith("DR ")], n.links_t)]


def dr_links(n: pypsa.Network, direction: str) -> pd.DataFrame:
    dr = n.links[n.links.carrier.str.startswith("DR ")]
    return dr[dr.carrier.str.endswith(f" {direction}")]


def rank_nodes(n: pypsa.Network, country: str) -> pd.DataFrame:
    """Etterspørsel, DR-andel og importandel per AC-node i landet, og avstand fra medianen."""
    w = n.snapshot_weightings.generators
    ac = n.buses.index[(n.buses.carrier == "AC") & (n.buses.country == country)]

    load = n.loads_t.p.mul(w, axis=0).sum().groupby(n.loads.bus).sum()
    demand = load.reindex(ac, fill_value=0)

    down = dr_links(n, "down")
    shifted = (n.links_t.p0.reindex(columns=down.index, fill_value=0).mul(w, axis=0).sum()
               .groupby(down.bus1).sum().reindex(ac, fill_value=0))

    # Netto import per node: minus det noden leverer inn i linjer og linker (pX = uttak i bus X)
    net_import = pd.Series(0.0, index=n.buses.index)
    for static, dynamic in branches(n):
        for end in ("0", "1"):
            e = dynamic[f"p{end}"].reindex(columns=static.index, fill_value=0).mul(w, axis=0).sum()
            net_import = net_import.sub(e.groupby(static[f"bus{end}"]).sum(), fill_value=0)
    net_import = net_import.reindex(ac, fill_value=0)

    df = pd.DataFrame({
        "demand_TWh": demand / 1e6,
        "shifted_GWh": shifted / 1e3,
        "shifted_share_pct": shifted / demand * 100,
        "net_import_TWh": net_import / 1e6,
        "import_share_pct": net_import / demand * 100,
    })
    # Avstand fra medianen: |persentil - 0.5| summert over de tre målene (0 = helt typisk)
    measures = ["demand_TWh", "shifted_share_pct", "import_share_pct"]
    df["distance"] = sum((df[m].rank(pct=True) - 0.5).abs() for m in measures)
    return df.sort_values("distance")


def node_series(n: pypsa.Network, node: str) -> pd.DataFrame:
    """Timeserier [MW] for noden, hele året."""
    gens = n.generators[n.generators.bus == node]
    gen = n.generators_t.p.reindex(columns=gens.index, fill_value=0).T.groupby(gens.carrier).sum().T
    gen = gen.reindex(n.snapshots, fill_value=0)
    shed = gen.pop("load") if "load" in gen else pd.Series(0.0, index=n.snapshots)
    out = gen.add_prefix("gen:")

    su = n.storage_units[n.storage_units.bus == node]
    if len(su):
        sp = n.storage_units_t.p.reindex(columns=su.index, fill_value=0)
        out = out.join(sp.T.groupby(su.carrier).sum().T.add_prefix("su:"))
    if (n.stores.bus == node).any():
        print(f"    OBS: stores på {node} er ikke med i uttrekket")

    # Netto import fra andre noder. DR-linkene går til DR-bussen i samme node og er
    # ikke handel, så de holdes utenfor.
    withdrawn = pd.Series(0.0, index=n.snapshots)
    for static, dynamic in branches(n):
        for end in ("0", "1"):
            idx = static.index[static[f"bus{end}"] == node]
            if len(idx):
                withdrawn += dynamic[f"p{end}"].reindex(columns=idx, fill_value=0).sum(axis=1)
    out["net_import"] = -withdrawn

    loads = n.loads.index[n.loads.bus == node]
    out["load"] = n.loads_t.p.reindex(columns=loads, fill_value=0).sum(axis=1)
    out["load_shedding"] = shed

    up = dr_links(n, "up")
    down = dr_links(n, "down")
    up = up.index[up.bus0 == node]
    down = down.index[down.bus1 == node]
    out["dr_up"] = n.links_t.p0.reindex(columns=up, fill_value=0).sum(axis=1)
    out["dr_down"] = n.links_t.p0.reindex(columns=down, fill_value=0).sum(axis=1)

    out["price"] = n.buses_t.marginal_price[node]

    supply = (out.filter(like="gen:").sum(axis=1) + out.filter(like="su:").sum(axis=1)
              + out.net_import + out.load_shedding)
    residual = supply - (out.load + out.dr_up - out.dr_down)
    print(f"    balanse i {node}: største avvik {residual.abs().max():.3f} MW")
    if out.load_shedding.max() > 1:
        print(f"    OBS: lastfrakobling i løpet av året, maks {out.load_shedding.max():.1f} MW")
    return out


def write(n: pypsa.Network, node: str, run: str) -> pd.DataFrame:
    df = node_series(n, node)
    path = OUT / run / f"node_dispatch_{safe(node)}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.round(3).to_csv(path)
    print(f"    skrevet: {path}")
    return df


def pick_window(base: pd.DataFrame, month: int, season: str) -> pd.Timestamp:
    """Startdag (kl. 00) for det typiske 48-timersvinduet i måneden: flyttet energi nærmest medianen."""
    days = base.index[base.index.month == month].normalize().unique()
    rows = {}
    for day in days:
        win = base.loc[day: day + pd.Timedelta(hours=HOURS - 1)]
        if len(win) == HOURS and (win.index.month == month).all():
            rows[day] = {"shifted_MWh": win.dr_down.sum(),
                         "price_spread": win.price.max() - win.price.min()}
    df = pd.DataFrame(rows).T
    median = df.shifted_MWh.median()
    choice = (df.shifted_MWh - median).abs().idxmin()
    print(f"    {season}: flyttet energi per 48 t i noden, median {median:.0f} MWh")
    print(f"    mest aktive vinduer ({season}):")
    print(df.sort_values("shifted_MWh", ascending=False).head(3).round(1).to_string())
    print(f"    valgt (typisk) {season}: {choice:%Y-%m-%d}, {df.shifted_MWh[choice]:.0f} MWh")
    return choice


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results",
                    help="mappen med kjøringene, f.eks. /home/emililho/pypsa-eur-thesis/results")
    ap.add_argument("--base", default="EU150_w13_plow_smid_g_dr")
    ap.add_argument("--nodr", default="EU150_w13_base_nodr")
    ap.add_argument("--country", default="DE")
    ap.add_argument("--node", help='f.eks. "DE2 9AC". Standard: velges automatisk')
    ap.add_argument("--winter", help="første dag i vintervinduet, YYYY-MM-DD")
    ap.add_argument("--summer", help="første dag i sommervinduet, YYYY-MM-DD")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    n = load_network(a.results, a.base)
    rank = rank_nodes(n, a.country)
    rank.round(3).to_csv(OUT / f"node_ranking_{a.country}.csv")
    print(f"    medianer i {a.country}:")
    print(rank.drop(columns="distance").median().round(2).to_string())
    print("    noder nærmest medianen (distance = 0 er helt typisk):")
    print(rank.head(8).round(2).to_string())
    node = a.node or rank.index[0]
    if node not in n.buses.index:
        raise SystemExit(f"Fant ikke noden {node!r}")
    print(f"    valgt node: {node}")
    base = write(n, node, a.base)
    del n

    n = load_network(a.results, a.nodr)
    write(n, node, a.nodr)
    del n

    starts = {}
    for season, month in SEASONS.items():
        given = getattr(a, season)
        starts[season] = pd.Timestamp(given) if given else pick_window(base, month, season)
    pd.DataFrame([{"node": node, "winter": f"{starts['winter']:%Y-%m-%d}",
                   "summer": f"{starts['summer']:%Y-%m-%d}",
                   "base": a.base, "nodr": a.nodr}]).to_csv(
        OUT / "node_dispatch_choice.csv", index=False)
    print(f"    skrevet: {OUT / 'node_dispatch_choice.csv'}")


if __name__ == "__main__":
    main()
