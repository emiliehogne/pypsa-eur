#!/usr/bin/env python
"""
Hent ut timedrift for én node i januar, til figur 8.1.6 (drift uten og med DR).

Kjøres på Solstorm (der nettverkene ligger), på en compute-node, fra ~/pypsa-eur-thesis:

    pixi run python thesis-tools/extract_node_dispatch.py
    pixi run python thesis-tools/extract_node_dispatch.py --node "DE0 12" --start 2013-01-17
    pixi run python thesis-tools/extract_node_dispatch.py --results /home/emililho/pypsa-eur-thesis/results

Uten --node velges noden automatisk: blant nodene i --country (standard DE) med
etterspørsel over medianen i landet, den med mest flyttet energi i basecaset.
Uten --start velges de 48 timene i januar (start kl. 00 UTC) med størst
prisforskjell (maks - min) på noden i kjøringen uten DR.

Leser <results>/<run>/networks/solved_2025.nc for --base og --nodr (--results er
standard "results", men kan peke til en annens mappe). Skriver alltid til
thesis-tools/data/ i mappen skriptet kjøres fra:

    node_ranking_<land>.csv             etterspørsel og flyttet energi per node (base)
    node_dispatch_choice.csv            valgt node og startdato (leses av plottet)
    <run>/node_dispatch_<node>.csv      timeserier for hele januar [MW], begge kjøringer

Kolonner i node_dispatch: gen:<carrier> (generatorer), su:<carrier> (hydro og PHS,
positiv = produksjon, negativ = pumping), net_import, load, load_shedding, dr_up,
dr_down, price [€/MWh]. Balansen i noden sjekkes og skrives ut:
produksjon + lager + netto import + lastfrakobling = last + dr_up - dr_down.
"""

import argparse
from pathlib import Path

import pandas as pd
import pypsa

OUT = Path("thesis-tools/data")
MONTH = 1   # januar
HOURS = 48  # lengden på vinduet i figuren


def safe(node: str) -> str:
    return node.replace(" ", "_")


def load_network(results: str, run: str) -> pypsa.Network:
    fn = f"{results}/{run}/networks/solved_2025.nc"
    print(f"--- {run}: leser {fn}")
    return pypsa.Network(fn)


def rank_nodes(n: pypsa.Network, country: str) -> pd.DataFrame:
    """Etterspørsel og flyttet energi (sum av L_down) per AC-node i landet."""
    w = n.snapshot_weightings.generators
    ac = n.buses.index[(n.buses.carrier == "AC") & (n.buses.country == country)]
    load = n.loads_t.p.T.groupby(n.loads.bus).sum().T
    demand = load.reindex(columns=ac, fill_value=0).mul(w, axis=0).sum()
    down = n.links[n.links.carrier.str.startswith("DR ")
                   & n.links.carrier.str.endswith(" down")]
    shifted = (n.links_t.p0.reindex(columns=down.index, fill_value=0).mul(w, axis=0).sum()
               .groupby(down.bus1).sum().reindex(ac, fill_value=0))
    df = pd.DataFrame({"demand_TWh": demand / 1e6, "shifted_GWh": shifted / 1e3})
    df["shifted_share_pct"] = df.shifted_GWh / (df.demand_TWh * 1e3) * 100
    return df.sort_values("shifted_GWh", ascending=False)


def pick_node(rank: pd.DataFrame) -> str:
    """Mest flyttet energi blant nodene med etterspørsel over medianen i landet."""
    big = rank[rank.demand_TWh >= rank.demand_TWh.median()]
    return big.shifted_GWh.idxmax()


def node_series(n: pypsa.Network, node: str) -> pd.DataFrame:
    """Timeserier [MW] for noden i januar."""
    jan = n.snapshots[n.snapshots.month == MONTH]

    gens = n.generators[n.generators.bus == node]
    gen = (n.generators_t.p.reindex(columns=gens.index, fill_value=0).loc[jan]
           .T.groupby(gens.carrier).sum().T)
    shed = gen.pop("load") if "load" in gen else pd.Series(0.0, index=jan)
    out = gen.add_prefix("gen:")

    su = n.storage_units[n.storage_units.bus == node]
    if len(su):
        sp = n.storage_units_t.p.reindex(columns=su.index, fill_value=0).loc[jan]
        out = out.join(sp.T.groupby(su.carrier).sum().T.add_prefix("su:"))
    if (n.stores.bus == node).any():
        print(f"    OBS: stores på {node} er ikke med i uttrekket")

    # Netto import: minus det noden leverer inn i linjer og linker (pX = uttak i bus X).
    # DR-linkene går til DR-bussen i samme node og er ikke handel, så de holdes utenfor.
    withdrawn = pd.Series(0.0, index=jan)
    branches = [(n.lines, n.lines_t), (n.transformers, n.transformers_t),
                (n.links[~n.links.carrier.str.startswith("DR ")], n.links_t)]
    for static, dynamic in branches:
        for end in ("0", "1"):
            idx = static.index[static[f"bus{end}"] == node]
            if len(idx):
                withdrawn += dynamic[f"p{end}"].reindex(columns=idx, fill_value=0).loc[jan].sum(axis=1)
    out["net_import"] = -withdrawn

    loads = n.loads.index[n.loads.bus == node]
    out["load"] = n.loads_t.p.reindex(columns=loads, fill_value=0).loc[jan].sum(axis=1)
    out["load_shedding"] = shed

    dr = n.links[n.links.carrier.str.startswith("DR ")]
    up = dr.index[dr.carrier.str.endswith(" up") & (dr.bus0 == node)]
    down = dr.index[dr.carrier.str.endswith(" down") & (dr.bus1 == node)]
    out["dr_up"] = n.links_t.p0.reindex(columns=up, fill_value=0).loc[jan].sum(axis=1)
    out["dr_down"] = n.links_t.p0.reindex(columns=down, fill_value=0).loc[jan].sum(axis=1)

    out["price"] = n.buses_t.marginal_price[node].loc[jan]

    supply = (out.filter(like="gen:").sum(axis=1) + out.filter(like="su:").sum(axis=1)
              + out.net_import + out.load_shedding)
    residual = supply - (out.load + out.dr_up - out.dr_down)
    print(f"    balanse i {node}: største avvik {residual.abs().max():.3f} MW")
    if out.load_shedding.max() > 0:
        print(f"    OBS: lastfrakobling i januar, maks {out.load_shedding.max():.1f} MW")
    return out


def write(n: pypsa.Network, node: str, run: str) -> pd.DataFrame:
    df = node_series(n, node)
    path = OUT / run / f"node_dispatch_{safe(node)}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.round(3).to_csv(path)
    print(f"    skrevet: {path}")
    return df


def pick_window(price: pd.Series) -> pd.Timestamp:
    """Startdag (kl. 00) for de 48 timene i januar med størst prisforskjell."""
    spread = {}
    for day in price.index.normalize().unique():
        win = price[day: day + pd.Timedelta(hours=HOURS - 1)]
        if len(win) == HOURS:
            spread[day] = win.max() - win.min()
    spread = pd.Series(spread).sort_values(ascending=False)
    print("    største prisforskjell over 48 t (uten DR), €/MWh:")
    print(spread.head(5).round(1).to_string())
    return spread.index[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="EU150_w13_plow_smid_g_dr")
    ap.add_argument("--nodr", default="EU150_w13_base_nodr")
    ap.add_argument("--results", default="results",
                    help="mappen med kjøringene, f.eks. /home/emililho/pypsa-eur-thesis/results")
    ap.add_argument("--country", default="DE")
    ap.add_argument("--node", help='f.eks. "DE0 12". Standard: velges automatisk')
    ap.add_argument("--start", help="første dag, YYYY-MM-DD. Standard: velges automatisk")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    n = load_network(a.results, a.base)
    rank = rank_nodes(n, a.country)
    rank.round(3).to_csv(OUT / f"node_ranking_{a.country}.csv")
    print(f"    noder i {a.country} med mest flyttet energi:")
    print(rank.head(10).round(2).to_string())
    node = a.node or pick_node(rank)
    if node not in n.buses.index:
        raise SystemExit(f"Fant ikke noden {node!r}")
    print(f"    valgt node: {node}")
    write(n, node, a.base)
    del n

    n = load_network(a.results, a.nodr)
    nodr = write(n, node, a.nodr)
    del n

    start = pd.Timestamp(a.start) if a.start else pick_window(nodr.price)
    print(f"    valgt start: {start:%Y-%m-%d}")
    pd.DataFrame([{"node": node, "start": f"{start:%Y-%m-%d}",
                   "base": a.base, "nodr": a.nodr}]).to_csv(
        OUT / "node_dispatch_choice.csv", index=False)


if __name__ == "__main__":
    main()
