#!/usr/bin/env python
"""
Hent ut timedrift for et helt land (standard) eller én node, til figur 8.1.6
(drift uten og med DR, to dager om vinteren og to dager om sommeren).

Kjøres på Solstorm (der nettverkene ligger), på en compute-node, fra egen repo:

    pixi run python thesis-tools/extract_node_dispatch.py --results /home/emililho/pypsa-eur-thesis/results
    pixi run python thesis-tools/extract_node_dispatch.py --results ... --country FR
    pixi run python thesis-tools/extract_node_dispatch.py --results ... --level node            # representativ node
    pixi run python thesis-tools/extract_node_dispatch.py --results ... --level node --node "DE2 9AC"
    pixi run python thesis-tools/extract_node_dispatch.py --results ... --winter 2013-01-08 --summer 2013-07-23

--level country (standard): alle AC-nodene i --country summeres. Flyt mellom nodene i
landet går mot hverandre, så net_import er bare flyt over grensen. Prisen er snittet av
nodeprisene veid med etterspørselen i hver time.

--level node: én node. Uten --node velges noden som ligger nærmest medianen i landet
på tre mål samtidig (etterspørsel, andel flyttet av DR, importandel), målt i
persentil. Kandidatene skrives ut og lagres i node_ranking_<land>.csv.

Valg av dager (uten --winter/--summer): blant 48-timersvinduer (start kl. 00 UTC) i
januar og juli der begge dagene er arbeidsdager, velges vinduet der energien DR
flytter er nærmest medianen. Arbeidsdager finnes fra lastmønsteret, ikke kalenderen:
de to ukedagene med lavest snittlast over året regnes som helg (i lastdataene er
helgen forskjøvet en dag i forhold til 2013-kalenderen). 1.-6. januar utelates.

Leser <results>/<run>/networks/solved_2025.nc for --base og --nodr. Skriver til
thesis-tools/data/ i mappen skriptet kjøres fra:

    node_dispatch_choice.csv            hva som er valgt (leses av plottet)
    <run>/dispatch_<id>.csv             timeserier for hele året [MW], begge kjøringer
    <run>/annual_<id>.csv               per carrier for året: produksjon, curtailment, CO2
    node_ranking_<land>.csv             bare med --level node

<id> er landkoden (f.eks. DE) eller nodenavnet med _ for mellomrom.
Kolonner: gen:<carrier>, su:<carrier> (positiv = produksjon, negativ = pumping),
net_import, load, load_shedding, dr_up, dr_down, price [€/MWh]. Balansen sjekkes:
produksjon + lager + netto import + lastfrakobling = last + dr_up - dr_down.
"""

import argparse
from pathlib import Path

import pandas as pd
import pypsa

OUT = Path("thesis-tools/data")
HOURS = 48                            # lengden på vinduet i figuren
SEASONS = {"winter": 1, "summer": 7}  # måned for hvert vindu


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


def ac_buses(n: pypsa.Network, country: str) -> pd.Index:
    return n.buses.index[(n.buses.carrier == "AC") & (n.buses.country == country)]


def rank_nodes(n: pypsa.Network, country: str) -> pd.DataFrame:
    """Etterspørsel, DR-andel og importandel per AC-node i landet, og avstand fra medianen."""
    w = n.snapshot_weightings.generators
    ac = ac_buses(n, country)
    demand = n.loads_t.p.mul(w, axis=0).sum().groupby(n.loads.bus).sum().reindex(ac, fill_value=0)
    down = dr_links(n, "down")
    shifted = (n.links_t.p0.reindex(columns=down.index, fill_value=0).mul(w, axis=0).sum()
               .groupby(down.bus1).sum().reindex(ac, fill_value=0))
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
    measures = ["demand_TWh", "shifted_share_pct", "import_share_pct"]
    df["distance"] = sum((df[m].rank(pct=True) - 0.5).abs() for m in measures)
    return df.sort_values("distance")


def area_series(n: pypsa.Network, buses: pd.Index) -> pd.DataFrame:
    """Timeserier [MW] for en gruppe AC-busser (ett land eller én node), hele året."""
    gens = n.generators[n.generators.bus.isin(buses)]
    gen = n.generators_t.p.reindex(columns=gens.index, fill_value=0).T.groupby(gens.carrier).sum().T
    gen = gen.reindex(n.snapshots, fill_value=0)
    shed = gen.pop("load") if "load" in gen else pd.Series(0.0, index=n.snapshots)
    out = gen.add_prefix("gen:")

    su = n.storage_units[n.storage_units.bus.isin(buses)]
    if len(su):
        sp = n.storage_units_t.p.reindex(columns=su.index, fill_value=0)
        out = out.join(sp.T.groupby(su.carrier).sum().T.add_prefix("su:"))
    if n.stores.bus.isin(buses).any():
        print("    OBS: stores på AC-bussene er ikke med i uttrekket")

    # Netto import: minus det området leverer inn i grener som går ut av området.
    # Grener med begge ender inne i området (flyt mellom egne noder) teller ikke.
    # DR-linkene går til DR-bussene og er ikke handel, så de holdes utenfor.
    withdrawn = pd.Series(0.0, index=n.snapshots)
    for static, dynamic in branches(n):
        for end, other in (("0", "1"), ("1", "0")):
            idx = static.index[static[f"bus{end}"].isin(buses) & ~static[f"bus{other}"].isin(buses)]
            if len(idx):
                withdrawn += dynamic[f"p{end}"].reindex(columns=idx, fill_value=0).sum(axis=1)
    out["net_import"] = -withdrawn

    loads = n.loads[n.loads.bus.isin(buses)]
    load_bus = n.loads_t.p.reindex(columns=loads.index, fill_value=0).T.groupby(loads.bus).sum().T
    out["load"] = load_bus.sum(axis=1)
    out["load_shedding"] = shed

    up, down = dr_links(n, "up"), dr_links(n, "down")
    up = up.index[up.bus0.isin(buses)]
    down = down.index[down.bus1.isin(buses)]
    out["dr_up"] = n.links_t.p0.reindex(columns=up, fill_value=0).sum(axis=1)
    out["dr_down"] = n.links_t.p0.reindex(columns=down, fill_value=0).sum(axis=1)

    # Pris: snitt av nodeprisene, veid med etterspørselen (uten DR) i hver node og time
    price = n.buses_t.marginal_price.reindex(columns=load_bus.columns)
    out["price"] = (price * load_bus).sum(axis=1) / load_bus.sum(axis=1)

    supply = (out.filter(like="gen:").sum(axis=1) + out.filter(like="su:").sum(axis=1)
              + out.net_import + out.load_shedding)
    residual = supply - (out.load + out.dr_up - out.dr_down)
    print(f"    balanse: største avvik {residual.abs().max():.3f} MW")
    if out.load_shedding.max() > 1:
        print(f"    OBS: lastfrakobling i løpet av året, maks {out.load_shedding.max():.1f} MW")
    return out


def annual_summary(n: pypsa.Network, buses: pd.Index) -> pd.DataFrame:
    """Per carrier for hele året: produksjon, curtailment og CO2 for generatorene i området.

    Curtailment = tilgjengelig (p_max_pu * p_nom_opt) - produsert, bare for generatorer med
    tidsvarierende p_max_pu (vind, sol, elv). CO2 = produksjon / virkningsgrad * utslipps-
    faktoren til carrier (t CO2 per MWh brensel), som i PyPSA sin CO2-grense.
    """
    w = n.snapshot_weightings.generators
    gens = n.generators[n.generators.bus.isin(buses) & (n.generators.carrier != "load")]
    p = n.generators_t.p.reindex(columns=gens.index, fill_value=0)
    energy = p.mul(w, axis=0).sum()

    pmax = n.generators_t.p_max_pu.reindex(columns=gens.index)
    variable = pmax.columns[pmax.notna().all()]
    avail = pmax[variable].mul(gens.p_nom_opt[variable], axis=1)
    curtailed = (avail - p[variable]).clip(lower=0).mul(w, axis=0).sum()

    co2_factor = gens.carrier.map(n.carriers.co2_emissions).fillna(0)
    co2 = energy / gens.efficiency * co2_factor

    df = pd.DataFrame({
        "generation_TWh": energy.groupby(gens.carrier).sum() / 1e6,
        "curtailment_TWh": curtailed.groupby(gens.carrier[variable]).sum() / 1e6,
        "co2_Mt": co2.groupby(gens.carrier).sum() / 1e6,
    }).fillna(0)
    return df


def write(n: pypsa.Network, buses: pd.Index, ident: str, run: str) -> pd.DataFrame:
    df = area_series(n, buses)
    path = OUT / run / f"dispatch_{ident}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.round(3).to_csv(path)
    print(f"    skrevet: {path}")

    annual = annual_summary(n, buses)
    path = OUT / run / f"annual_{ident}.csv"
    annual.round(4).to_csv(path)
    print(f"    år: produksjon {annual.generation_TWh.sum():.1f} TWh, curtailment "
          f"{annual.curtailment_TWh.sum():.2f} TWh, CO2 {annual.co2_Mt.sum():.2f} Mt")
    print(f"    skrevet: {path}")
    return df


def weekend_days(base: pd.DataFrame) -> set:
    """De to ukedagene (etter 2013-kalenderen) med lavest snittlast = helg i lastdataene."""
    daily = base.load.resample("D").mean()
    by_dow = daily.groupby(daily.index.dayofweek).mean()
    names = ["man", "tir", "ons", "tor", "fre", "lør", "søn"]
    low = set(by_dow.nsmallest(2).index)
    print(f"    helg i lastdataene (2013-ukedager): {', '.join(names[d] for d in sorted(low))}")
    return low


def pick_window(base: pd.DataFrame, month: int, season: str, weekend: set) -> pd.Timestamp:
    """Startdag (kl. 00) for et typisk 48-timersvindu med to arbeidsdager i måneden."""
    rows = {}
    for day in base.index[base.index.month == month].normalize().unique():
        win = base.loc[day: day + pd.Timedelta(hours=HOURS - 1)]
        days = {day.dayofweek, (day + pd.Timedelta(days=1)).dayofweek}
        if (len(win) == HOURS and (win.index.month == month).all() and not days & weekend
                and not (month == 1 and day.day <= 6)):
            rows[day] = {"shifted_MWh": win.dr_down.sum(),
                         "price_spread": win.price.max() - win.price.min()}
    df = pd.DataFrame(rows).T
    median = df.shifted_MWh.median()
    choice = (df.shifted_MWh - median).abs().idxmin()
    print(f"    {season}: flyttet energi per 48 t (arbeidsdager), median {median:.0f} MWh")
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
    ap.add_argument("--level", choices=["country", "node"], default="country")
    ap.add_argument("--node", help='bare med --level node, f.eks. "DE2 9AC"')
    ap.add_argument("--winter", help="første dag i vintervinduet, YYYY-MM-DD")
    ap.add_argument("--summer", help="første dag i sommervinduet, YYYY-MM-DD")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    n = load_network(a.results, a.base)
    if a.level == "country":
        buses = ac_buses(n, a.country)
        ident = a.country
        print(f"    {a.country}: {len(buses)} AC-noder summeres")
    else:
        rank = rank_nodes(n, a.country)
        rank.round(3).to_csv(OUT / f"node_ranking_{a.country}.csv")
        print("    noder nærmest medianen (distance = 0 er helt typisk):")
        print(rank.head(8).round(2).to_string())
        node = a.node or rank.index[0]
        if node not in n.buses.index:
            raise SystemExit(f"Fant ikke noden {node!r}")
        buses = pd.Index([node])
        ident = node.replace(" ", "_")
        print(f"    valgt node: {node}")
    base = write(n, buses, ident, a.base)
    del n

    n = load_network(a.results, a.nodr)
    write(n, buses, ident, a.nodr)
    del n

    weekend = weekend_days(base)
    starts = {}
    for season, month in SEASONS.items():
        given = getattr(a, season)
        starts[season] = pd.Timestamp(given) if given else pick_window(base, month, season, weekend)
    pd.DataFrame([{"level": a.level, "id": ident,
                   "winter": f"{starts['winter']:%Y-%m-%d}",
                   "summer": f"{starts['summer']:%Y-%m-%d}",
                   "base": a.base, "nodr": a.nodr}]).to_csv(
        OUT / "node_dispatch_choice.csv", index=False)
    print(f"    skrevet: {OUT / 'node_dispatch_choice.csv'}")


if __name__ == "__main__":
    main()
