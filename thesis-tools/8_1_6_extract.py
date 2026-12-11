#!/usr/bin/env python
"""Hourly dispatch for one country, with and without DR, for the figure in Section 8.1.6.

Reads <results>/<run>/networks/solved_2025.nc for the base DR run and the no-DR run,
sums all AC nodes in the country, and writes the series that 8_1_6_figure.py plots.
Run on Solstorm (where the networks are), on a compute node, from your own repository:

    pixi run python thesis-tools/8_1_6_extract.py --results /home/emililho/pypsa-eur-thesis/results
    pixi run python thesis-tools/8_1_6_extract.py --results ... --winter 2013-01-08 --summer 2013-07-23

Copy thesis-tools/data/ to the Mac afterwards to draw the figure.

Country totals: flows between nodes in the country cancel, so net_import is only the
flow across the border. The price is the average of the nodal prices weighted by the
demand (without DR) in each node and hour.

Choice of days (without --winter/--summer): among 48-hour windows (starting at 00 UTC)
in January and July where both days are working days, the window where the energy
shifted by DR is closest to the median is chosen. Working days are found from the load
pattern, not the calendar: the two weekdays with the lowest average load over the year
are taken as the weekend (in the load data the weekend is shifted one day relative to
the 2013 calendar). 1-6 January are left out.

Writes to --out (default thesis-tools/data):
    node_dispatch_choice.csv    country, start days and runs (read by 8_1_6_figure.py)
    <run>/dispatch_<country>.csv  hourly series for the whole year [MW], both runs
    <run>/annual_<country>.csv    per carrier for the year: generation, curtailment, CO2

Columns in dispatch_<country>.csv: gen:<carrier>, su:<carrier> (positive = discharge,
negative = charging), net_import, load, load_shedding, dr_up, dr_down, price [€/MWh].
The balance is checked: generation + storage + net import + load shedding
= load + dr_up - dr_down.
"""

import argparse
from pathlib import Path

import pandas as pd
import pypsa

HOURS = 48                            # length of the window in the figure
SEASONS = {"winter": 1, "summer": 7}  # month of each window


def load_network(results: str, run: str) -> pypsa.Network:
    fn = f"{results}/{run}/networks/solved_2025.nc"
    print(f"--- {run}: reading {fn}")
    return pypsa.Network(fn)


def branches(n: pypsa.Network):
    """Lines, transformers and links that carry trade between nodes (not DR)."""
    return [(n.lines, n.lines_t), (n.transformers, n.transformers_t),
            (n.links[~n.links.carrier.str.startswith("DR ")], n.links_t)]


def dr_links(n: pypsa.Network, direction: str) -> pd.DataFrame:
    dr = n.links[n.links.carrier.str.startswith("DR ")]
    return dr[dr.carrier.str.endswith(f" {direction}")]


def area_series(n: pypsa.Network, buses: pd.Index) -> pd.DataFrame:
    """Hourly series [MW] for a group of AC buses, for the whole year."""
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
        print("    NOTE: stores on the AC buses are not included")

    # Net import: minus what the area feeds into branches that leave the area.
    # Branches with both ends inside the area (flow between its own nodes) do not count.
    # The DR links go to the DR buses and are not trade, so they are left out.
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

    # Price: average of the nodal prices, weighted by demand (without DR) in each node and hour
    price = n.buses_t.marginal_price.reindex(columns=load_bus.columns)
    out["price"] = (price * load_bus).sum(axis=1) / load_bus.sum(axis=1)

    supply = (out.filter(like="gen:").sum(axis=1) + out.filter(like="su:").sum(axis=1)
              + out.net_import + out.load_shedding)
    residual = supply - (out.load + out.dr_up - out.dr_down)
    print(f"    balance: largest mismatch {residual.abs().max():.3f} MW")
    if out.load_shedding.max() > 1:
        print(f"    NOTE: load shedding during the year, max {out.load_shedding.max():.1f} MW")
    return out


def annual_summary(n: pypsa.Network, buses: pd.Index) -> pd.DataFrame:
    """Per carrier for the whole year: generation, curtailment and CO2 of the generators in the area.

    Curtailment = available (p_max_pu * p_nom_opt) - generated, only for generators with a
    time-varying p_max_pu (wind, solar, run-of-river). CO2 = generation / efficiency * the
    emission factor of the carrier (t CO2 per MWh fuel), as in the PyPSA CO2 constraint.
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


def write(n: pypsa.Network, buses: pd.Index, country: str, run: str, out: Path) -> pd.DataFrame:
    df = area_series(n, buses)
    path = out / run / f"dispatch_{country}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.round(3).to_csv(path)
    print(f"    written: {path}")

    annual = annual_summary(n, buses)
    path = out / run / f"annual_{country}.csv"
    annual.round(4).to_csv(path)
    print(f"    year: generation {annual.generation_TWh.sum():.1f} TWh, curtailment "
          f"{annual.curtailment_TWh.sum():.2f} TWh, CO2 {annual.co2_Mt.sum():.2f} Mt")
    print(f"    written: {path}")
    return df


def weekend_days(base: pd.DataFrame) -> set:
    """The two weekdays (in the 2013 calendar) with the lowest average load = weekend in the load data."""
    daily = base.load.resample("D").mean()
    by_dow = daily.groupby(daily.index.dayofweek).mean()
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    low = set(by_dow.nsmallest(2).index)
    print(f"    weekend in the load data (2013 weekdays): {', '.join(names[d] for d in sorted(low))}")
    return low


def pick_window(base: pd.DataFrame, month: int, season: str, weekend: set) -> pd.Timestamp:
    """First day (00 UTC) of a typical 48-hour window of two working days in the month."""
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
    print(f"    {season}: shifted energy per 48 h (working days), median {median:.0f} MWh")
    print(f"    most active windows ({season}):")
    print(df.sort_values("shifted_MWh", ascending=False).head(3).round(1).to_string())
    print(f"    chosen (typical) {season}: {choice:%Y-%m-%d}, {df.shifted_MWh[choice]:.0f} MWh")
    return choice


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results",
                    help="folder with the runs, e.g. /home/emililho/pypsa-eur-thesis/results")
    ap.add_argument("--base", default="EU150_w13_plow_smid_g_dr")
    ap.add_argument("--nodr", default="EU150_w13_base_nodr")
    ap.add_argument("--country", default="DE")
    ap.add_argument("--winter", help="first day of the winter window, YYYY-MM-DD")
    ap.add_argument("--summer", help="first day of the summer window, YYYY-MM-DD")
    ap.add_argument("--out", default="thesis-tools/data", help="output folder")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    n = load_network(a.results, a.base)
    buses = n.buses.index[(n.buses.carrier == "AC") & (n.buses.country == a.country)]
    print(f"    {a.country}: summing {len(buses)} AC nodes")
    base = write(n, buses, a.country, a.base, out)
    del n

    n = load_network(a.results, a.nodr)
    write(n, buses, a.country, a.nodr, out)
    del n

    weekend = weekend_days(base)
    starts = {}
    for season, month in SEASONS.items():
        given = getattr(a, season)
        starts[season] = pd.Timestamp(given) if given else pick_window(base, month, season, weekend)
    pd.DataFrame([{"id": a.country,
                   "winter": f"{starts['winter']:%Y-%m-%d}",
                   "summer": f"{starts['summer']:%Y-%m-%d}",
                   "base": a.base, "nodr": a.nodr}]).to_csv(
        out / "node_dispatch_choice.csv", index=False)
    print(f"    written: {out / 'node_dispatch_choice.csv'}")


if __name__ == "__main__":
    main()
