#!/usr/bin/env python
"""
Extract the numbers behind Section 8.2 (2050) and the 2025 comparison.

Reads five solved networks, writes small CSV files to one folder and prints a
short summary. Nothing in the networks is changed.

Run on Solstorm, on a compute node, in the pypsa-eur conda environment, from
the folder that contains this script:

    conda activate pypsa-eur
    python extract_2050_results.py \
      --exp    /mnt/beegfs/users/solvaarm/pypsa-eur/results/EU150_2050_expansion_nodr/networks/solved_2050.nc \
      --nodr   /mnt/beegfs/users/solvaarm/pypsa-eur/results/EU150_2050_ops_nodr/networks/solved_2050.nc \
      --dr     /mnt/beegfs/users/solvaarm/pypsa-eur/results/EU150_2050_ops_dr/networks/solved_2050.nc \
      --nodr25 /home/emililho/pypsa-eur-thesis/results/EU150_w13_base_nodr/networks/solved_2025.nc \
      --dr25   /home/emililho/pypsa-eur-thesis/results/EU150_w13_plow_smid_g_dr/networks/solved_2025.nc \
      --out    results_2050_summary

Run time is about 15-30 minutes (the 2050 network with DR is 1.5 GB).
The output folder is about 3 MB. Bring it to the Mac and unpack it into
thesis-tools/data_2050/ in the repo, where plots_solveig.py reads it:

    tar czf ~/results_2050_summary.tgz results_2050_summary          # on Solstorm
    scp solstorm:~/results_2050_summary.tgz ~/Downloads/              # on the Mac
    mkdir -p thesis-tools/data_2050                                   # on the Mac, repo root
    tar xzf ~/Downloads/results_2050_summary.tgz -C thesis-tools/data_2050 --strip-components=1

Check: the SAVINGS table printed at the end should give, for 2025,
saving_MEUR 535.96, shifted_TWh 43.24 and saving_per_MWh 12.39, the same as
the cost table in 8.1.2.

The 2025 arguments are optional. Without them only the 2050 files are made.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pypsa

TWH = 1e6  # MWh -> TWh
GW = 1e3  # MW -> GW


# ------------------------------------------------------------------ helpers


def is_dr(carrier: pd.Series) -> pd.Series:
    return carrier.astype(str).str.startswith("DR ")


def elec_buses(n):
    """Electricity buses (AC and DC), i.e. not DR, battery or H2 buses."""
    return n.buses.index[n.buses.carrier.isin(["AC", "DC"])]


def country_of(n, buses):
    if "country" in n.buses and n.buses.country.notna().any():
        return n.buses.loc[buses, "country"].values
    return pd.Index(buses).str[:2]


def weights(n):
    return n.snapshot_weightings.generators


def wquantile(x, w, qs):
    """Quantiles of x weighted by w."""
    o = np.argsort(x)
    x, w = np.asarray(x)[o], np.asarray(w)[o]
    cw = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(qs, cw, x)


def load_shedding_twh(n):
    shed = n.generators.index[n.generators.carrier == "load"]
    if shed.empty:
        return 0.0
    return float(n.generators_t.p[shed].abs().mul(weights(n), axis=0).sum().sum() / TWH)


def co2_mt(n):
    """Emissions from generator dispatch (t CO2 / MWh_el via carrier)."""
    g = n.generators
    eff = g.efficiency.replace(0, np.nan)
    em = g.carrier.map(n.carriers.co2_emissions).fillna(0) / eff
    p = n.generators_t.p.mul(weights(n), axis=0)
    return float((p * em.reindex(p.columns).fillna(0)).sum().sum() / 1e6)


def capex_opex(n):
    """Total annualised capex and opex (MEUR) from PyPSA statistics, if available."""
    try:
        capex = float(n.statistics.capex().sum()) / 1e6
        opex = float(n.statistics.opex().sum()) / 1e6
    except Exception as e:  # noqa: BLE001
        print(f"  statistics failed ({e}); capex/opex set to NaN")
        capex = opex = np.nan
    return capex, opex


# ---------------------------------------------------------------- capacities


def capacities(n, label):
    """Installed capacity per carrier. 'start' is p_nom before optimisation."""
    rows = []
    for c, attr in [("Generator", "p_nom"), ("StorageUnit", "p_nom"),
                    ("Store", "e_nom"), ("Link", "p_nom")]:
        df = n.components[c].static
        df = df[~is_dr(df.carrier) & (df.carrier != "load")]
        if c == "Link":
            df = df[df.carrier != "DC"]  # DC links reported under transmission
        if df.empty:
            continue
        opt = df[f"{attr}_opt"] if f"{attr}_opt" in df else df[attr]
        g = pd.DataFrame({"start": df[attr], "opt": opt, "carrier": df.carrier})
        g = g.groupby("carrier")[["start", "opt"]].sum() / GW
        g["component"] = c
        g["unit"] = "GWh" if c == "Store" else "GW"
        rows.append(g)
    out = pd.concat(rows).reset_index()
    out["run"] = label
    return out


def transmission(n, label):
    """Transmission volume (TW km) before and after expansion."""
    rows = []
    ln = n.lines
    rows.append(("AC lines", (ln.s_nom * ln.length).sum(),
                 (ln.get("s_nom_opt", ln.s_nom) * ln.length).sum()))
    dc = n.links[n.links.carrier == "DC"]
    if not dc.empty:
        rows.append(("DC links", (dc.p_nom * dc.length).sum(),
                     (dc.get("p_nom_opt", dc.p_nom) * dc.length).sum()))
    df = pd.DataFrame(rows, columns=["type", "start_TWkm", "opt_TWkm"])
    df[["start_TWkm", "opt_TWkm"]] /= 1e6
    df["increase_pct"] = 100 * (df.opt_TWkm / df.start_TWkm - 1)
    df["run"] = label
    return df


# ---------------------------------------------------- generation, curtailment


def generation(n, label):
    w = weights(n)
    rows = []
    g = n.generators[n.generators.carrier != "load"]
    p = n.generators_t.p[g.index].mul(w, axis=0).sum()
    gen = p.groupby(g.carrier).sum() / TWH

    # available energy from variable renewables -> curtailment
    pmax = n.get_switchable_as_dense("Generator", "p_max_pu")[g.index]
    avail = pmax.mul(g.p_nom_opt, axis=1).mul(w, axis=0).sum()
    curt = (avail - p).clip(lower=0).groupby(g.carrier).sum() / TWH
    variable = n.generators_t.p_max_pu.columns.intersection(g.index)
    vcarriers = g.loc[variable, "carrier"].unique()
    curt = curt.where(curt.index.isin(vcarriers), 0.0)

    su = n.storage_units
    if not su.empty:
        p_su = n.storage_units_t.p[su.index].clip(lower=0).mul(w, axis=0).sum()
        gen = pd.concat([gen, p_su.groupby(su.carrier).sum() / TWH])
        spill = n.storage_units_t.spill
        if not spill.empty:  # spilled water counted as curtailment of hydro
            s = spill.mul(w, axis=0).sum().groupby(su.carrier).sum() / TWH
            curt = curt.add(s, fill_value=0)

    # dispatch out of battery and H2 (discharger / fuel cell side)
    for car in ["battery discharger", "H2 Fuel Cell", "H2 fuel cell"]:
        lk = n.links.index[n.links.carrier == car]
        if len(lk):
            e = -n.links_t.p1[lk].mul(w, axis=0).sum().sum() / TWH
            gen.loc[car] = e

    out = pd.DataFrame({"generation_TWh": gen, "curtailment_TWh": curt}).fillna(0)
    out.index.name = "carrier"
    out = out.reset_index()
    out["run"] = label
    return out


def storage_use(n, label):
    """Energy into battery/H2/PHS per year (TWh) - shows if DR replaces storage."""
    w = weights(n)
    rows = {}
    for car in ["battery charger", "H2 Electrolysis", "H2 electrolysis"]:
        lk = n.links.index[n.links.carrier == car]
        if len(lk):
            rows[car] = n.links_t.p0[lk].mul(w, axis=0).sum().sum() / TWH
    su = n.storage_units
    for car in su.carrier.unique():
        idx = su.index[su.carrier == car]
        rows[f"{car} (charging)"] = (
            -n.storage_units_t.p[idx].clip(upper=0).mul(w, axis=0).sum().sum() / TWH
        )
    return pd.DataFrame({"run": label, "carrier": list(rows), "energy_in_TWh": list(rows.values())})


# ------------------------------------------------------------------- prices


def prices(n, label):
    """Per-country load-weighted price stats and a Europe-wide hourly series."""
    eb = elec_buses(n)
    price = n.buses_t.marginal_price[eb]
    loads = n.loads[n.loads.bus.isin(eb)]
    lp = n.loads_t.p[loads.index] if not n.loads_t.p.empty else \
        n.get_switchable_as_dense("Load", "p_set")[loads.index]
    load_bus = lp.T.groupby(loads.bus).sum().T.reindex(columns=eb, fill_value=0)

    ctry = pd.Series(country_of(n, eb), index=eb)
    rows = []
    for c, buses in ctry.groupby(ctry).groups.items():
        L = load_bus[buses]
        hourly = (price[buses] * L).sum(axis=1) / L.sum(axis=1).replace(0, np.nan)
        rows.append({
            "country": c,
            "mean": hourly.mean(),
            "load_weighted_mean": (hourly * L.sum(axis=1)).sum() / L.sum().sum(),
            "std": hourly.std(),
            "p05": hourly.quantile(0.05),
            "median": hourly.median(),
            "p95": hourly.quantile(0.95),
            "max": hourly.max(),
            "hours_below_1": int((hourly < 1).sum()),
            "hours_above_500": int((hourly > 500).sum()),
        })
    stats = pd.DataFrame(rows)
    stats["run"] = label

    eu = (price * load_bus).sum(axis=1) / load_bus.sum(axis=1)
    return stats, eu.rename(label)


# --------------------------------------------------------------------- DR


def dr_sets(n):
    """One row per (bus, DR group) with shifted energy and arbitrage value."""
    w = weights(n)
    price = n.buses_t.marginal_price
    up = n.links[n.links.carrier.str.startswith("DR ") & n.links.carrier.str.endswith(" up")]
    rows = []
    for name, l in up.iterrows():
        down = name[: -len(" up")] + " down"
        if down not in n.links.index:
            continue
        bus = l.bus0
        p_up = n.links_t.p0[name].mul(w)
        p_down = n.links_t.p0[down].mul(w)
        shifted = p_down.sum()
        rows.append({
            "bus": bus,
            "country": country_of(n, [bus])[0],
            "group": l.carrier[len("DR "):-len(" up")],
            "up_MWh": p_up.sum(),
            "shifted_MWh": shifted,
            "balance_MWh": p_up.sum() - shifted,
            "value_EUR": (price[bus] * (p_down - p_up)).sum(),
            "potential_down_MWh": (n.links.at[down, "p_nom"]
                                   * n.get_switchable_as_dense("Link", "p_max_pu")[down]
                                   ).mul(w).sum(),
        })
    df = pd.DataFrame(rows)
    df["value_per_MWh"] = df.value_EUR / df.shifted_MWh.replace(0, np.nan)
    return df


def dr_summary(sets, label):
    by_c = sets.groupby("country")[["shifted_MWh", "potential_down_MWh", "value_EUR"]].sum()
    by_g = sets.groupby("group")[["shifted_MWh", "potential_down_MWh", "value_EUR"]].sum()
    for df in (by_c, by_g):
        df["shifted_TWh"] = df.shifted_MWh / TWH
        df["use_of_potential_pct"] = 100 * df.shifted_MWh / df.potential_down_MWh
        df["value_per_MWh"] = df.value_EUR / df.shifted_MWh.replace(0, np.nan)
        df["run"] = label
    s = sets[sets.shifted_MWh >= 1]
    q = wquantile(s.value_per_MWh, s.shifted_MWh, [0.05, 0.25, 0.5, 0.75, 0.95])
    dist = pd.DataFrame([{
        "run": label,
        "n_sets": len(s),
        "weighted_mean": (s.value_EUR.sum() / s.shifted_MWh.sum()),
        "p05": q[0], "p25": q[1], "median": q[2], "p75": q[3], "p95": q[4],
        "max_abs_balance_MWh": sets.balance_MWh.abs().max(),
    }])
    return by_c.reset_index(), by_g.reset_index(), dist


def dr_hourly_eu(n):
    """Europe-wide DR up and down per hour (GW), for the operation plot."""
    w = weights(n)
    c = n.links.carrier
    up = n.links.index[c.str.startswith("DR ") & c.str.endswith(" up")]
    down = n.links.index[c.str.startswith("DR ") & c.str.endswith(" down")]
    return pd.DataFrame({
        "DR_up_GW": n.links_t.p0[up].sum(axis=1) / GW,
        "DR_down_GW": n.links_t.p0[down].sum(axis=1) / GW,
    })


# --------------------------------------------------------- one node, one period


def node_timeseries(n, bus, start, days, label):
    """Hourly balance at one bus: generation per carrier, storage, DR, net import, price."""
    t = n.snapshots[(n.snapshots >= pd.Timestamp(start))][: 24 * days]
    out = pd.DataFrame(index=t)
    g = n.generators[(n.generators.bus == bus) & (n.generators.carrier != "load")]
    for car, idx in g.groupby("carrier").groups.items():
        out[f"gen {car}"] = n.generators_t.p.loc[t, idx].sum(axis=1)
    su = n.storage_units[n.storage_units.bus == bus]
    for car, idx in su.groupby("carrier").groups.items():
        out[f"storage {car}"] = n.storage_units_t.p.loc[t, idx].sum(axis=1)
    ld = n.loads.index[n.loads.bus == bus]
    out["load"] = (n.loads_t.p.loc[t, ld] if not n.loads_t.p.empty else
                   n.get_switchable_as_dense("Load", "p_set").loc[t, ld]).sum(axis=1)
    # links touching the bus: positive = power into the bus
    lk = n.links[(n.links.bus0 == bus) | (n.links.bus1 == bus)]
    for name, l in lk.iterrows():
        flow = -n.links_t.p0.loc[t, name] if l.bus0 == bus else -n.links_t.p1.loc[t, name]
        key = l.carrier if l.carrier != "DC" else "net import"
        out[key] = out.get(key, 0) + flow
    ln = n.lines[(n.lines.bus0 == bus) | (n.lines.bus1 == bus)]
    for name, l in ln.iterrows():
        flow = -n.lines_t.p0.loc[t, name] if l.bus0 == bus else -n.lines_t.p1.loc[t, name]
        out["net import"] = out.get("net import", 0) + flow
    out["price"] = n.buses_t.marginal_price.loc[t, bus]
    out["run"] = label
    return out


# --------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--nodr", required=True)
    ap.add_argument("--dr", required=True)
    ap.add_argument("--nodr25")
    ap.add_argument("--dr25")
    ap.add_argument("--out", default="results_2050_summary")
    ap.add_argument("--node", help="bus for the operation plot (default: most DR in 2050)")
    ap.add_argument("--start", default="2013-01-14", help="first day of the operation plot")
    ap.add_argument("--days", type=int, default=14)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(exist_ok=True)

    runs = {"2050_exp": a.exp, "2050_nodr": a.nodr, "2050_dr": a.dr}
    if a.nodr25 and a.dr25:
        runs |= {"2025_nodr": a.nodr25, "2025_dr": a.dr25}
    nets = {}
    for k, fn in runs.items():
        print(f"reading {k}: {fn}")
        nets[k] = pypsa.Network(fn)

    # 1. checks and totals
    rows = []
    for k, n in nets.items():
        capex, opex = capex_opex(n)
        rows.append({
            "run": k,
            "objective_MEUR": n.objective / 1e6,
            "capex_MEUR": capex,
            "opex_MEUR": opex,
            "co2_Mt": co2_mt(n),
            "load_shedding_GWh": 1e3 * load_shedding_twh(n),
            "demand_TWh": n.loads_t.p.mul(weights(n), axis=0).sum().sum() / TWH
            if not n.loads_t.p.empty else np.nan,
            "n_buses": len(elec_buses(n)),
            "n_snapshots": len(n.snapshots),
        })
    totals = pd.DataFrame(rows)
    totals.to_csv(out / "totals.csv", index=False)

    # 2. capacities and grid
    caps = [capacities(nets["2050_exp"], "2050")]
    grid = [transmission(nets["2050_exp"], "2050")]
    if "2025_nodr" in nets:
        caps.append(capacities(nets["2025_nodr"], "2025"))
        grid.append(transmission(nets["2025_nodr"], "2025"))
    pd.concat(caps).to_csv(out / "capacities.csv", index=False)
    pd.concat(grid).to_csv(out / "transmission.csv", index=False)

    # check that ops runs really use the expansion capacities
    exp_g = nets["2050_exp"].generators.p_nom_opt
    for k in ["2050_nodr", "2050_dr"]:
        g = nets[k].generators.p_nom_opt.reindex(exp_g.index)
        print(f"  max |p_nom diff| exp vs {k}: {np.nanmax(np.abs(g - exp_g)):.3f} MW")

    # 3. generation, curtailment, storage use
    ops = [k for k in nets if k != "2050_exp"]
    pd.concat([generation(nets[k], k) for k in ops]).to_csv(out / "generation.csv", index=False)
    pd.concat([storage_use(nets[k], k) for k in ops]).to_csv(out / "storage_use.csv", index=False)

    # 4. prices
    stats, eu = zip(*[prices(nets[k], k) for k in ops])
    pd.concat(stats).to_csv(out / "prices_by_country.csv", index=False)
    eu = pd.concat(eu, axis=1)
    eu.to_csv(out / "price_eu_hourly.csv")
    dur = pd.DataFrame({c: np.sort(eu[c].dropna().values)[::-1] for c in eu})
    dur.to_csv(out / "price_duration.csv", index_label="hour_rank")

    # 5. DR
    dr_runs = [k for k in ["2050_dr", "2025_dr"] if k in nets]
    bc, bg, dist, sets_all = [], [], [], []
    for k in dr_runs:
        s = dr_sets(nets[k])
        s["run"] = k
        sets_all.append(s)
        c, g, d = dr_summary(s, k)
        bc.append(c); bg.append(g); dist.append(d)
        dr_hourly_eu(nets[k]).to_csv(out / f"dr_hourly_eu_{k}.csv")
    pd.concat(sets_all).to_csv(out / "dr_sets.csv", index=False)
    pd.concat(bc).to_csv(out / "dr_by_country.csv", index=False)
    pd.concat(bg).to_csv(out / "dr_by_group.csv", index=False)
    dist = pd.concat(dist)
    dist.to_csv(out / "dr_value_distribution.csv", index=False)

    # 6. savings, same definition as Table tab:results
    sav = []
    for y in ["2050", "2025"]:
        if f"{y}_dr" not in nets:
            continue
        t = totals.set_index("run")
        s = t.at[f"{y}_nodr", "objective_MEUR"] - t.at[f"{y}_dr", "objective_MEUR"]
        allsets = pd.concat(sets_all)
        shifted = allsets.loc[allsets.run == f"{y}_dr", "shifted_MWh"].sum()
        total_cost = t.at[f"{y}_nodr", "capex_MEUR"] + t.at[f"{y}_nodr", "opex_MEUR"]
        sav.append({
            "year": y,
            "objective_nodr_MEUR": t.at[f"{y}_nodr", "objective_MEUR"],
            "objective_dr_MEUR": t.at[f"{y}_dr", "objective_MEUR"],
            "saving_MEUR": s,
            "saving_pct_of_objective": 100 * s / t.at[f"{y}_nodr", "objective_MEUR"],
            "total_annual_cost_nodr_MEUR": total_cost,
            "saving_pct_of_total_cost": 100 * s / total_cost,
            "shifted_TWh": shifted / TWH,
            "saving_per_MWh": s * 1e6 / shifted,
        })
    sav = pd.DataFrame(sav)
    sav.to_csv(out / "savings.csv", index=False)

    # 7. one node, one period
    if "2050_dr" in nets:
        s = sets_all[0].groupby("bus").shifted_MWh.sum()
        node = a.node or s.idxmax()
        ts = [node_timeseries(nets[k], node, a.start, a.days, k) for k in ["2050_nodr", "2050_dr"]]
        pd.concat(ts).to_csv(out / f"node_{node.replace(' ', '_')}.csv")
        print(f"  operation plot node: {node}")

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("\nTOTALS\n", totals.round(2))
        print("\nSAVINGS\n", sav.round(2))
        print("\nDR VALUE PER MWh\n", dist.round(2))
    print(f"\nWrote files to {out.resolve()}")


if __name__ == "__main__":
    main()
