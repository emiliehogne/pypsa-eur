#!/usr/bin/env python
"""
Sjekk vind og sol i ett land over en periode, sammen med prisene, for å se om
dyre perioder skyldes lite vind (8.1.5, ukesfiguren).

Kjøres på Solstorm (compute-node) fra ~/pypsa-eur-thesis:

    pixi run python thesis-tools/wind_week_check.py
    pixi run python thesis-tools/wind_week_check.py DE 2013-01-14 2013-01-21

Skriver ut daglige snitt og lagrer timeverdier i
thesis-tools/data/wind_week_<land>_<start>.csv (kan plottes på Mac).
"""

import sys
from pathlib import Path

import pandas as pd
import pypsa

COUNTRY = sys.argv[1] if len(sys.argv) > 1 else "DE"
START = sys.argv[2] if len(sys.argv) > 2 else "2013-01-14"
END = sys.argv[3] if len(sys.argv) > 3 else "2013-01-21"
RUN_DR = "EU150_w13_plow_smid_g_dr"
RUN_NODR = "EU150_w13_base_nodr"
WIND = ["onwind", "offwind-ac", "offwind-dc", "offwind-float"]
SOLAR = ["solar", "solar-hsat", "solar rooftop"]


def country_series(n, carriers):
    g = n.generators[(n.generators.carrier.isin(carriers))
                     & (n.generators.bus.map(n.buses.country) == COUNTRY)]
    p = n.generators_t.p[g.index].sum(axis=1) / 1e3  # GW
    avail = (n.generators_t.p_max_pu.reindex(columns=g.index).fillna(1.0)
             * g.p_nom).sum(axis=1) / 1e3                # GW mulig produksjon
    return p, avail, g.p_nom.sum() / 1e3


def country_price(n):
    ac = n.buses.index[(n.buses.carrier == "AC") & (n.buses.country == COUNTRY)]
    load = n.loads_t.p_set.T.groupby(n.loads.bus).sum().T.reindex(columns=ac).fillna(0)
    price = n.buses_t.marginal_price[ac]
    return (price * load).sum(axis=1) / load.sum(axis=1), load.sum(axis=1) / 1e3


n = pypsa.Network(f"results/{RUN_DR}/networks/solved_2025.nc")
wind, wind_avail, wind_cap = country_series(n, WIND)
solar, _, solar_cap = country_series(n, SOLAR)
p_dr, demand = country_price(n)
del n
p_nodr, _ = country_price(pypsa.Network(f"results/{RUN_NODR}/networks/solved_2025.nc"))

df = pd.DataFrame({
    "wind_GW": wind, "wind_available_GW": wind_avail, "solar_GW": solar,
    "demand_GW": demand, "price_dr": p_dr, "price_nodr": p_nodr,
})
df["wind_cf"] = df.wind_available_GW / wind_cap  # kapasitetsfaktor (vær, ikke curtailment)

out = Path(f"thesis-tools/data/wind_week_{COUNTRY}_{START}.csv")
out.parent.mkdir(parents=True, exist_ok=True)
df.loc[START:END].round(3).to_csv(out)

week = df.loc[START:END]
print(f"\n{COUNTRY}: vindkapasitet {wind_cap:.1f} GW, solkapasitet {solar_cap:.1f} GW")
print(f"Vind kapasitetsfaktor: hele året {df.wind_cf.mean():.2f}, januar "
      f"{df.loc['2013-01'].wind_cf.mean():.2f}, perioden {week.wind_cf.mean():.2f}\n")
daily = week.resample("D").agg({
    "wind_cf": "mean", "wind_GW": "mean", "solar_GW": "mean", "demand_GW": "mean",
    "price_nodr": ["min", "mean", "max"], "price_dr": ["min", "max"],
})
daily.columns = ["wind_cf", "wind_GW", "solar_GW", "demand_GW",
                 "p_min_nodr", "p_mean_nodr", "p_max_nodr", "p_min_dr", "p_max_dr"]
print(daily.round(2).to_string())
print(f"\nLagret timeverdier: {out}")