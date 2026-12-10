#!/usr/bin/env python
"""Available wind and solar energy in each weather year, from the three runs without DR.

python thesis-tools/extract_weather_years.py <w10 network> <w13 network> <w20 network>
"""

import sys
from pathlib import Path

import pandas as pd
import pypsa

VRE = ["onwind", "offwind-ac", "offwind-dc", "offwind-float", "solar", "solar-hsat"]
TWH = 1e6
OUT = Path(__file__).parent / "data" / "weather_years"


def extract(paths):
    OUT.mkdir(parents=True, exist_ok=True)
    monthly, by_carrier, check = [], [], []
    for path in paths:
        n = pypsa.Network(path)
        year = int(n.snapshots[0].year)
        w = n.snapshot_weightings.generators
        g = n.generators
        pmax = n.get_switchable_as_dense("Generator", "p_max_pu")
        avail = pmax.mul(g.p_nom_opt, axis=1).mul(w, axis=0)
        p = n.generators_t.p.reindex(columns=g.index, fill_value=0).mul(w, axis=0)

        vre = g.index[g.carrier.isin(VRE)]
        ror = g.index[g.carrier == "ror"]

        m = avail[vre].T.groupby(g.loc[vre, "carrier"]).sum().T
        m = m.groupby(m.index.month).sum() / TWH
        m["year"] = year
        m.index.name = "month"
        monthly.append(m.reset_index())

        a = avail[vre].sum().groupby(g.loc[vre, "carrier"]).sum() / TWH
        by_carrier.append(a.rename(year))

        gen = p[vre].sum()
        curt = (avail[vre].sum() - gen).clip(lower=0)
        check.append({
            "year": year,
            "network": path,
            "available_wind_solar_TWh": avail[vre].sum().sum() / TWH,
            "generation_plus_curtailment_TWh": (gen + curt).sum() / TWH,
            "generation_wind_solar_TWh": gen.sum() / TWH,
            "available_ror_TWh": avail[ror].sum().sum() / TWH,
            "p_nom_wind_solar_GW": g.loc[vre, "p_nom_opt"].sum() / 1e3,
            "snapshots": len(n.snapshots),
        })

    pd.concat(monthly).to_csv(OUT / "available_monthly.csv", index=False)
    pd.concat(by_carrier, axis=1).fillna(0).to_csv(OUT / "available_by_carrier.csv")
    c = pd.DataFrame(check)
    c.to_csv(OUT / "check.csv", index=False)
    pd.set_option("display.width", 200)
    print(c.drop(columns="network").round(1).to_string(index=False))
    print(pd.concat(by_carrier, axis=1).fillna(0).round(1).to_string())


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
    else:
        extract(sys.argv[1:])
