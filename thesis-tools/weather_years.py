#!/usr/bin/env python
"""
Available wind and solar energy in the three weather years (2010, 2013, 2020),
for tab:weather_years and fig:weather_years in Section 7.2 (Solveig).

"Available" energy = sum over the year of p_max_pu * p_nom for all wind and
solar generators, i.e. what the installed 2025 capacity could produce with the
weather of that year, before curtailment. Carriers: onwind, offwind-ac,
offwind-dc, offwind-float, solar, solar-hsat. Run-of-river is not included
(it is hydropower), but its available energy is printed so the difference
from earlier numbers can be explained.

The networks are the three reference runs without DR. They have the same
installed capacities (2025) and the same demand (load: fixed_year 2025); only
the weather data (cutouts europe-YYYY-sarah3-era5) differs.

The script has two steps.

1) Solstorm, compute node, conda env pypsa-eur, from the folder where the
   script is:

       python weather_years.py extract \
           /mnt/beegfs/users/solvaarm/pypsa-eur/results/EU150_w10_base_nodr/networks/solved_2025.nc \
           /home/emililho/pypsa-eur-thesis/results/EU150_w13_base_nodr/networks/solved_2025.nc \
           /mnt/beegfs/users/solvaarm/pypsa-eur/results/EU150_w20_base_nodr/networks/solved_2025.nc

   Writes data_weather/available_monthly.csv, available_by_carrier.csv and
   check.csv next to the script, and prints the annual totals.

2) Mac, conda env thesis-plots, from the repo root (pypsa-eur), after copying
   data_weather/ to thesis-tools/data_weather/:

       python thesis-tools/weather_years.py plot

   Writes thesis-tools/figures/7_2_weather_years_monthly.pdf (and .png) and
   thesis-tools/tables/7_2_weather_years.tex (tab:weather_years).
"""

import sys
from pathlib import Path

import pandas as pd

VRE = ["onwind", "offwind-ac", "offwind-dc", "offwind-float", "solar", "solar-hsat"]
TWH = 1e6
LABELS = {2010: "2010 (low wind)", 2013: "2013 (normal wind)", 2020: "2020 (high wind)"}


def extract(paths):
    import pypsa

    here = Path(__file__).parent / "data_weather"
    here.mkdir(exist_ok=True)
    monthly, by_carrier, check = [], [], []
    for path in paths:
        n = pypsa.Network(path)
        year = int(n.snapshots[0].year)
        w = n.snapshot_weightings.generators
        g = n.generators
        pmax = n.get_switchable_as_dense("Generator", "p_max_pu")
        avail = pmax.mul(g.p_nom_opt, axis=1).mul(w, axis=0)  # MWh per hour and generator
        p = n.generators_t.p.reindex(columns=g.index, fill_value=0).mul(w, axis=0)

        vre = g.index[g.carrier.isin(VRE)]
        ror = g.index[g.carrier == "ror"]

        # monthly available wind and solar energy
        m = avail[vre].T.groupby(g.loc[vre, "carrier"]).sum().T
        m = m.groupby(m.index.month).sum() / TWH
        m["year"] = year
        m.index.name = "month"
        monthly.append(m.reset_index())

        # annual per carrier
        a = avail[vre].sum().groupby(g.loc[vre, "carrier"]).sum() / TWH
        by_carrier.append(a.rename(year))

        # check: generation + curtailment as in extract_2050_results.py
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

    pd.concat(monthly).to_csv(here / "available_monthly.csv", index=False)
    pd.concat(by_carrier, axis=1).fillna(0).to_csv(here / "available_by_carrier.csv")
    c = pd.DataFrame(check)
    c.to_csv(here / "check.csv", index=False)
    pd.set_option("display.width", 200)
    print(c.drop(columns="network").round(1).to_string(index=False))
    print(pd.concat(by_carrier, axis=1).fillna(0).round(1).to_string())


def plot():
    sys.path.append(str(Path(__file__).parent))
    import plot_style as ps

    ps.apply_style()
    data = Path("thesis-tools/data_weather")
    m = pd.read_csv(data / "available_monthly.csv")
    m["total"] = m[[c for c in VRE if c in m.columns]].sum(axis=1)
    tab = m.pivot(index="month", columns="year", values="total")
    annual = tab.sum()
    check = pd.read_csv(data / "check.csv").set_index("year")
    # the monthly data must add up to the annual total from the networks
    for y in annual.index:
        assert abs(annual[y] - check.at[y, "available_wind_solar_TWh"]) < 1e-6, y

    fig, ax = ps.new_fig("full")
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    # low -> high wind = light -> dark blue (plot_style rule for ordered levels);
    # the markers keep the years apart without colour
    for y, marker, color in zip(sorted(tab.columns), ["o", "s", "^"], ps.sequential(3)):
        total = f"{annual[y]:,.0f}".replace(",", " ")
        ax.plot(range(1, 13), tab[y].values, marker=marker, markersize=5, color=color,
                label=f"{LABELS[y]}: {total} TWh/yr")
    ax.set_xticks(range(1, 13), months)
    ax.set_ylabel("Available wind + solar energy [TWh/month]")
    ax.legend()
    ps.save_fig(fig, "7_2_weather_years_monthly", png=True)

    ref = annual[2013]
    rows = []
    for k, y in enumerate(sorted(annual.index), start=1):
        rel = "--" if y == 2013 else f"${100 * (annual[y] / ref - 1):+.1f}$\\,\\%"
        name = LABELS[y]
        val = f"{annual[y]:,.0f}".replace(",", "\\,")
        rows.append(f"        Scenario {k} & {name} & {val} & {rel} \\\\")
    tex = "\n".join([
        "\\begin{table}[htbp]",
        "    \\centering",
        "    \\caption{Total available wind and solar energy in the three weather years,",
        "             calculated with the installed capacities for 2025.}",
        "    \\label{tab:weather_years}",
        "    \\begin{tabular}{llrr}",
        "        \\toprule",
        "        Scenario & Weather year & Wind and solar [TWh/yr] & Relative to 2013 \\\\",
        "        \\midrule",
        *rows,
        "        \\bottomrule",
        "    \\end{tabular}",
        "\\end{table}",
        "",
    ])
    out = Path("thesis-tools/tables")
    out.mkdir(parents=True, exist_ok=True)
    (out / "7_2_weather_years.tex").write_text(tex)
    print(annual.round(1).to_string())
    print("2020 vs 2010: {:+.1f} %".format(100 * (annual[2020] / annual[2010] - 1)))
    print("2013 vs 2010: {:+.1f} %, 2013 vs 2020: {:+.1f} %".format(
        100 * (annual[2013] / annual[2010] - 1), 100 * (annual[2013] / annual[2020] - 1)))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "extract":
        extract(sys.argv[2:])
    elif len(sys.argv) > 1 and sys.argv[1] == "plot":
        plot()
    else:
        print(__doc__)
