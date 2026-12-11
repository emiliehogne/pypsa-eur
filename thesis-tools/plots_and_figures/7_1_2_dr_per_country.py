#!/usr/bin/env python
"""Figures and table for Section 7.1.2: residential DR per country."""

import pandas as pd
from _common import BASE, dr_cases, dr_value_file, ps, read

EXTRA_CASE = "EU150_w13_phigh_smid_g_dr"


def main():
    print("7.1.2 DR per country")
    rows = {}
    for run in dr_cases():
        dr = read(run, "dr_country_group.csv").groupby("country").shifted_MWh.sum()
        dem = read(run, "demand_country.csv", index_col=0).demand_MWh
        rows[run] = pd.DataFrame({"GWh": dr / 1e3, "pct": dr / dem * 100})
    if BASE not in rows:
        return print("  missing base case, skipping")

    tab = pd.DataFrame({"Base [%]": rows[BASE].pct})
    if EXTRA_CASE in rows:
        tab["100 % part. [%]"] = rows[EXTRA_CASE].pct
    f = dr_value_file()
    if f.exists():
        v = pd.read_csv(f).groupby("country")[["value_EUR", "shifted_MWh"]].sum()
        tab["Value [€/MWh]"] = v.value_EUR / v.shifted_MWh
    else:
        print(f"  missing {f.name}, table has no value column")
    tab = tab.dropna(subset=["Base [%]"]).sort_values("Base [%]", ascending=False)
    tab.index = ps.country_names(tab.index)
    tab.index.name = "Country"
    ps.save_table(
        tab,
        "7_1_2_dr_per_country",
        label="tab:dr_per_country",
        decimals=1,
        caption="Shifted energy as share of national demand in the base case and with "
        "100 % participation, and average value per shifted MWh in the base case.",
    )

    for col, unit, ylabel, name in [
        ("pct", 1, "Shifted energy [% of demand]", "7_1_2_dr_per_country"),
        ("GWh", 1e3, "Shifted energy [TWh]", "7_1_2_dr_per_country_twh"),
    ]:
        df = pd.DataFrame({BASE: rows[BASE][col] / unit})
        if EXTRA_CASE in rows:
            df[EXTRA_CASE] = rows[EXTRA_CASE][col] / unit
        df = df.dropna().sort_values(BASE, ascending=False)
        df.index = ps.country_names(df.index)
        ax = ps.grouped_bar(df, ylabel=ylabel, sort=False)
        ps.save_fig(ax.get_figure(), name, png=True)

    # Colour: share of demand. Circle area: shifted energy.
    ax = ps.country_map(rows[BASE].pct, rows[BASE].GWh)
    ps.save_fig(ax.get_figure(), "7_1_2_dr_per_country_map", png=True)


if __name__ == "__main__":
    ps.apply_style()
    main()
