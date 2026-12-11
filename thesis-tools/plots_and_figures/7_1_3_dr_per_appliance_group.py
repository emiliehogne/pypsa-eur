#!/usr/bin/env python
"""Figures and table for Section 7.1.3: shifted DR per appliance group."""

import pandas as pd
from _common import BASE, dr_cases, have, ps, read

EXTRA_CASE = "EU150_w13_plow_shigh_g_dr"
SHORT = {
    "Wet appliances": "Wet",
    "Heating & hot water": "Heat/WH",
    "Cold & pumps": "Cold",
    "EV": "EV",
    "Heat pump": "HP",
    "Total": "Total",
}


def main():
    print("7.1.3 DR per appliance group")
    rows = {}
    for run in dr_cases():
        d = read(run, "dr_country_group.csv").groupby("group").shifted_MWh.sum()
        rows[run] = d.groupby(ps.dr_group).sum() / 1e6  # TWh
    if BASE not in rows:
        return print("  missing base case, skipping")

    order = list(ps.DR_GROUP_COLORS)
    tab = pd.DataFrame({ps.CASE_LABELS[r]: v for r, v in rows.items()})
    tab = tab.reindex([g for g in order if g in tab.index])
    tab.loc["Total"] = tab.sum()
    tab = tab.T.rename(columns=SHORT)
    tab.index.name = "Case"
    ps.save_table(
        tab,
        "7_1_3_dr_per_group",
        label="tab:dr_per_group",
        decimals=1,
        caption="Shifted energy per DR group and case [TWh]. Wet: washing "
        "machine, tumble dryer and dishwasher. Heat/WH: storage heater and water heater. "
        "Cold: refrigerator, freezer, air conditioning and circulation pump. "
        "HP: heat pump.",
    )

    df = pd.DataFrame({BASE: rows[BASE]})
    if EXTRA_CASE in rows:
        df[EXTRA_CASE] = rows[EXTRA_CASE]
    df = df.reindex([g for g in order if g in df.index])
    ax = ps.grouped_bar(df, ylabel="Shifted energy [TWh]", sort=False)
    ps.save_fig(ax.get_figure(), "7_1_3_dr_per_group", png=True)

    if have(BASE, "dr_daily_profile.csv"):
        prof = read(BASE, "dr_daily_profile.csv", index_col=0)
        ax = ps.daily_profile(ps.group_dr(prof) / 1e3)
        ps.save_fig(ax.get_figure(), "7_1_3_dr_daily_profile_base", png=True)


if __name__ == "__main__":
    ps.apply_style()
    main()
