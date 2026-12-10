#!/usr/bin/env python
"""Figures and table for Section 7.1.7: activation cost cases."""

import pandas as pd
from _common import BASE, NODR, dr_value_file, have, ps, read

# Activation cost per MWh shifted. The base case uses 0.05 in each direction.
COST_LEVELS = {
    BASE: 0.10,
    "EU150_w13_plow_smid_g_c6.2_dr": 6.2,
    "EU150_w13_plow_smid_g_c12.4_dr": 12.4,
    "EU150_w13_plow_smid_g_c49.6_dr": 49.6,
}
VALUE_LEVELS = {"0.5×": 6.2, "1× (DR value)": 12.4, "4×": 49.6}
SHORT = {
    "Activation cost [€/MWh]": "Cost [€/MWh]",
    "Saving excl. activation [M€]": "Gross [M€]",
    "Activation payments [M€]": "Paid [M€]",
    "Net saving [M€]": "Net [M€]",
    "Net saving [%]": "Net [%]",
    "Shifted [TWh]": "Shifted [TWh]",
}


def value_histogram():
    f = dr_value_file()
    if not f.exists():
        return print(
            f"  missing {f.name} (run dr_value_per_mwh.py on base), skipping histogram"
        )
    v = pd.read_csv(f)
    ax = ps.histogram_with_levels(
        v.value_per_MWh,
        v.shifted_MWh,
        VALUE_LEVELS,
        xlabel="Hourly price difference [€/MWh]",
    )
    ps.save_fig(ax.get_figure(), "7_1_7_value_per_mwh_hist", png=True)


def cost_levels():
    if not have(NODR):
        return
    no = read(NODR, "summary.csv").iloc[0]
    rows = []
    for run, level in COST_LEVELS.items():
        if not have(run):
            continue
        s = read(run, "summary.csv").iloc[0]
        rows.append(
            {
                "Activation cost [€/MWh]": level,
                "Saving excl. activation [M€]": no.opex_MEUR
                - s.opex_excl_activation_MEUR,
                "Activation payments [M€]": s.activation_MEUR,
                "Net saving [M€]": no.opex_MEUR - s.opex_MEUR,
                "Net saving [%]": (no.opex_MEUR - s.opex_MEUR) / no.opex_MEUR * 100,
                "Shifted [TWh]": s.shifted_TWh,
            }
        )
    if not rows:
        return
    tab = pd.DataFrame(rows).sort_values("Activation cost [€/MWh]")
    ps.save_table(
        tab.rename(columns=SHORT),
        "7_1_7_activation_cost",
        label="tab:activation_cost",
        index=False,
        caption="Results per activation cost level. Gross is the saving "
        "before activation payments, Paid is the activation cost paid, and Net is the "
        "saving after activation payments.",
        decimals={
            "Cost [€/MWh]": 1,
            "Gross [M€]": 1,
            "Paid [M€]": 1,
            "Net [M€]": 1,
            "Net [%]": 2,
            "Shifted [TWh]": 1,
        },
    )

    fig, (a1, a2) = ps.pair_fig()
    x = range(len(tab))
    lab = [f"{c:g}" for c in tab["Activation cost [€/MWh]"]]
    ps.line_by_level(
        x,
        tab["Net saving [M€]"],
        a1,
        "Activation cost [€/MWh]",
        "Net saving [M€]",
        labels=lab,
    )
    ps.line_by_level(
        x,
        tab["Shifted [TWh]"],
        a2,
        "Activation cost [€/MWh]",
        "Shifted energy [TWh]",
        labels=lab,
    )
    ps.save_fig(fig, "7_1_7_cost_levels", png=True)


def main():
    print("7.1.7 Activation cost")
    value_histogram()
    cost_levels()


if __name__ == "__main__":
    ps.apply_style()
    main()
