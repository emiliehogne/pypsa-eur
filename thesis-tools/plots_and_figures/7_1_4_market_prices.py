#!/usr/bin/env python
"""Figures and table for Section 7.1.4: market prices with and without DR."""

import numpy as np
import pandas as pd
from _common import BASE, NODR, have, ps, read

WEEK = slice("2013-01-14", "2013-01-21")
WEEK_COUNTRIES = ["DE", "FR"]
STATS_COUNTRIES = [
    "DE",
    "FR",
    "GB",
    "ES",
    "IT",
    "NL",
    "PL",
    "IE",
    "RO",
    "BG",
    "GR",
    "CH",
    "NO",
    "SE",
    "EU",
]


def duration_zoom(p_dr, p_no):
    fig, (a1, a2) = ps.pair_fig()
    n = len(p_dr)
    srt_dr = np.sort(p_dr.values)[::-1]
    srt_no = np.sort(p_no.values)[::-1]
    for ax, (lo, hi), title in [
        (a1, (1, 500), "Most expensive 500 hours"),
        (a2, (n - 999, n), "Cheapest 1000 hours"),
    ]:
        ps.price_duration_curve(p_dr, p_no, ax=ax)
        ax.set_xlim(lo, hi)
        win = np.r_[srt_dr[lo - 1 : hi], srt_no[lo - 1 : hi]]
        pad = 0.05 * (win.max() - win.min())
        ax.set_ylim(win.min() - pad, win.max() + pad)
        ax.set_title(title)
    a2.set_ylabel("")
    a2.get_legend().remove()
    return fig


def price_week(p_dr, p_no):
    dem = read(BASE, "demand_country.csv", index_col=0).demand_MWh
    dr = read(BASE, "dr_country_group.csv").groupby("country").shifted_MWh.sum()
    share = dr / dem
    fig, axes = ps.pair_fig()
    for ax, c in zip(axes, WEEK_COUNTRIES):
        ps.price_timeseries(p_dr.loc[WEEK, c], p_no.loc[WEEK, c], ax=ax)
        ax.get_legend().remove()
        ax.set_title(f"{c} ({share[c] * 100:.1f} % of demand shifted)")
    axes[1].set_ylabel("")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    return fig


def price_stats(p_dr, p_no):
    tab = pd.DataFrame(
        {
            "Mean w/o DR": p_no.mean(),
            "Mean with DR": p_dr.mean(),
            "Std w/o DR": p_no.std(),
            "Std with DR": p_dr.std(),
        }
    )
    tab = tab.loc[[c for c in STATS_COUNTRIES if c in tab.index]]
    tab.index.name = "Country"
    ps.save_table(
        tab,
        "7_1_4_price_stats",
        caption="Mean and standard deviation of hourly "
        "electricity prices with and without DR, base case [€/MWh].",
        label="tab:price_stats",
        decimals=1,
    )


def main():
    print("7.1.4 Market prices")
    if not (have(BASE) and have(NODR)):
        return
    p_dr = read(BASE, "prices_country.csv", index_col=0, parse_dates=True)
    p_no = read(NODR, "prices_country.csv", index_col=0, parse_dates=True)

    ax = ps.price_duration_curve(p_dr["EU"], p_no["EU"])
    ps.save_fig(ax.get_figure(), "7_1_4_price_duration_base", png=True)
    ps.save_fig(
        duration_zoom(p_dr["EU"], p_no["EU"]), "7_1_4_price_duration_zoom", png=True
    )
    ps.save_fig(
        price_week(p_dr, p_no), "7_1_4_price_week_" + "_".join(WEEK_COUNTRIES), png=True
    )
    price_stats(p_dr, p_no)


if __name__ == "__main__":
    ps.apply_style()
    main()
