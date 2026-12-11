#!/usr/bin/env python
"""Figures and tables for Section 7.2.2: demand response and prices in 2025 and 2050."""

import numpy as np
import pandas as pd
from _common import TOOLS, ps

DATA = TOOLS / "data" / "2050"
DATA_E = DATA / "runs"
TABLE_DIR = ps.TABLE_DIR
DR25 = ps.BASE
DR50 = "EU150_2050_ops_dr"
LABELS = {DR25: "2025 (base)", DR50: "2050"}


def read_e(run, f, **kw):
    return pd.read_csv(DATA_E / run / f, **kw)


def dr_per_group():
    print("7.2.2 DR per DR group")
    rows = {}
    for run in [DR25, DR50]:
        d = read_e(run, "dr_country_group.csv").groupby("group").shifted_MWh.sum()
        rows[run] = d.groupby(ps.dr_group).sum() / 1e6
    df = pd.DataFrame(rows).reindex([g for g in ps.DR_GROUP_COLORS])
    old = dict(ps.CASE_LABELS)
    ps.CASE_LABELS.update(LABELS)
    ax = ps.grouped_bar(df, ylabel="Shifted energy [TWh]", sort=False)
    ps.CASE_LABELS.clear(); ps.CASE_LABELS.update(old)
    ps.save_fig(ax.get_figure(), "7_2_2_dr_per_group", png=True)
    return df


def dr_daily_profile():
    print("7.2.2 DR daily profile")
    prof = {y: ps.group_dr(read_e(run, "dr_daily_profile.csv", index_col=0)) / 1e3
            for y, run in [("2025 (base)", DR25), ("2050", DR50)]}
    fig, axes = ps.pair_fig()
    lim = max(p.abs().max().max() for p in prof.values()) * 1.05
    for ax, (title, p) in zip(axes, prof.items()):
        ps.daily_profile(p, ax=ax)
        ax.set_title(title)
        ax.set_ylim(-lim, lim)

        ax.set_xticks(range(0, 24, 6), [f"{h:02d}:00" for h in range(0, 24, 6)])
    axes[0].get_legend().remove()
    axes[1].set_ylabel("")
    ps.save_fig(fig, "7_2_2_dr_daily_profile", png=True)
    return prof


def dr_per_country():
    print("7.2.2 DR per country")
    cols = {}
    for y, run in [("2025", DR25), ("2050", DR50)]:
        dr = read_e(run, "dr_country_group.csv").groupby("country").shifted_MWh.sum()
        dem = read_e(run, "demand_country.csv", index_col=0).demand_MWh
        cols[f"{y} [GWh]"] = dr / 1e3
        cols[f"{y} [% of demand]"] = dr / dem * 100
    tab = pd.DataFrame(cols).sort_values("2050 [GWh]", ascending=False)
    tab.index.name = "Country"


    fig_tab = tab[(tab["2025 [GWh]"] > 0) | (tab["2050 [GWh]"] > 0)]
    fig, axes = ps.new_fig("tall", nrows=2, sharex=True, constrained_layout=True)
    old = dict(ps.CASE_LABELS)
    ps.CASE_LABELS.update(LABELS)
    for ax, unit, ylabel in [(axes[0], "GWh", "Shifted energy [GWh]"),
                             (axes[1], "% of demand", "Shifted energy [% of demand]")]:
        d = pd.DataFrame({DR25: fig_tab[f"2025 [{unit}]"], DR50: fig_tab[f"2050 [{unit}]"]})
        d.index = ps.country_names(d.index)
        ps.grouped_bar(d, ax=ax, ylabel=ylabel, sort=False)
    axes[1].tick_params(axis="x", labelrotation=90)
    ps.CASE_LABELS.clear(); ps.CASE_LABELS.update(old)
    axes[1].get_legend().remove()
    ps.save_fig(fig, "7_2_2_dr_per_country", png=True)

    country_table(tab)
    return tab


def country_table(tab):
    val = pd.read_csv(DATA / "dr_by_country.csv").pivot(
        index="country", columns="run", values="value_per_MWh")
    shifted = pd.read_csv(DATA / "dr_by_country.csv").pivot(
        index="country", columns="run", values="shifted_MWh")
    t = tab.dropna(how="all")

    for y in ["2025", "2050"]:
        diff = (shifted[f"{y}_dr"].reindex(t.index) / 1e3 - t[f"{y} [GWh]"]).abs().max()
        assert diff < 1e-3, (y, "shifted per country differs", diff)

    def r(x, d=1):
        return f"{x:,.{d}f}".replace(",", "\\,")

    lines = []
    for c in t.index:
        row = [r(t.at[c, "2025 [GWh]"]), r(t.at[c, "2050 [GWh]"]),
               r(t.at[c, "2025 [% of demand]"]), r(t.at[c, "2050 [% of demand]"]),
               r(val.at[c, "2025_dr"]), r(val.at[c, "2050_dr"])]
        lines.append(f"    {ps.country_names([c])[0]} & " + " & ".join(row) + " \\\\")
    tex = "\n".join([
        "\\begin{table}[!htb]",
        "  \\centering",
        "  \\begin{threeparttable}",
        "  \\caption{Shifted energy, share of the annual demand and value per shifted MWh per country in the 2025 base case and in 2050.}",
        "  \\label{tab:dr_per_country_2050}",
        "  \\begin{tabular}{lrrrrrr}",
        "    \\toprule",
        "    Country & \\multicolumn{2}{c}{Shifted energy (GWh)} & \\multicolumn{2}{c}{Share of demand (\\%)} & \\multicolumn{2}{c}{Value (\\euro/MWh)\\tnote{a}} \\\\",
        "    \\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7}",
        "     & 2025 & 2050 & 2025 & 2050 & 2025 & 2050 \\\\",
        "    \\midrule",
        *lines,
        "    \\bottomrule",
        "  \\end{tabular}",
        "  \\begin{tablenotes}\\footnotesize",
        "    \\item[a] Nodal price multiplied by the load decrease minus the load increase, summed over the year and divided by the shifted energy (load decrease). Since the 2050 prices are not unique in the hours where all capacity is fully used, the 2050 values depend on which of these prices the solver returns. The shifted energy does not depend on this.",
        "  \\end{tablenotes}",
        "  \\end{threeparttable}",
        "\\end{table}",
        "",
    ])
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    (TABLE_DIR / "7_2_2_dr_per_country.tex").write_text(tex)


def key_results():
    print("7.2.2 key results table")
    sav = pd.read_csv(DATA / "savings.csv").set_index("year")
    sav.index = sav.index.astype(str)
    tot = pd.read_csv(DATA / "totals.csv").set_index("run")
    g = pd.read_csv(DATA / "generation.csv")
    vre = ["onwind", "offwind-ac", "offwind-dc", "offwind-float", "solar", "solar-hsat"]
    curt = g[g.carrier.isin(vre)].groupby("run").curtailment_TWh.sum()
    p = pd.read_csv(DATA / "price_eu_hourly.csv", index_col=0, parse_dates=True)
    day = p.resample("D")
    spread = (day.max() - day.min()).mean()
    sto = pd.read_csv(DATA / "storage_use.csv").pivot_table(
        index="carrier", columns="run", values="energy_in_TWh")

    for y, run in [("2025", DR25), ("2050", DR50)]:
        e = read_e(run, "summary.csv").iloc[0]
        assert abs(e.shifted_TWh - sav.at[y, "shifted_TWh"]) < 1e-3, (y, "shifted")
    assert round(spread["2025_nodr"], 1) == 25.5
    assert round(curt["2025_nodr"], 1) == 48.8

    def r(x, d=1):
        s_ = f"{x:,.{d}f}".replace(",", "\\,")
        return f"${s_}$" if x < 0 else s_

    v = {}
    for y in ["2025", "2050"]:
        s_ = sav.loc[y]
        v[y] = [
            r(s_.objective_nodr_MEUR),
            r(s_.objective_dr_MEUR),
            r(s_.saving_MEUR),
            r(s_.saving_pct_of_objective, 2),
            r(s_.shifted_TWh),
            r(s_.saving_per_MWh),
            r(tot.at[f"{y}_dr", "co2_Mt"] - tot.at[f"{y}_nodr", "co2_Mt"]),
            r(curt[f"{y}_nodr"]),
            r(curt[f"{y}_dr"] - curt[f"{y}_nodr"]),
            ("--" if y == "2025" else r(sto.at["battery charger", f"{y}_dr"] - sto.at["battery charger", f"{y}_nodr"])),
            r(spread[f"{y}_nodr"]),
        ]
    names = [
        "System cost without DR (M\\euro)",
        "System cost with DR (M\\euro)",
        "Cost saving (M\\euro)",
        "Cost saving (\\%)",
        "Shifted energy (TWh)",
        "Saving per shifted MWh (\\euro)",
        "CO$_2$ change (Mt)\\tnote{a}",
        "Curtailment without DR (TWh)",
        "Curtailment change with DR (TWh)",
        "Battery charging change with DR (TWh)\\tnote{b}",
        "Daily price spread without DR (\\euro/MWh)\\tnote{c}",
    ]
    lines = [f"    {n} & {v['2025'][i]} & {v['2050'][i]} \\\\" for i, n in enumerate(names)]
    tex = "\n".join([
        "\\begin{table}[H]",
        "  \\centering",
        "  \\begin{threeparttable}",
        "  \\caption{Main results for demand response in the 2025 base case and in 2050, with the same measures as in Table~\\ref{tab:weather_results}. Both use achievable participation, the base shift times and weather year 2013.}",
        "  \\label{tab:key_results_2050}",
        "  \\begin{tabular}{lrr}",
        "    \\toprule",
        "     & 2025 & 2050 \\\\",
        "    \\midrule",
        *lines,
        "    \\bottomrule",
        "  \\end{tabular}",
        "  \\begin{tablenotes}\\footnotesize",
        "    \\item[a] The CO$_2$ emissions are zero in both 2050 runs because of the CO$_2$ cap.",
        "    \\item[b] No batteries are included in the 2025 runs.",
        "    \\item[c] In the hours with the highest prices, the 2050 prices are not unique. Several sets of prices give the same system cost, as explained later in this section.",
        "  \\end{tablenotes}",
        "  \\end{threeparttable}",
        "\\end{table}",
        "",
    ])
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    (TABLE_DIR / "7_2_2_key_results.tex").write_text(tex)
    return v


def prices_2050():
    print("7.2.2 prices 2025 vs 2050")
    p = pd.read_csv(DATA / "price_eu_hourly.csv", index_col=0, parse_dates=True)
    assert len(p) == 8760 and not p.isna().any().any()
    assert round(p["2025_nodr"].mean(), 1) == 73.4 and round(p["2025_dr"].mean(), 1) == 73.4
    assert round(p["2025_nodr"].std(), 1) == 14.3 and round(p["2025_dr"].std(), 1) == 13.8

    hours = np.arange(1, len(p) + 1)

    def dur(col):
        return np.sort(p[col].values)[::-1]

    fig, axes = ps.pair_fig()
    ax = axes[0]
    ax.plot(hours, dur("2050_nodr"), color=ps.NO_DR, label="2050 without DR")
    ax.plot(hours, dur("2050_dr"), color=ps.DR, label="2050 with DR")
    ax.set_ylim(bottom=0)
    ax.set_title("2050, full price range", loc="left")
    ax = axes[1]
    ax.plot(hours, dur("2025_nodr"), color=ps.NO_DR, ls="--", label="2025 without DR")
    ax.plot(hours, dur("2025_dr"), color=ps.DR, ls="--", label="2025 with DR")
    ax.plot(hours, dur("2050_nodr"), color=ps.NO_DR, label="2050 without DR")
    ax.plot(hours, dur("2050_dr"), color=ps.DR, label="2050 with DR")
    ax.set_ylim(0, 150)
    ax.set_title("2025 and 2050, prices up to 150 €/MWh", loc="left")
    for ax in axes:
        ax.set_xlim(1, len(hours))
        ax.set_xlabel("Hours of the year, sorted")
    axes[0].set_ylabel("Price [€/MWh]")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncols=4)
    ps.save_fig(fig, "7_2_2_price_duration", png=True)

    cols = ["2025_nodr", "2025_dr", "2050_nodr", "2050_dr"]

    def r(x):
        return f"{x:,.1f}".replace(",", "\\,")

    lines = [f"    {y} & {r(p[f'{y}_nodr'].mean())} & {r(p[f'{y}_dr'].mean())} & "
             f"{r(p[f'{y}_nodr'].std())} & {r(p[f'{y}_dr'].std())} \\\\" for y in ["2025", "2050"]]
    tex = "\n".join([
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Mean and standard deviation of the hourly European electricity price with and without DR, 2025 base case and 2050 [\\euro{}/MWh]. The European price is the average of the nodal prices in each hour, weighted by the load at each node.}",
        "\\label{tab:price_stats_2050}",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Year & Mean w/o DR & Mean with DR & Std w/o DR & Std with DR \\\\",
        "\\midrule",
        *lines,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ])
    (TABLE_DIR / "7_2_2_price_stats.tex").write_text(tex)

    hi = p.index[p["2050_nodr"] > 200]
    print("  hours > 200 EUR/MWh (2050 without DR) per month:",
          pd.Series(hi.month).value_counts().sort_index().to_dict())
    hi = p.index[p["2050_nodr"] > 1000]
    print("  hours > 1000 EUR/MWh (2050 without DR) per month:",
          pd.Series(hi.month).value_counts().sort_index().to_dict())
    print("  highest hour 2050 without DR:", p["2050_nodr"].idxmax())
    return p[cols].describe()


def main():
    print(dr_per_group().round(2))
    for k, p in dr_daily_profile().items():
        print(k, "max/min GW:", p.max().round(2).to_dict(), p.min().round(2).to_dict())
    print(dr_per_country().round(2).head(10))
    for y, vals in key_results().items():
        print(y, vals)
    print(prices_2050().round(1))


if __name__ == "__main__":
    ps.apply_style()
    main()
