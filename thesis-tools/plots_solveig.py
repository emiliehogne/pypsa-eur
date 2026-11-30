#!/usr/bin/env python
"""
Figures for 8.2.1 and 8.2.2 (Solveig), in the shared style from plot_style.py.

Run on the Mac from the repo root (the pypsa-eur folder), on branch
plots-solveig:

    python thesis-tools/plots_solveig.py

Reads:  thesis-tools/data_2050/*.csv  (output of extract_2050_results.py, made
        on Solstorm and copied here; see the top of that script)
        thesis-tools/data_2050/extract_results/<run>/*.csv  (output of Emilie's
        extract_results.py for EU150_w13_plow_smid_g_dr, EU150_w13_base_nodr,
        EU150_2050_ops_dr and EU150_2050_ops_nodr; kept here and not in
        thesis-tools/data/ so it does not clash with Emilie's local files)

How the extract_results data was made (Solstorm, compute node, conda env
pypsa-eur, from the pypsa-eur folder):

    git fetch origin thesis
    git show origin/thesis:thesis-tools/extract_results.py > thesis-tools/extract_results.py
    python - <<'EOF'
    import sys; sys.path.insert(0, "thesis-tools")
    from extract_results import extract
    S = "/mnt/beegfs/users/solvaarm/pypsa-eur/results"
    E = "/home/emililho/pypsa-eur-thesis/results"
    extract("EU150_2050_ops_dr",        f"{S}/EU150_2050_ops_dr/networks/solved_2050.nc")
    extract("EU150_2050_ops_nodr",      f"{S}/EU150_2050_ops_nodr/networks/solved_2050.nc")
    extract("EU150_w13_plow_smid_g_dr", f"{E}/EU150_w13_plow_smid_g_dr/networks/solved_2025.nc")
    extract("EU150_w13_base_nodr",      f"{E}/EU150_w13_base_nodr/networks/solved_2025.nc")
    EOF

It writes thesis-tools/data/<run>/; move those four folders to
thesis-tools/data_2050/extract_results/ on the Mac.
Writes: thesis-tools/figures/8_2_1_capacity_generation.pdf (and .png)
        thesis-tools/figures/8_2_2_dr_per_group.pdf (and .png)
        thesis-tools/figures/8_2_2_dr_daily_profile.pdf (and .png)
        thesis-tools/figures/8_2_2_dr_per_country.pdf (and .png)
        thesis-tools/tables/8_2_2_key_results.tex
        thesis-tools/tables/8_2_2_dr_per_country.tex

Storage capacity is electric output: pumped hydro, battery discharger times
BATTERY_DISCHARGER_EFF and fuel cell times FUEL_CELL_EFF. Both efficiencies are
checked in EU150_2050_expansion_nodr (n.links.efficiency: "battery discharger"
0.98, "H2 Fuel Cell" 0.5).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).parent))
import plot_style as ps  # noqa: E402

DATA = Path("thesis-tools/data_2050")
DATA_E = Path("thesis-tools/data_2050/extract_results")  # Emilie's format, one folder per run
TABLE_DIR = Path("thesis-tools/tables")
DR25, NODR25 = ps.BASE, ps.NODR                      # 2025 base with and without DR
DR50, NODR50 = "EU150_2050_ops_dr", "EU150_2050_ops_nodr"
LABELS = {DR25: "2025 (base)", DR50: "2050"}
FUEL_CELL_EFF = 0.5  # electric output per MW hydrogen input, checked in the 2050 network
BATTERY_DISCHARGER_EFF = 0.98  # electric output per MW from the battery, checked in the 2050 network
YEARS = {"2025": "2025", "2050": "2050"}


# ------------------------------------------------------------------ 8.2.1
def capacity_and_generation():
    """Installed capacity and annual generation per technology group, 2025 vs 2050."""
    print("8.2.1 capacity and generation mix")
    cap = pd.read_csv(DATA / "capacities.csv")

    def cap_year(y):
        c = cap[cap.run == int(y)] if cap.run.dtype != object else cap[cap.run == y]
        gen = c[c.component.isin(["Generator", "StorageUnit"])].set_index("carrier").opt
        s = gen.copy()
        links = c[c.component == "Link"].set_index("carrier").opt
        s["battery"] = links.get("battery discharger", 0.0) * BATTERY_DISCHARGER_EFF
        s["H2"] = links.get("H2 Fuel Cell", 0.0) * FUEL_CELL_EFF
        return s

    caps = pd.DataFrame({y: cap_year(y) for y in YEARS}).fillna(0).T
    caps = ps.group_carriers(caps)

    g = pd.read_csv(DATA / "generation.csv")
    g = g[g.run.isin(["2025_nodr", "2050_nodr"])]
    gen = g.pivot_table(index="run", columns="carrier", values="generation_TWh").fillna(0)
    # primary generation only: output from storage would count the same energy twice
    gen = gen.drop(columns=["PHS", "battery discharger", "H2 Fuel Cell"], errors="ignore")
    gen.index = [i[:4] for i in gen.index]
    gen = ps.group_carriers(gen)

    fig, axes = ps.pair_fig()
    for ax, df, unit in [(axes[0], caps, "Installed capacity [GW]"),
                         (axes[1], gen, "Annual generation [TWh]")]:
        bottom = np.zeros(len(df))
        x = np.arange(len(df))
        for col in df.columns:
            v = df[col].values
            if np.allclose(v, 0):
                continue
            ax.bar(x, v, 0.55, bottom=bottom, color=ps.TECH_COLORS[col], label=col,
                   edgecolor="white", linewidth=0.4)
            bottom += v
        ax.set_xticks(x, df.index)
        ax.set_ylabel(unit)
        ax.grid(axis="x", visible=False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="center left", bbox_to_anchor=(1.0, 0.5))
    ps.save_fig(fig, "8_2_1_capacity_generation", png=True)
    return caps, gen


# ------------------------------------------------------------------ 8.2.2
def read_e(run, f, **kw):
    return pd.read_csv(DATA_E / run / f, **kw)


def dr_per_group():
    """Shifted energy per DR group, 2025 base and 2050 (same figure type as 8.1.4)."""
    print("8.2.2 DR per DR group")
    rows = {}
    for run in [DR25, DR50]:
        d = read_e(run, "dr_country_group.csv").groupby("group").shifted_MWh.sum()
        rows[run] = d.groupby(ps.dr_group).sum() / 1e6  # TWh
    df = pd.DataFrame(rows).reindex([g for g in ps.DR_GROUP_COLORS])
    old = dict(ps.CASE_LABELS)
    ps.CASE_LABELS.update(LABELS)
    ax = ps.grouped_bar(df, ylabel="Shifted energy [TWh]", sort=False)
    ps.CASE_LABELS.clear(); ps.CASE_LABELS.update(old)
    ps.save_fig(ax.get_figure(), "8_2_2_dr_per_group", png=True)
    return df


def dr_daily_profile():
    """Average net load shift per hour of the day and DR group, 2025 base and 2050."""
    print("8.2.2 DR daily profile")
    prof = {y: ps.group_dr(read_e(run, "dr_daily_profile.csv", index_col=0)) / 1e3
            for y, run in [("2025 (base)", DR25), ("2050", DR50)]}
    fig, axes = ps.pair_fig()
    lim = max(p.abs().max().max() for p in prof.values()) * 1.05
    for ax, (title, p) in zip(axes, prof.items()):
        ps.daily_profile(p, ax=ax)
        ax.set_title(title)
        ax.set_ylim(-lim, lim)
        # half-width panels: every 6 h, so the hour labels do not overlap
        ax.set_xticks(range(0, 24, 6), [f"{h:02d}:00" for h in range(0, 24, 6)])
    axes[0].get_legend().remove()
    axes[1].set_ylabel("")
    ps.save_fig(fig, "8_2_2_dr_daily_profile", png=True)
    return prof


def dr_per_country():
    """Shifted energy per country, GWh and share of demand, 2025 base and 2050 (figure and table)."""
    print("8.2.2 DR per country")
    cols = {}
    for y, run in [("2025", DR25), ("2050", DR50)]:
        dr = read_e(run, "dr_country_group.csv").groupby("country").shifted_MWh.sum()
        dem = read_e(run, "demand_country.csv", index_col=0).demand_MWh
        cols[f"{y} [GWh]"] = dr / 1e3
        cols[f"{y} [% of demand]"] = dr / dem * 100
    tab = pd.DataFrame(cols).sort_values("2050 [GWh]", ascending=False)
    tab.index.name = "Country"
    # Figure: two panels with the same country order (by 2050 GWh), top = GWh,
    # bottom = share of demand. Country codes are shown under both panels.
    # Countries without DR data in both years are left out (they are still in the table).
    fig_tab = tab[(tab["2025 [GWh]"] > 0) | (tab["2050 [GWh]"] > 0)]
    fig, axes = ps.new_fig("tall", nrows=2, sharex=True, constrained_layout=True)
    old = dict(ps.CASE_LABELS)
    ps.CASE_LABELS.update(LABELS)
    for ax, unit, ylabel in [(axes[0], "GWh", "Shifted energy [GWh]"),
                             (axes[1], "% of demand", "Shifted energy [% of demand]")]:
        d = pd.DataFrame({DR25: fig_tab[f"2025 [{unit}]"], DR50: fig_tab[f"2050 [{unit}]"]})
        ps.grouped_bar(d, ax=ax, ylabel=ylabel, sort=False)
        ax.tick_params(axis="x", labelbottom=True, labelrotation=0)
    ps.CASE_LABELS.clear(); ps.CASE_LABELS.update(old)
    axes[1].get_legend().remove()
    ps.save_fig(fig, "8_2_2_dr_per_country", png=True)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    ps.TABLE_DIR = TABLE_DIR
    # Like Emilie's table in 8.1.3: only countries with DR data are listed
    # (AL, BA, ME, MK, RS and XK have demand but no DR data, in both years).
    ps.save_table(tab.dropna(how="all"), "8_2_2_dr_per_country",
                  caption="Shifted energy per country in the 2025 base case and in 2050.",
                  label="tab:dr_per_country_2050", decimals=1)
    # [H] instead of [htbp], so the table stays where it is put in the text
    # (with [htbp] LaTeX moves this long table to the page after the figure).
    path = TABLE_DIR / "8_2_2_dr_per_country.tex"
    path.write_text(path.read_text().replace("\\begin{table}[htbp]", "\\begin{table}[H]"))
    return tab


def key_results():
    """Main results 2025 vs 2050, written as a LaTeX table in the same style as
    the handwritten tables in Analysis.tex (threeparttable, [H])."""
    print("8.2.2 key results table")
    sav = pd.read_csv(DATA / "savings.csv").set_index("year")
    sav.index = sav.index.astype(str)
    grp = pd.read_csv(DATA / "dr_by_group.csv").groupby("run")[["shifted_MWh", "potential_down_MWh"]].sum()
    g = pd.read_csv(DATA / "generation.csv")
    vre = ["onwind", "offwind-ac", "offwind-dc", "offwind-float", "solar", "solar-hsat"]
    curt = g[g.carrier.isin(vre)].groupby("run").curtailment_TWh.sum()
    sto = pd.read_csv(DATA / "storage_use.csv").pivot_table(
        index="carrier", columns="run", values="energy_in_TWh")

    # cross-check against Emilie's extraction (same runs, other script)
    for y, run in [("2025", DR25), ("2050", DR50)]:
        e = read_e(run, "summary.csv").iloc[0]
        assert abs(e.shifted_TWh - sav.at[y, "shifted_TWh"]) < 1e-3, (y, "shifted")

    def r(x, d=1):
        return f"{x:,.{d}f}".replace(",", "\\,")

    def pair(a, b, d=1):
        return f"{r(a, d)} / {r(b, d)}"

    def sto_pair(carrier, y):
        if carrier not in sto.index or pd.isna(sto.at[carrier, f"{y}_nodr"]):
            return "--"
        return pair(sto.at[carrier, f"{y}_nodr"], sto.at[carrier, f"{y}_dr"])

    v = {}
    for y in ["2025", "2050"]:
        s = sav.loc[y]
        v[y] = [
            r(s.objective_nodr_MEUR),
            r(s.saving_MEUR),
            r(s.saving_pct_of_objective, 2),
            r(s.shifted_TWh),
            r(s.saving_per_MWh),
            r(grp.at[f"{y}_dr", "potential_down_MWh"] / 1e6),
            r(100 * grp.at[f"{y}_dr", "shifted_MWh"] / grp.at[f"{y}_dr", "potential_down_MWh"]),
            pair(curt[f"{y}_nodr"], curt[f"{y}_dr"]),
            sto_pair("battery charger", y),
            sto_pair("H2 Electrolysis", y),
            sto_pair("PHS (charging)", y),
        ]
    names = [
        ("Operating cost without DR", "M\\euro"),
        ("DR cost saving", "M\\euro"),
        ("DR cost saving, share of operating cost", "\\%"),
        ("Shifted energy", "TWh"),
        ("Saving per shifted MWh", "\\euro"),
        ("Maximum possible load decrease\\tnote{a}", "TWh"),
        ("Share of the maximum used", "\\%"),
        ("Curtailed wind and solar, without / with DR", "TWh"),
        ("Battery charging, without / with DR\\tnote{b}", "TWh"),
        ("Electricity to electrolysis, without / with DR\\tnote{b}", "TWh"),
        ("Pumping in pumped hydro, without / with DR", "TWh"),
    ]
    lines = []
    for i, (name, unit) in enumerate(names):
        if i in (3, 7):
            lines.append("    \\addlinespace")
        lines.append(f"    {name} & {unit} & {v['2025'][i]} & {v['2050'][i]} \\\\")
    tex = "\n".join([
        "\\begin{table}[H]",
        "  \\centering",
        "  \\begin{threeparttable}",
        "  \\caption{Main results for demand response in the 2025 base case and in 2050. Both use achievable participation, the base shift times and weather year 2013.}",
        "  \\label{tab:key_results_2050}",
        "  \\begin{tabular}{llrr}",
        "    \\toprule",
        "     & Unit & 2025 & 2050 \\\\",
        "    \\midrule",
        *lines,
        "    \\bottomrule",
        "  \\end{tabular}",
        "  \\begin{tablenotes}\\footnotesize",
        "    \\item[a] Sum over the year of the largest load decrease the DR potential allows in each hour.",
        "    \\item[b] No battery or hydrogen storage is included in the 2025 runs.",
        "  \\end{tablenotes}",
        "  \\end{threeparttable}",
        "\\end{table}",
        "",
    ])
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    (TABLE_DIR / "8_2_2_key_results.tex").write_text(tex)
    return v


if __name__ == "__main__":
    ps.apply_style()
    caps, gen = capacity_and_generation()
    print(caps.round(0)); print(gen.round(0))
    print(dr_per_group().round(2))
    for k, p in dr_daily_profile().items():
        print(k, "max/min GW:", p.max().round(2).to_dict(), p.min().round(2).to_dict())
    print(dr_per_country().round(2).head(10))
    for y, vals in key_results().items():
        print(y, vals)
