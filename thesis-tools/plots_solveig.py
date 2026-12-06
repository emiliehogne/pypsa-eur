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
        thesis-tools/tables/8_2_1_capacity.tex            (tab:capacity_2050, capacity and annual energy)
        thesis-tools/tables/8_2_1_text_numbers.txt        (every number in the 8.2.1 text)
        thesis-tools/figures/8_2_2_dr_per_group.pdf (and .png)
        thesis-tools/figures/8_2_2_dr_daily_profile.pdf (and .png)
        thesis-tools/figures/8_2_2_dr_per_country.pdf (and .png)
        thesis-tools/tables/8_2_2_key_results.tex
        thesis-tools/tables/8_2_2_dr_per_country.tex
        thesis-tools/figures/8_2_2_price_duration.pdf (and .png)
        thesis-tools/tables/8_2_2_price_stats.tex          (tab:price_stats_2050)

Storage capacity is electric output: pumped hydro, battery discharger times
BATTERY_DISCHARGER_EFF (= battery charger capacity, see the constants below) and
fuel cell times FUEL_CELL_EFF.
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
FUEL_CELL_EFF = 0.5  # electric output per MW hydrogen input ("H2 Fuel Cell" efficiency in the 2050 network)
# Battery charger and discharger each have the square root of the "battery inverter"
# round-trip efficiency (0.96 in the 2050 costs), see add_electricity.py (attach_stores,
# roundtrip_correction 0.5). solve_network.py adds the constraint
# p_nom(charger) = efficiency * p_nom(discharger), so the electric output capacity of
# the batteries equals the charger capacity. This is asserted in capacity_and_generation().
BATTERY_DISCHARGER_EFF = 0.96 ** 0.5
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
        assert abs(s["battery"] - links.get("battery charger", 0.0)) < 1e-3, (y, "battery power")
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
    # legend under the panels (in stack order, bottom first), so the figure keeps
    # the text width and the fonts are not scaled down in the report
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncols=4)
    ps.save_fig(fig, "8_2_1_capacity_generation", png=True)
    return caps, gen


def capacity_table():
    """tab:capacity_2050 in 8.2.1: installed capacity and annual energy, 2025 vs 2050,
    runs without DR. One row per technology, so capacity and generation can be read
    side by side (threeparttable). Placed with [!htb], not [H] or [htbp]: the table is too tall to fit
    under the text on the same page. [H] leaves a half-empty page, and [htbp]
    puts it alone on its own page. [!htb] puts it at the top of the next page with text under it.

    Capacity: 2025 = EU150_w13_base_nodr, 2050 = EU150_2050_expansion_nodr (opt).
    Energy: 2025_nodr and 2050_nodr runs (generation.csv, storage_use.csv).
    Generation from pumped hydro, batteries and fuel cells is not counted in the
    total, since it only moves electricity that is already produced. For storage
    the energy columns give electricity charged / discharged."""
    print("8.2.1 capacity and energy table")
    cap = pd.read_csv(DATA / "capacities.csv")
    cap["run"] = cap.run.astype(str)
    c = cap.pivot_table(index="carrier", columns="run", values="opt", aggfunc="sum").fillna(0)
    tr = pd.read_csv(DATA / "transmission.csv")
    tr["run"] = tr.run.astype(str)
    tw = tr.groupby("run").opt_TWkm.sum()
    g = pd.read_csv(DATA / "generation.csv")
    gen = g.pivot_table(index="carrier", columns="run", values="generation_TWh").fillna(0)
    curt = g.pivot_table(index="carrier", columns="run", values="curtailment_TWh").fillna(0)
    sto = pd.read_csv(DATA / "storage_use.csv").pivot_table(
        index="carrier", columns="run", values="energy_in_TWh")
    # carriers that are built but too small to report must really be zero
    assert c.at["offwind-float", "2050"] < 1e-3 and c.at["solar-hsat", "2050"] < 1e-3

    def r(x, d=1):
        return f"{x:,.{d}f}".replace(",", "\\,")

    def capv(carriers, y, scale=1.0):
        return sum(c.at[k, y] for k in carriers if k in c.index) * scale

    def genv(carriers, y):
        return gen.reindex(carriers, fill_value=0)[f"{y}_nodr"].sum()

    gen_groups = [
        ("Onshore wind", ["onwind"], ""),
        ("Offshore wind", ["offwind-ac", "offwind-dc", "offwind-float"], ""),
        ("Solar", ["solar", "solar-hsat"], ""),
        ("Hydro (reservoir and run-of-river)", ["hydro", "ror"], ""),
        ("Nuclear", ["nuclear"], ""),
        ("Biomass", ["biomass"], ""),
        ("Waste and geothermal", ["waste", "geothermal"], ""),
        ("Fossil", ["CCGT", "OCGT", "coal", "lignite", "oil"], ""),
    ]
    vre = ["onwind", "offwind-ac", "offwind-dc", "offwind-float", "solar", "solar-hsat"]
    lines = []
    tot = {"2025": 0.0, "2050": 0.0}
    for name, carriers, note in gen_groups:
        cells = [r(capv(carriers, y)) for y in ["2025", "2050"]]
        cells += [r(genv(carriers, y)) for y in ["2025", "2050"]]
        for y in tot:
            tot[y] += genv(carriers, y)
        lines.append(f"    {name}{note} & " + " & ".join(cells) + " \\\\")
    lines.append(f"    Total generation & & & {r(tot['2025'])} & {r(tot['2050'])} \\\\")

    def curt_cell(y):
        cv = curt.loc[vre, f"{y}_nodr"].sum()
        share = 100 * cv / (gen.loc[vre, f"{y}_nodr"].sum() + cv)
        return f"{r(cv)} ({r(share)}\\,\\%)"
    lines.append(f"    Curtailed wind and solar (share of available) & & & {curt_cell('2025')} & {curt_cell('2050')} \\\\")
    lines.append("    \\addlinespace")

    def io(charge_carrier, out_carrier, y):
        if charge_carrier not in sto.index or pd.isna(sto.at[charge_carrier, f"{y}_nodr"]):
            return "--"
        return f"{r(sto.at[charge_carrier, f'{y}_nodr'])} / {r(gen.at[out_carrier, f'{y}_nodr'])}"

    lines.append(f"    Pumped hydro\\tnote{{a}} & {r(capv(['PHS'], '2025'))} & {r(capv(['PHS'], '2050'))}"
                 f" & {io('PHS (charging)', 'PHS', '2025')} & {io('PHS (charging)', 'PHS', '2050')} \\\\")
    lines.append(f"    Battery\\tnote{{a,b}} & -- & {r(capv(['battery charger'], '2050'))}"
                 f" & -- & {io('battery charger', 'battery discharger', '2050')} \\\\")
    lines.append(f"    Battery storage (GWh)\\tnote{{b}} & -- & {r(capv(['battery'], '2050'))} & & \\\\")
    lines.append(f"    Electrolysis\\tnote{{a,b}} & -- & {r(capv(['H2 Electrolysis'], '2050'))}"
                 f" & -- & {r(sto.at['H2 Electrolysis', '2050_nodr'])} \\\\")
    lines.append(f"    Hydrogen storage (TWh)\\tnote{{b}} & -- & {r(capv(['H2'], '2050', 1e-3))} & & \\\\")
    lines.append(f"    Fuel cell\\tnote{{a,b,c}} & -- & {r(capv(['H2 Fuel Cell'], '2050', FUEL_CELL_EFF))}"
                 f" & -- & {r(gen.at['H2 Fuel Cell', '2050_nodr'])} \\\\")
    lines.append("    \\addlinespace")
    lines.append(f"    Transmission (TW\\,km) & {r(tw['2025'])} & {r(tw['2050'])} & & \\\\")
    fc_in = c.at["H2 Fuel Cell", "2050"]
    tex = "\n".join([
        "\\begin{table}[!htb]",
        "  \\centering",
        "  \\begin{threeparttable}",
        "  \\caption{Installed capacity and annual electricity in the 2025 system and in the 2050 system found by capacity expansion, in the runs without demand response.}",
        "  \\label{tab:capacity_2050}",
        "  \\begin{tabular}{lrrrr}",
        "    \\toprule",
        "     & \\multicolumn{2}{c}{Capacity (GW)} & \\multicolumn{2}{c}{Generation (TWh)} \\\\",
        "    \\cmidrule(lr){2-3} \\cmidrule(lr){4-5}",
        "    Technology & 2025 & 2050 & 2025 & 2050 \\\\",
        "    \\midrule",
        *lines,
        "    \\bottomrule",
        "  \\end{tabular}",
        "  \\begin{tablenotes}\\footnotesize",
        "    \\item[a] For pumped hydro and batteries: electricity charged / discharged over the year. For electrolysis: electricity used. For fuel cells: electricity produced. This is not included in the total generation, since storage only moves electricity that has already been produced.",
        "    \\item[b] No battery or hydrogen storage is included in the 2025 runs.",
        f"    \\item[c] Electric capacity, calculated from {r(fc_in)}\\,GW of hydrogen input and the fuel cell efficiency of {FUEL_CELL_EFF*100:.0f}\\,\\% used in the model.",
        "  \\end{tablenotes}",
        "  \\end{threeparttable}",
        "\\end{table}",
        "",
    ])
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    (TABLE_DIR / "8_2_1_capacity.tex").write_text(tex)


def text_numbers_8_2_1():
    """All numbers used in the text of 8.2.1, written to
    thesis-tools/tables/8_2_1_text_numbers.txt so they can be checked."""
    print("8.2.1 numbers in the text")
    cap = pd.read_csv(DATA / "capacities.csv")
    cap["run"] = cap.run.astype(str)
    c = cap.pivot_table(index="carrier", columns="run", values="opt", aggfunc="sum").fillna(0)
    g = pd.read_csv(DATA / "generation.csv")
    gen = g.pivot_table(index="carrier", columns="run", values="generation_TWh").fillna(0)
    curt = g.pivot_table(index="carrier", columns="run", values="curtailment_TWh").fillna(0)
    sto = pd.read_csv(DATA / "storage_use.csv").pivot_table(
        index="carrier", columns="run", values="energy_in_TWh")
    tr = pd.read_csv(DATA / "transmission.csv")
    tr["run"] = tr.run.astype(str)
    tr = tr.set_index(["run", "type"])

    storage_out = ["PHS", "battery discharger", "H2 Fuel Cell"]
    wind = ["onwind", "offwind-ac", "offwind-dc", "offwind-float"]
    solar = ["solar", "solar-hsat"]
    vre = wind + solar
    out = []

    def add(text, value, d=1, unit=""):
        out.append(f"{text}: {value:,.{d}f} {unit}".rstrip())

    for y in ["2025", "2050"]:
        run = f"{y}_nodr"
        prim = gen[run].drop(storage_out, errors="ignore")
        total = prim.sum()
        out.append(f"--- {y}, run without DR")
        add("Total primary generation (excl. storage output)", total, 1, "TWh")
        add("Share wind + solar", 100 * prim[vre].sum() / total, 1, "%")
        add("Share solar", 100 * prim[solar].sum() / total, 1, "%")
        add("Share wind", 100 * prim[wind].sum() / total, 1, "%")
        add("Share hydro (reservoir + ror)", 100 * prim[["hydro", "ror"]].sum() / total, 1, "%")
        add("Share nuclear", 100 * prim["nuclear"] / total, 1, "%")
        add("Share biomass", 100 * prim["biomass"] / total, 1, "%")
        add("Nuclear generation", prim["nuclear"], 1, "TWh")
        cv = curt.loc[vre, run].sum()
        add("Curtailed wind + solar", cv, 1, "TWh")
        add("Curtailed share of available wind + solar", 100 * cv / (prim[vre].sum() + cv), 1, "%")
        add("Curtailed solar", curt.loc[solar, run].sum(), 1, "TWh")
        add("Curtailed onshore wind", curt.at["onwind", run], 1, "TWh")
        add("Curtailed offshore wind", curt.loc[["offwind-ac", "offwind-dc", "offwind-float"], run].sum(), 1, "TWh")

    out.append("--- 2050 storage (capacity expansion, used in both ops runs)")
    bat_p = c.at["battery charger", "2050"]
    bat_dis = c.at["battery discharger", "2050"]
    bat_e = c.at["battery", "2050"]
    add("Battery power, electric (= charger p_nom)", bat_p, 1, "GW")
    add("Battery energy", bat_e, 1, "GWh")
    add("Battery hours at full discharge (energy / discharger p_nom)", bat_e / bat_dis, 2, "h")
    add("Battery hours at full charge (energy / (charger p_nom * eff))", bat_e / (bat_p * BATTERY_DISCHARGER_EFF), 2, "h")
    add("Battery charging over the year, without DR", sto.at["battery charger", "2050_nodr"], 1, "TWh")
    prim50 = gen["2050_nodr"].drop(storage_out, errors="ignore").sum()
    add("  as share of primary generation", 100 * sto.at["battery charger", "2050_nodr"] / prim50, 1, "%")
    add("Electrolysis (electric input)", c.at["H2 Electrolysis", "2050"], 1, "GW")
    add("Fuel cell, H2 input", c.at["H2 Fuel Cell", "2050"], 1, "GW")
    add("Fuel cell, electric output", c.at["H2 Fuel Cell", "2050"] * FUEL_CELL_EFF, 1, "GW")
    add("Fuel cell electric / electrolysis", c.at["H2 Fuel Cell", "2050"] * FUEL_CELL_EFF / c.at["H2 Electrolysis", "2050"], 2, "")
    add("Hydrogen storage", c.at["H2", "2050"] / 1e3, 1, "TWh")
    add("H2 hours at full fuel cell output (storage / fuel cell H2 input)", c.at["H2", "2050"] / c.at["H2 Fuel Cell", "2050"], 0, "h")
    add("  in weeks", c.at["H2", "2050"] / c.at["H2 Fuel Cell", "2050"] / 168, 1, "")
    add("Electricity to electrolysis, without DR", sto.at["H2 Electrolysis", "2050_nodr"], 1, "TWh")
    add("Electricity from fuel cells, without DR", gen.at["H2 Fuel Cell", "2050_nodr"], 1, "TWh")
    fossil = ["CCGT", "OCGT", "coal", "lignite", "oil"]
    add("Fossil capacity left in 2050", c.loc[fossil, "2050"].sum(), 1, "GW")

    out.append("--- transmission (2025 = start of the expansion)")
    for t in ["AC lines", "DC links"]:
        a, b = tr.at[("2050", t), "start_TWkm"], tr.at[("2050", t), "opt_TWkm"]
        add(f"{t} 2025 -> 2050", a, 2, "TW km"); add(f"  2050", b, 2, "TW km")
        add(f"  increase", 100 * (b / a - 1), 1, "%")
    a = tr.xs("2050").start_TWkm.sum(); b = tr.xs("2050").opt_TWkm.sum()
    add("Total 2025", a, 1, "TW km"); add("Total 2050", b, 1, "TW km")
    add("Total increase", 100 * (b / a - 1), 1, "%")

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    (TABLE_DIR / "8_2_1_text_numbers.txt").write_text("\n".join(out) + "\n")
    return out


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
    # bottom = share of demand. Full country names (plot_style.COUNTRY_NAMES,
    # the same as in Emilie's figures) are shown under the lower panel.
    # Countries without DR data in both years are left out (they are still in the table).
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
    ps.save_fig(fig, "8_2_2_dr_per_country", png=True)

    country_table(tab)
    return tab


def country_table(tab):
    """Per-country table for 8.2.2: shifted energy (GWh), share of demand (%) and
    value per shifted MWh (EUR/MWh), 2025 base and 2050. Same 28 countries as
    Emilie's tab:dr_per_country (AL, BA, ME, MK, RS and XK have demand but no DR
    data in either year, so they are left out). Sorted like the figure (2050 GWh).

    Value per shifted MWh = sum_t price_t * (L_down_t - L_up_t) / sum_t L_down_t
    per DR set, summed per country (dr_by_country.csv from extract_2050_results.py,
    same method as Emilie's dr_value_per_mwh.py, and the 2025 column is identical
    to her Value column). Written by hand (threeparttable, [H]) like the key
    results table, since save_table cannot make grouped headers or footnotes."""
    val = pd.read_csv(DATA / "dr_by_country.csv").pivot(
        index="country", columns="run", values="value_per_MWh")
    shifted = pd.read_csv(DATA / "dr_by_country.csv").pivot(
        index="country", columns="run", values="shifted_MWh")
    t = tab.dropna(how="all")
    # cross-check: shifted energy per country is the same in both extractions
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
    (TABLE_DIR / "8_2_2_dr_per_country.tex").write_text(tex)


def key_results():
    """tab:key_results_2050 in 8.2.2: main results 2025 vs 2050, with the same rows
    and definitions as Karoline's tab:weather_results in 8.1.7, so that DR value is
    measured in the same way as in 8.1. One extra row: change in battery charging
    with DR (2050 only). The 2025 column equals the 2013 column there.

    Daily price spread = mean over the days of the year of (highest - lowest)
    European price that day, without DR. The European price is the load-weighted
    average of the nodal prices (price_eu_hourly.csv). This reproduces 25.5 EUR/MWh
    for 2025 (asserted below)."""
    print("8.2.2 key results table")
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

    # cross-checks against Emilie's extraction and Karoline's table (2013 column)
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
    (TABLE_DIR / "8_2_2_key_results.tex").write_text(tex)
    return v


def prices_2050():
    """European price in 2025 and 2050, with and without DR (figure and table for 8.2.2).

    The European price is the load-weighted average of the nodal prices in each
    hour (price_eu_hourly.csv from extract_2050_results.py, function prices()).
    The 2025 columns give the same mean and standard deviation as the EU row in
    Emilie's tab:price_stats (73.4 / 73.4 and 14.3 / 13.8), which is asserted below.

    Figure: left = 2050 over the full price range; right = all four curves with
    the y-axis cut at 150 EUR/MWh, so the normal hours can be compared with 2025.
    Table: mean and standard deviation, the same measures as tab:price_stats in
    8.1.5, so that no new metrics are introduced in 8.2."""
    print("8.2.2 prices 2025 vs 2050")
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
    ps.save_fig(fig, "8_2_2_price_duration", png=True)

    cols = ["2025_nodr", "2025_dr", "2050_nodr", "2050_dr"]

    def r(x):
        return f"{x:,.1f}".replace(",", "\\,")

    # same columns as Emilie's tab:price_stats in 8.1.5, one row per year (EU)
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
    (TABLE_DIR / "8_2_2_price_stats.tex").write_text(tex)

    # numbers used in the 8.2.2 text
    hi = p.index[p["2050_nodr"] > 200]
    print("  hours > 200 EUR/MWh (2050 without DR) per month:",
          pd.Series(hi.month).value_counts().sort_index().to_dict())
    hi = p.index[p["2050_nodr"] > 1000]
    print("  hours > 1000 EUR/MWh (2050 without DR) per month:",
          pd.Series(hi.month).value_counts().sort_index().to_dict())
    print("  highest hour 2050 without DR:", p["2050_nodr"].idxmax())
    return p[cols].describe()


if __name__ == "__main__":
    ps.apply_style()
    caps, gen = capacity_and_generation()
    print(caps.round(1)); print(gen.round(1))
    capacity_table()
    print("\n".join(text_numbers_8_2_1()))
    print(dr_per_group().round(2))
    for k, p in dr_daily_profile().items():
        print(k, "max/min GW:", p.max().round(2).to_dict(), p.min().round(2).to_dict())
    print(dr_per_country().round(2).head(10))
    for y, vals in key_results().items():
        print(y, vals)
    print(prices_2050().round(1))
