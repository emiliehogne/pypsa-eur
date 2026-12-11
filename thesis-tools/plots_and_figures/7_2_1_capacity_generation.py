#!/usr/bin/env python
"""Figure and tables for Section 7.2.1: capacity and generation in 2025 and 2050."""

import numpy as np
import pandas as pd
from _common import TOOLS, ps

DATA = TOOLS / "data" / "2050"
TABLE_DIR = ps.TABLE_DIR
FUEL_CELL_EFF = 0.5
BATTERY_DISCHARGER_EFF = 0.96 ** 0.5
YEARS = {"2025": "2025", "2050": "2050"}


def capacity_and_generation():
    print("7.2.1 capacity and generation mix")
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
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncols=4)
    ps.save_fig(fig, "7_2_1_capacity_generation", png=True)
    return caps, gen


def capacity_table():
    print("7.2.1 capacity and energy table")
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
    (TABLE_DIR / "7_2_1_capacity.tex").write_text(tex)


def text_numbers():
    print("7.2.1 numbers in the text")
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
    (TABLE_DIR / "7_2_1_text_numbers.txt").write_text("\n".join(out) + "\n")
    return out


def main():
    caps, gen = capacity_and_generation()
    print(caps.round(1)); print(gen.round(1))
    capacity_table()
    print("\n".join(text_numbers()))


if __name__ == "__main__":
    ps.apply_style()
    main()
