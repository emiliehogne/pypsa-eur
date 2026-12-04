#!/usr/bin/env python
"""
8.1.1: sjekk at alle EU150-kjøringene er ferdige, og at løsningene er i orden.
Leser bare, endrer ingenting i results/.

Kjøres på Solstorm, på en compute-node, fra repo-mappen:

    pixi run python thesis-tools/check_runs.py --results /home/emililho/pypsa-eur-thesis/results

Værårene (w10, w20) ligger hos Solveig, så gi begge mappene:

    pixi run python thesis-tools/check_runs.py --results \
        /home/emililho/pypsa-eur-thesis/results /mnt/beegfs/users/solvaarm/pypsa-eur/results

For hver mappe EU150_w* under results (2050-kjøringene hoppes over):
    - ferdig?           finnes networks/solved_2025.nc
    - timer             antall timer (sjekker skuddårsdagen i 2020)
    - solver            BarConvTol, BarHomogeneous, NumericFocus, crossover fra configen
                        som ligger lagret i nettverket (n.meta)
    - load shedding     sum [TWh] og største time [MW]
    - DR-balanse        største |opp - ned| over året for én node og gruppe [MWh],
                        og største fyllingsnivå i DR-lageret på slutten av året
    - systemkostnad     n.statistics.opex() [M€], samme som extract_results.py
    - flyttet energi    sum av DR ned [TWh]
    - CO2               [Mt]

Sparing regnes mot no-DR-kjøringen med samme værår (EU150_<w>_base_nodr).
Skriver thesis-tools/data/run_checks.csv og skriver ut en oversikt.
"""

import argparse
import re
from pathlib import Path

import pandas as pd
import pypsa

OUT = Path("thesis-tools/data/run_checks.csv")
SOLVER_KEYS = ["BarConvTol", "BarHomogeneous", "NumericFocus", "crossover"]


def case_name(run: str) -> str:
    """EU150_w13_plow_smid_g_c12.4_dr -> w13-plow-smid-12.4, EU150_w13_base_nodr -> w13-nodr."""
    parts = run.split("_")[1:]
    if parts[-1] == "nodr":
        return f"{parts[0]}-nodr"
    keep = [p for p in parts if p not in ("g", "dr")]
    return "-".join(p[1:] if re.fullmatch(r"c[\d.]+", p) else p for p in keep)


def solver_settings(n) -> dict:
    try:
        solving = n.meta["solving"]
        opts = solving["solver_options"][solving["solver"]["options"]]
        return {k: opts.get(k) for k in SOLVER_KEYS}
    except (KeyError, TypeError):
        return {k: "?" for k in SOLVER_KEYS}


def check(run: str, fn: Path) -> dict:
    print(f"--- {run}")
    n = pypsa.Network(fn)
    w = n.snapshot_weightings.generators
    row = {"run": run, "case": case_name(run), "done": True, "hours": len(n.snapshots),
           "first": n.snapshots[0].date(), "last": n.snapshots[-1].date()}
    row.update(solver_settings(n))

    # Load shedding (generatorer med carrier "load", sign = 1, altså MW)
    shed = n.generators.index[n.generators.carrier == "load"]
    p_shed = n.generators_t.p.reindex(columns=shed, fill_value=0)
    row["shedding_TWh"] = p_shed.mul(w, axis=0).sum().sum() / 1e6
    row["shedding_max_MW"] = p_shed.max().max() if len(shed) else 0.0

    # DR: opp-link node -> DR-buss, ned-link DR-buss -> node, lager på DR-bussen
    dr = n.links[n.links.carrier.str.startswith("DR ")]
    up = dr[dr.carrier.str.endswith(" up")]
    down = dr[dr.carrier.str.endswith(" down")]
    row["dr"] = len(down) > 0
    shifted = 0.0
    if len(down):
        e_up = n.links_t.p0[up.index].mul(w, axis=0).sum().groupby(up.bus1).sum()
        e_down = n.links_t.p0[down.index].mul(w, axis=0).sum().groupby(down.bus0).sum()
        row["dr_imbalance_max_MWh"] = (e_up - e_down.reindex(e_up.index, fill_value=0)).abs().max()
        stores = n.stores.index[n.stores.carrier.str.startswith("DR ")]
        row["dr_store_end_max_MWh"] = n.stores_t.e[stores].iloc[-1].abs().max() if len(stores) else 0.0
        shifted = e_down.sum()
    row["shifted_TWh"] = shifted / 1e6

    row["opex_MEUR"] = n.statistics.opex().sum() / 1e6
    row["objective_MEUR"] = n.objective / 1e6 if n.objective is not None else float("nan")
    gens = n.generators[n.generators.carrier != "load"]
    energy = n.generators_t.p.reindex(columns=gens.index, fill_value=0).mul(w, axis=0).sum()
    co2 = energy / gens.efficiency * gens.carrier.map(n.carriers.co2_emissions).fillna(0)
    row["co2_Mt"] = co2.sum() / 1e6
    del n
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="+", default=["results"])
    a = ap.parse_args()

    rows, seen = [], set()
    for res in map(Path, a.results):
        for d in sorted(res.glob("EU150_w*")):  # bare 2025-kjøringene, ikke EU150_2050_*
            if d.name in seen:
                print(f"--- {d.name}: finnes i flere mapper, bruker den første")
                continue
            seen.add(d.name)
            fn = d / "networks" / "solved_2025.nc"
            if fn.exists():
                rows.append(check(d.name, fn))
            else:
                print(f"--- {d.name}: IKKE FERDIG (ingen solved_2025.nc i {d})")
                rows.append({"run": d.name, "case": case_name(d.name), "done": False})
    df = pd.DataFrame(rows).set_index("run")

    # Sparing mot no-DR med samme værår
    for run in df.index[df.get("dr", pd.Series(False, index=df.index)).fillna(False).astype(bool)]:
        ref = f"EU150_{run.split('_')[1]}_base_nodr"
        if ref in df.index and df.at[ref, "done"]:
            saving = df.at[ref, "opex_MEUR"] - df.at[run, "opex_MEUR"]
            df.at[run, "saving_MEUR"] = saving
            df.at[run, "saving_pct"] = 100 * saving / df.at[ref, "opex_MEUR"]
            df.at[run, "saving_per_MWh"] = saving / df.at[run, "shifted_TWh"]  # M€/TWh = €/MWh
            df.at[run, "co2_change_Mt"] = df.at[run, "co2_Mt"] - df.at[ref, "co2_Mt"]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(OUT)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print("\nFerdige:", int(df.done.sum()), "av", len(df))
    print(df.drop(columns=["first", "last"], errors="ignore").round(3).to_string())
    print(f"\nlagret: {OUT}")


if __name__ == "__main__":
    main()
