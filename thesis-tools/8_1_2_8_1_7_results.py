#!/usr/bin/env python
"""Numbers for the results table (Section 8.1.2) and the sensitivity figures (Section 8.1.7).

Reads the solved networks of the nine participation x shift-time cases and the
weather-year runs, with their no-DR references, from Emilie's and Solveig's result
folders on Solstorm. It only reads there; all output goes to --out (default
~/sens_817), so nothing is written in the shared folders. Run from the repository root.

Reading the networks (first time, or with --fresh) needs Solstorm, on a compute node:

    cd /storage/users/karoltor/pypsa-eur
    pixi run python thesis-tools/8_1_2_8_1_7_results.py --fresh

What is read from the networks is cached in <out>/cache_817.pkl. Redrawing the figures
only needs the cache, so it can run on the Mac (pypsa is not needed then). Copy the
cache into the --out folder first:

    python thesis-tools/8_1_2_8_1_7_results.py --out ~/Downloads/sens_817

Writes, in --out:
    numbers_817.csv                         every number, one per row, with its source
    figures/8_1_7_saving_heatmap.pdf/.png   cost saving for the 3x3 grid (fig:heatmap)
    figures/8_1_7_monthly_shifted.pdf/.png  shifted energy per day in each month for
                                            the three weather years (fig:monthly_shifted)
    cache_817.pkl                           what was read from the networks

Definitions (also written in the 'source' column):
    system cost = from thesis-tools/dr_results.csv where the run is logged there,
                  otherwise n.statistics.opex() of the network
    saving      = system cost of the no-DR run with the same weather year minus that
                  of the DR run
    shifted     = sum over the year of p0 of the DR 'down' links (load decrease)
    available   = sum over the year of p_nom * p_max_pu of the DR 'down' links.
                  This is the hourly cap only; shift-time and recovery constraints
                  limit the use further.
    overlap     = as dr_overlap_pct in thesis-tools/log_dr_results.py
    curtailment = p_max_pu * p_nom_opt - p, clipped at 0, for onwind, offwind*, solar*
    price spread = demand-weighted European price per hour (AC buses with load),
                  daily max - min, averaged over all days of the year. No-DR runs only.
"""

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import pandas as pd

EMILIE = Path("/home/emililho/pypsa-eur-thesis")
SOLVEIG = Path("/mnt/beegfs/users/solvaarm/pypsa-eur")
_out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "~/sens_817"
OUT = Path(_out).expanduser()
FIG = OUT / "figures"
DR_LOG = [EMILIE / "thesis-tools/dr_results.csv", Path("thesis-tools/dr_results.csv")]

sys.path.append(str(Path(__file__).parent))
import plot_style as ps  # noqa: E402

PART = ["plow", "pmid", "phigh"]
SHIFT = ["slow", "smid", "shigh"]
NAMES_P = {"plow": "Achievable", "pmid": "Middle", "phigh": "Theoretical"}
NAMES_S = {"slow": "Low", "smid": "Base", "shigh": "High"}
GRID = {f"w13-{p}-{s}": EMILIE / f"results/EU150_w13_{p}_{s}_g_dr" for p in PART for s in SHIFT}
RUNS = {
    **GRID,
    "w13-nodr": EMILIE / "results/EU150_w13_base_nodr",
    "w10-plow-smid": SOLVEIG / "results/EU150_w10_plow_smid_g_dr",
    "w10-nodr": SOLVEIG / "results/EU150_w10_base_nodr",
    "w20-plow-smid": SOLVEIG / "results/EU150_w20_plow_smid_g_dr",
    "w20-nodr": SOLVEIG / "results/EU150_w20_base_nodr",
}
WEATHER = {"w10": 2010, "w13": 2013, "w20": 2020}
RENEWABLE = ("onwind", "offwind", "solar")
DAYS = {m: pd.Timestamp(2013, m, 1).days_in_month for m in range(1, 13)}  # 365-day year

rows = []


def rec(case, metric, value, unit, source, group=""):
    rows.append({"case": case, "group": group, "metric": metric,
                 "value": value, "unit": unit, "source": source})


def per_day(monthly):
    """Monthly total [TWh] -> average per day [GWh/day]. All networks have 8760 h (no 29 Feb)."""
    return monthly * 1000 / pd.Series(DAYS).reindex(monthly.index)


def read_dr_log():
    for p in DR_LOG:
        if p.exists():
            df = pd.read_csv(p)
            print(f"dr_results.csv: {p} ({len(df)} rows)")
            return df, p
    print("dr_results.csv: not found, everything is computed from the networks")
    return None, None


def from_log(log, path, run):
    """Last logged row for this run in dr_results.csv, or None."""
    if log is None:
        return None
    hit = log[log.run_name == run]
    if hit.empty:
        return None
    r = hit.iloc[-1].copy()
    r["_src"] = f"{path} row run_name={run} (logged_at {r.get('logged_at', '?')})"
    return r


def analyse(case, folder, log, log_path):
    """Read one solved network and return what is needed from it."""
    fn = folder / "networks/solved_2025.nc"
    run = folder.name
    if not fn.exists():
        print(f"--- {case}: MISSING {fn}")
        rec(case, "network_found", 0, "-", f"{fn} does not exist")
        return None
    print(f"--- {case}: {fn}")
    import pypsa  # only needed when reading networks, not when redrawing from the cache

    n = pypsa.Network(fn)
    w = n.snapshot_weightings.generators
    out = {"run": run}
    nc = f"{fn}"

    out["hours"] = len(n.snapshots)
    out["leap_day"] = bool(((n.snapshots.month == 2) & (n.snapshots.day == 29)).any())

    # System cost, CO2 and load shedding from the network
    out["opex_net"] = n.statistics.opex().sum() / 1e6
    gens = n.generators[n.generators.carrier != "load"]
    p_gen = n.generators_t.p.reindex(columns=gens.index, fill_value=0)
    co2 = p_gen.mul(w, axis=0).sum() / gens.efficiency * gens.carrier.map(n.carriers.co2_emissions).fillna(0)
    out["co2_net"] = co2.sum() / 1e6
    shed = n.generators.index[n.generators.carrier == "load"]
    out["shedding"] = n.generators_t.p.reindex(columns=shed, fill_value=0).mul(w, axis=0).sum().sum() / 1e6

    # The same numbers from dr_results.csv, if the run is logged there
    out["log"] = from_log(log, log_path, run)

    # Curtailment of wind and solar
    var = gens.index[gens.carrier.str.startswith(RENEWABLE)]
    pmax = n.get_switchable_as_dense("Generator", "p_max_pu")[var]
    avail = pmax.mul(gens.p_nom_opt[var], axis=1)
    curt = (avail - p_gen[var]).clip(lower=0).mul(w, axis=0).sum()
    kind = gens.carrier[var].map(lambda c: "wind" if "wind" in c else "solar")
    out["curt"] = (curt.groupby(kind).sum() / 1e6).to_dict()
    out["curt_total"] = curt.sum() / 1e6

    # DR
    dr = n.links[n.links.carrier.str.startswith("DR ")]
    down = dr[dr.carrier.str.endswith(" down")]
    out["dr"] = len(down) > 0
    if len(down):
        group = down.carrier.str[len("DR "):-len(" down")]
        p_down = n.links_t.p0[down.index]
        shifted = p_down.mul(w, axis=0).sum()
        cap = n.get_switchable_as_dense("Link", "p_max_pu")[down.index].mul(down.p_nom, axis=1)
        available = cap.mul(w, axis=0).sum()
        out["shifted"] = shifted.sum() / 1e6
        out["available"] = available.sum() / 1e6
        out["shifted_g"] = (shifted.groupby(group).sum() / 1e6).to_dict()
        out["available_g"] = (available.groupby(group).sum() / 1e6).to_dict()
        out["monthly"] = (p_down.mul(w, axis=0).sum(axis=1).groupby(n.snapshots.month).sum() / 1e6)

        # Overlap of up and down in the same hour, as dr_overlap_pct in log_dr_results.py
        up_cols = n.links.index[n.links.index.str.contains(" DR ") & n.links.index.str.endswith(" up")]
        down_cols = up_cols.str.replace(r" up$", " down", regex=True)
        down_cols = down_cols[down_cols.isin(n.links.index)]
        up = n.links_t.p0[up_cols].mul(w, axis=0)
        dn = n.links_t.p0[down_cols].mul(w, axis=0)
        dn.columns = dn.columns.str.replace(r" down$", " up", regex=True)
        overlap = up.clip(upper=dn.reindex(columns=up.columns, fill_value=0)).clip(lower=0)
        out["overlap_net"] = 100 * overlap.values.sum() / up.values.sum() if up.values.sum() else float("nan")

    # Daily price spread of the demand-weighted European price (no-DR runs only)
    if not out["dr"]:
        load = n.loads_t.p_set.T.groupby(n.loads.bus).sum().T
        load = load.loc[:, load.columns.isin(n.buses.index[n.buses.carrier == "AC"])]
        price = n.buses_t.marginal_price[load.columns]
        eu = (price * load).sum(axis=1) / load.sum(axis=1)
        daily = eu.resample("D").max() - eu.resample("D").min()
        out["spread"] = daily.mean()
        out["spread_days"] = len(daily)

    out["nc"] = nc
    del n
    return out


def numbers(res):
    """Record every number, with its source, in rows."""
    # System cost and CO2 for every run first, so the no-DR references are ready
    # before any saving is computed
    for case, r in res.items():
        if r is None:
            continue
        nc, lr = r["nc"], r["log"]
        if lr is not None and pd.notna(lr.get("opex_MEUR")):
            r["opex"], r["src_c"] = lr["opex_MEUR"], f"{lr['_src']}, column opex_MEUR"
            r["co2"], r["src_co2"] = lr["co2_Mt"], f"{lr['_src']}, column co2_Mt"
        else:
            r["opex"], r["src_c"] = r["opex_net"], f"{nc}: n.statistics.opex().sum()/1e6 (run not in dr_results.csv)"
            r["co2"], r["src_co2"] = r["co2_net"], f"{nc}: sum(p*w / efficiency * co2_emissions)/1e6 (run not in dr_results.csv)"

    for case, r in res.items():
        if r is None:
            continue
        w = case.split("-")[0]
        nc, lr = r["nc"], r["log"]

        rec(case, "system_cost", r["opex"], "MEUR", r["src_c"])
        rec(case, "system_cost_check_network", r["opex_net"], "MEUR", f"{nc}: n.statistics.opex().sum()/1e6")
        rec(case, "co2", r["co2"], "Mt", r["src_co2"])
        rec(case, "hours", r["hours"], "h", f"{nc}: len(n.snapshots)")
        rec(case, "leap_day_present", int(r["leap_day"]), "0/1", f"{nc}: any snapshot on 29 Feb")
        rec(case, "load_shedding", r["shedding"], "TWh", f"{nc}: generators with carrier 'load', sum(p*w)/1e6")
        if lr is not None and pd.notna(lr.get("load_shedding_TWh")):
            rec(case, "load_shedding_check_log", lr["load_shedding_TWh"], "TWh", f"{lr['_src']}, column load_shedding_TWh")
        for k, v in r["curt"].items():
            rec(case, f"curtailment_{k}", v, "TWh", f"{nc}: sum(clip(p_max_pu*p_nom_opt - p, 0)*w)/1e6, carriers onwind/offwind*/solar*")
        rec(case, "curtailment_total", r["curt_total"], "TWh", f"{nc}: as above, wind + solar")
        if "spread" in r:
            rec(case, "eu_daily_price_spread_mean", r["spread"], "EUR/MWh",
                f"{nc}: eu = sum(marginal_price*p_set)/sum(p_set) over AC buses with load, per hour; "
                f"mean over {r['spread_days']} days of (daily max - daily min)")

        if not r["dr"]:
            continue
        ref = res.get(f"{w}-nodr")
        rec(case, "shifted", r["shifted"], "TWh", f"{nc}: sum of p0*w of DR '... down' links /1e6 (load decrease)")
        if lr is not None and pd.notna(lr.get("dr_shifted_TWh")):
            rec(case, "shifted_check_log_up", lr["dr_shifted_TWh"], "TWh",
                f"{lr['_src']}, column dr_shifted_TWh (load INCREASE, up links)")
        if lr is not None and pd.notna(lr.get("dr_overlap_pct")):
            rec(case, "dr_overlap_pct", lr["dr_overlap_pct"], "%", f"{lr['_src']}, column dr_overlap_pct")
        rec(case, "dr_overlap_pct_network", r["overlap_net"], "%", f"{nc}: as dr_overlap_pct in log_dr_results.py")

        if ref is not None:
            saving = ref["opex"] - r["opex"]
            calc = f"system_cost({w}-nodr) - system_cost({case}) = {ref['opex']:.3f} - {r['opex']:.3f}"
            rec(case, "saving", saving, "MEUR", calc)
            rec(case, "saving_pct", 100 * saving / ref["opex"], "%", f"100 * saving / system_cost({w}-nodr)")
            rec(case, "saving_per_shifted_MWh", saving / r["shifted"], "EUR/MWh", "saving [MEUR] / shifted [TWh]")
            rec(case, "co2_change", r["co2"] - ref["co2"], "Mt", f"co2({case}) - co2({w}-nodr)")
            for k in r["curt"]:
                rec(case, f"curtailment_{k}_change", r["curt"][k] - ref["curt"].get(k, 0), "TWh",
                    f"curtailment_{k}({case}) - curtailment_{k}({w}-nodr)")
            rec(case, "curtailment_total_change", r["curt_total"] - ref["curt_total"], "TWh",
                f"curtailment_total({case}) - curtailment_total({w}-nodr)")
        else:
            rec(case, "saving", float("nan"), "MEUR", f"cannot compute: {w}-nodr missing")

        cap_note = " (hourly cap only, ignores shift-time and recovery constraints)"
        rec(case, "available", r["available"], "TWh", f"{nc}: sum of p_nom*p_max_pu*w of DR down links /1e6{cap_note}")
        rec(case, "utilisation", 100 * r["shifted"] / r["available"], "%", "100 * shifted / available")
        for g in sorted(r["available_g"]):
            sh, av = r["shifted_g"].get(g, 0.0), r["available_g"][g]
            rec(case, "shifted", sh, "TWh", f"{nc}: DR down links with carrier 'DR {g} down'", group=g)
            rec(case, "available", av, "TWh", f"{nc}: DR down links with carrier 'DR {g} down'{cap_note}", group=g)
            rec(case, "utilisation", 100 * sh / av if av else float("nan"), "%", "100 * shifted / available", group=g)
        if case in ("w10-plow-smid", "w13-plow-smid", "w20-plow-smid"):
            for m, v in r["monthly"].items():
                rec(case, f"shifted_month_{m:02d}", v, "TWh",
                    f"{nc}: sum of p0*w of DR down links in month {m} /1e6")
            for m, v in per_day(r["monthly"]).items():
                rec(case, f"shifted_per_day_month_{m:02d}", v, "GWh/day",
                    f"shifted_month_{m:02d} * 1000 / {DAYS[m]} days (no network has 29 Feb, see leap_day_present)")


def monthly_figure(res):
    """Average shifted energy per day in each month, one line per weather year."""
    fig, ax = ps.new_fig("full")
    for (w, year), c in zip(WEATHER.items(), ps.sequential(3)):
        r = res.get(f"{w}-plow-smid")
        if r is None or "monthly" not in r:
            print(f"monthly figure: {w} missing")
            continue
        m = per_day(r["monthly"])
        ax.plot(m.index, m.values, color=c, marker="o", markersize=3, label=str(year))
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_ylabel("Shifted energy per day [GWh/day]")
    ax.set_ylim(bottom=0)
    ax.legend(title="Weather year", loc="upper left", bbox_to_anchor=(1.02, 1))
    save(fig, "8_1_7_monthly_shifted")


def heatmap_figure(res):
    """Cost saving [M€] for the 3x3 grid. x = shift time, y = participation."""
    ref = res.get("w13-nodr")
    grid = pd.DataFrame(index=PART, columns=SHIFT, dtype=float)
    pct = grid.copy()
    for p in PART:
        for sft in SHIFT:
            r = res.get(f"w13-{p}-{sft}")
            if r is None or ref is None:
                print(f"heatmap: w13-{p}-{sft} missing")
                continue
            grid.loc[p, sft] = ref["opex"] - r["opex"]
            pct.loc[p, sft] = 100 * grid.loc[p, sft] / ref["opex"]
    # Only the darker part of the plot_style blues, so white text is readable in every cell
    cmap = mcolors.LinearSegmentedColormap.from_list("ps_seq", ps.sequential(9)[3:])
    fig, ax = plt.subplots(figsize=(ps.TEXTWIDTH_IN * 0.62, ps.TEXTWIDTH_IN * 0.45))
    im = ax.imshow(grid.values, cmap=cmap, origin="lower", aspect="auto", vmin=0)
    light_text = mpl.rcParams["figure.facecolor"]  # background colour of the style
    for i, p in enumerate(PART):
        for j, sft in enumerate(SHIFT):
            v = grid.loc[p, sft]
            ax.text(j, i, f"{v:,.0f} M€\n({pct.loc[p, sft]:.2f} %)", ha="center", va="center",
                    fontsize=8, color=light_text)
    ax.set_xticks(range(len(SHIFT)))
    ax.set_xticklabels([NAMES_S[s_] for s_ in SHIFT])
    ax.set_yticks(range(len(PART)))
    ax.set_yticklabels([NAMES_P[p] for p in PART])
    ax.set_xlabel("Shift time")
    ax.set_ylabel("Participation")
    ax.grid(False)
    ax.tick_params(colors=ps.TEXT)  # labels outside the grid in dark text
    for spine in ax.spines.values():
        spine.set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=0.03)
    cb.set_label("Cost saving [M€]")
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=ps.TEXT)
    save(fig, "8_1_7_saving_heatmap")


def save(fig, name):
    """Like ps.save_fig, but into --out/figures instead of the repository."""
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"saved: {FIG / name}.pdf")


def main():
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    log, log_path = read_dr_log()
    cache = OUT / "cache_817.pkl"
    if cache.exists() and "--fresh" not in sys.argv:
        res = pd.read_pickle(cache)
        print(f"using {cache} (add --fresh to read the networks again)")
    else:
        res = {c: analyse(c, f, log, log_path) for c, f in RUNS.items()}
        pd.to_pickle(res, cache)

    numbers(res)
    ps.apply_style()
    monthly_figure(res)
    heatmap_figure(res)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "numbers_817.csv", index=False)
    print(f"\nsaved: {OUT / 'numbers_817.csv'} ({len(df)} numbers)")
    show = df[df.group == ""].pivot_table(index="case", columns="metric", values="value", aggfunc="first")
    pd.set_option("display.width", 250, "display.max_columns", 60)
    print(show.T.round(3).to_string())


if __name__ == "__main__":
    main()
