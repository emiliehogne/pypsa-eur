#!/usr/bin/env python
"""
Numbers and figures for 8.1.7 (sensitivity cases). No interpretation.

Read-only in Emilie's and Solveig's folders. All output goes to --out
(default ~/sens_817/). Always run from the repo root (plot_style.py is only
imported, never changed).

Reading the networks (first time, or with --fresh) needs Solstorm, on a compute node:

    cd /storage/users/karoltor/pypsa-eur
    pixi run python thesis-tools/sens_817.py --fresh

Redrawing the figures only needs the cache, so it can run on the Mac (pypsa is
not needed then). Copy ~/sens_817/cache_817.pkl from Solstorm into the --out folder:

    python thesis-tools/sens_817.py --out ~/Downloads/sens_817

Writes (paths below are relative to --out)
    ~/sens_817/numbers_817.csv        every number, one per row, with its source
    ~/sens_817/figures/8_1_7_saving_vs_shifted.pdf (+ .png)
    ~/sens_817/figures/8_1_7_monthly_shifted.pdf   (+ .png), average GWh per day in each month
    ~/sens_817/figures/8_1_7_shifted_by_appliance.pdf (+ .png), shifted TWh per appliance group
    ~/sens_817/figures/8_1_7_value_per_mwh.pdf      (+ .png), saving per shifted MWh
    ~/sens_817/figures/8_1_7_saving_heatmap.pdf     (+ .png), 3x3 heatmap of the saving
    ~/sens_817/cache_817.pkl          what was read from the networks, reused on rerun

Definitions (also written in the 'source' column):
    shifted     = sum over the year of p0 of the DR 'down' links (load decrease)
    available   = sum over the year of p_nom * p_max_pu of the DR 'down' links.
                  This is the hourly cap only; shift-time and recovery
                  constraints limit the use further.
    overlap     = formula from thesis-tools/log_dr_results.py (dr_overlap_pct)
    curtailment = p_max_pu * p_nom_opt - p, clipped at 0, for onwind, offwind*, solar*
    price B5    = demand-weighted European price per hour (AC buses with load),
                  daily max - min, mean over all days of the year. No-DR runs only.
"""

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import pandas as pd

EMILIE = Path("/home/emililho/pypsa-eur-thesis")
SOLVEIG = Path("/mnt/beegfs/users/solvaarm/pypsa-eur")
_out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "~/sens_817"
OUT = Path(_out).expanduser()
FIG = OUT / "figures"
DR_LOG = [EMILIE / "thesis-tools/dr_results.csv", Path("thesis-tools/dr_results.csv")]

sys.path.append("thesis-tools")
import plot_style as ps  # noqa: E402  (only imported, not changed)

PART = ["plow", "pmid", "phigh"]
SHIFT = ["slow", "smid", "shigh"]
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

rows = []


def rec(section, case, metric, value, unit, source, group=""):
    rows.append({"section": section, "case": case, "group": group, "metric": metric,
                 "value": value, "unit": unit, "source": source})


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
    fn = folder / "networks/solved_2025.nc"
    run = folder.name
    if not fn.exists():
        print(f"--- {case}: MISSING {fn}")
        rec("-", case, "network_found", 0, "-", f"{fn} does not exist")
        return None
    print(f"--- {case}: {fn}")
    import pypsa  # only needed when reading networks, not when redrawing from the cache

    n = pypsa.Network(fn)
    w = n.snapshot_weightings.generators
    out = {"run": run}
    nc = f"{fn}"

    # Size of the network in time
    out["hours"] = len(n.snapshots)
    out["leap_day"] = bool(((n.snapshots.month == 2) & (n.snapshots.day == 29)).any())

    # Cost, CO2, load shedding from the network
    out["opex_net"] = n.statistics.opex().sum() / 1e6
    gens = n.generators[n.generators.carrier != "load"]
    p_gen = n.generators_t.p.reindex(columns=gens.index, fill_value=0)
    co2 = p_gen.mul(w, axis=0).sum() / gens.efficiency * gens.carrier.map(n.carriers.co2_emissions).fillna(0)
    out["co2_net"] = co2.sum() / 1e6
    shed = n.generators.index[n.generators.carrier == "load"]
    out["shedding"] = n.generators_t.p.reindex(columns=shed, fill_value=0).mul(w, axis=0).sum().sum() / 1e6

    # Same numbers from dr_results.csv, if logged
    lr = from_log(log, log_path, run)
    out["log"] = lr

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

        # Overlap, exactly as in log_dr_results.py
        up_cols = n.links.index[n.links.index.str.contains(" DR ") & n.links.index.str.endswith(" up")]
        down_cols = up_cols.str.replace(r" up$", " down", regex=True)
        down_cols = down_cols[down_cols.isin(n.links.index)]
        up = n.links_t.p0[up_cols].mul(w, axis=0)
        dn = n.links_t.p0[down_cols].mul(w, axis=0)
        dn.columns = dn.columns.str.replace(r" down$", " up", regex=True)
        overlap = up.clip(upper=dn.reindex(columns=up.columns, fill_value=0)).clip(lower=0)
        out["overlap_net"] = 100 * overlap.values.sum() / up.values.sum() if up.values.sum() else float("nan")

    # B5: daily price spread of the demand-weighted European price (no-DR runs)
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


def main():
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    log, log_path = read_dr_log()
    cache = OUT / "cache_817.pkl"
    if cache.exists() and "--fresh" not in sys.argv:
        res = pd.read_pickle(cache)
        print(f"using {cache} (network results from the last run; add --fresh to reload the networks)")
    else:
        res = {c: analyse(c, f, log, log_path) for c, f in RUNS.items()}
        pd.to_pickle(res, cache)

    # First pass: system cost and CO2 for every run, so the no-DR references
    # are ready before any saving is computed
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
        # A = the 3x3 grid (2013), B = weather years; the 2013 base and no-DR runs are in both
        s = "A+B" if case in ("w13-plow-smid", "w13-nodr") else "A" if w == "w13" else "B"
        nc, lr = r["nc"], r["log"]

        # Cost and CO2: dr_results.csv where it has the run, else the network
        rec(s, case, "system_cost", r["opex"], "MEUR", r["src_c"])
        rec(s, case, "system_cost_check_network", r["opex_net"], "MEUR", f"{nc}: n.statistics.opex().sum()/1e6")
        rec(s, case, "co2", r["co2"], "Mt", r["src_co2"])
        rec(s, case, "hours", r["hours"], "h", f"{nc}: len(n.snapshots)")
        rec(s, case, "leap_day_present", int(r["leap_day"]), "0/1", f"{nc}: any snapshot on 29 Feb")
        rec(s, case, "load_shedding", r["shedding"], "TWh", f"{nc}: generators with carrier 'load', sum(p*w)/1e6")
        if lr is not None and pd.notna(lr.get("load_shedding_TWh")):
            rec(s, case, "load_shedding_check_log", lr["load_shedding_TWh"], "TWh", f"{lr['_src']}, column load_shedding_TWh")
        for k, v in r["curt"].items():
            rec(s, case, f"curtailment_{k}", v, "TWh", f"{nc}: sum(clip(p_max_pu*p_nom_opt - p, 0)*w)/1e6, carriers onwind/offwind*/solar*")
        rec(s, case, "curtailment_total", r["curt_total"], "TWh", f"{nc}: as above, wind + solar")
        if "spread" in r:
            rec(s, case, "eu_daily_price_spread_mean", r["spread"], "EUR/MWh",
                f"{nc}: eu = sum(marginal_price*p_set)/sum(p_set) over AC buses with load, per hour; "
                f"mean over {r['spread_days']} days of (daily max - daily min)")

        if not r["dr"]:
            continue
        ref = res.get(f"{w}-nodr")
        rec(s, case, "shifted", r["shifted"], "TWh", f"{nc}: sum of p0*w of DR '... down' links /1e6 (load decrease)")
        if lr is not None and pd.notna(lr.get("dr_shifted_TWh")):
            rec(s, case, "shifted_check_log_up", lr["dr_shifted_TWh"], "TWh",
                f"{lr['_src']}, column dr_shifted_TWh (load INCREASE, up links)")
        if lr is not None and pd.notna(lr.get("dr_overlap_pct")):
            rec(s, case, "dr_overlap_pct", lr["dr_overlap_pct"], "%", f"{lr['_src']}, column dr_overlap_pct")
        rec(s, case, "dr_overlap_pct_network", r["overlap_net"], "%", f"{nc}: formula from log_dr_results.py lines 117-128")

        if ref is not None:
            saving = ref["opex"] - r["opex"]
            calc = f"system_cost({w}-nodr) - system_cost({case}) = {ref['opex']:.3f} - {r['opex']:.3f}"
            rec(s, case, "saving", saving, "MEUR", calc)
            rec(s, case, "saving_pct", 100 * saving / ref["opex"], "%", f"100 * saving / system_cost({w}-nodr)")
            rec(s, case, "saving_per_shifted_MWh", saving / r["shifted"], "EUR/MWh", "saving [MEUR] / shifted [TWh]")
            rec(s, case, "co2_change", r["co2"] - ref["co2"], "Mt", f"co2({case}) - co2({w}-nodr)")
            for k in r["curt"]:
                rec(s, case, f"curtailment_{k}_change", r["curt"][k] - ref["curt"].get(k, 0), "TWh",
                    f"curtailment_{k}({case}) - curtailment_{k}({w}-nodr)")
            rec(s, case, "curtailment_total_change", r["curt_total"] - ref["curt_total"], "TWh",
                f"curtailment_total({case}) - curtailment_total({w}-nodr)")
        else:
            rec(s, case, "saving", float("nan"), "MEUR", f"cannot compute: {w}-nodr missing")

        cap_note = " (hourly cap only, ignores shift-time and recovery constraints)"
        rec(s, case, "available", r["available"], "TWh", f"{nc}: sum of p_nom*p_max_pu*w of DR down links /1e6{cap_note}")
        rec(s, case, "utilisation", 100 * r["shifted"] / r["available"], "%", "100 * shifted / available")
        for g in sorted(r["available_g"]):
            sh, av = r["shifted_g"].get(g, 0.0), r["available_g"][g]
            rec(s, case, "shifted", sh, "TWh", f"{nc}: DR down links with carrier 'DR {g} down'", group=g)
            rec(s, case, "available", av, "TWh", f"{nc}: DR down links with carrier 'DR {g} down'{cap_note}", group=g)
            rec(s, case, "utilisation", 100 * sh / av if av else float("nan"), "%", "100 * shifted / available", group=g)
        if case in ("w10-plow-smid", "w13-plow-smid", "w20-plow-smid"):
            for m, v in r["monthly"].items():
                rec("B", case, f"shifted_month_{m:02d}", v, "TWh",
                    f"{nc}: sum of p0*w of DR down links in month {m} /1e6")
            for m, v in per_day(r["monthly"]).items():
                rec("B", case, f"shifted_per_day_month_{m:02d}", v, "GWh/day",
                    f"shifted_month_{m:02d} * 1000 / {DAYS[m]} days (no network has 29 Feb, see leap_day_present)")

    figures(res)
    appliance_figure(res)
    value_figure(res)
    heatmap_figure(res)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "numbers_817.csv", index=False)
    print(f"\nsaved: {OUT / 'numbers_817.csv'} ({len(df)} numbers)")
    show = df[df.group == ""].pivot_table(index="case", columns="metric", values="value", aggfunc="first")
    pd.set_option("display.width", 250, "display.max_columns", 60)
    print(show.T.round(3).to_string())
    by_app = df[df.metric == "shifted_by_appliance_group"].pivot_table(
        index="group", columns="case", values="value", aggfunc="first")
    print("\nShifted energy per appliance group [TWh] (Fig 3):")
    print(by_app.round(2).to_string())


def figures(res):
    ps.apply_style()
    # Fig 1: saving vs shifted, colour = shift time, marker = participation
    colours = dict(zip(SHIFT, ps.sequential(3)))
    markers = {"plow": "o", "pmid": "s", "phigh": "^"}
    names_s = {"slow": "Low", "smid": "Base", "shigh": "High"}
    names_p = {"plow": "Achievable", "pmid": "Middle", "phigh": "Theoretical"}
    ref = res.get("w13-nodr")
    fig, ax = ps.new_fig("full")
    drawn = 0
    for case in GRID:
        r = res.get(case)
        if r is None or ref is None:
            continue
        _, p, s = case.split("-")
        ax.scatter(r["shifted"], ref["opex"] - r["opex"], color=colours[s], marker=markers[p],
                   s=36, edgecolor=ps.TEXT, linewidth=0.4, zorder=3)
        drawn += 1
    for s in SHIFT:
        ax.scatter([], [], color=colours[s], marker="o", label=f"Shift time: {names_s[s]}")
    for p in PART:
        ax.scatter([], [], color=ps.TEXT_MUTED, marker=markers[p], label=f"Participation: {names_p[p]}")
    ax.set_xlabel("Shifted energy [TWh]")
    ax.set_ylabel("Cost saving [M€]")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    save(fig, "8_1_7_saving_vs_shifted")
    print(f"Fig 1: {drawn} of 9 cases drawn")

    # Fig 2: shifted energy per month, one line per weather year
    fig, ax = ps.new_fig("full")
    for (w, year), c in zip(WEATHER.items(), ps.sequential(3)):
        r = res.get(f"{w}-plow-smid")
        if r is None or "monthly" not in r:
            print(f"Fig 2: {w} missing")
            continue
        m = per_day(r["monthly"])
        ax.plot(m.index, m.values, color=c, marker="o", markersize=3, label=str(year))
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_ylabel("Shifted energy per day [GWh/day]")
    ax.set_ylim(bottom=0)
    ax.legend(title="Weather year", loc="upper left", bbox_to_anchor=(1.02, 1))
    save(fig, "8_1_7_monthly_shifted")


DAYS = {m: pd.Timestamp(2013, m, 1).days_in_month for m in range(1, 13)}  # 365-day year


def per_day(monthly):
    """Monthly total [TWh] -> average per day [GWh/day]. All networks have 8760 h (no 29 Feb)."""
    return monthly * 1000 / pd.Series(DAYS).reindex(monthly.index)


NAMES_S = {"slow": "Low", "smid": "Base", "shigh": "High"}
NAMES_P = {"plow": "Achievable", "pmid": "Middle", "phigh": "Theoretical"}


def clustered_x(n_clusters, n_bars, gap=0.8):
    """x positions for n_clusters groups of n_bars bars, with a gap between groups."""
    xs, centres = [], []
    for k in range(n_clusters):
        first = k * (n_bars + gap)
        xs.append([first + i for i in range(n_bars)])
        centres.append(first + (n_bars - 1) / 2)
    return xs, centres


def cluster_labels(ax, centres, labels, y=-0.2):
    """Second row of x labels (the cluster names) under the tick labels."""
    tr = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    for x, lab in zip(centres, labels):
        ax.text(x, y, lab, transform=tr, ha="center", va="top", color=ps.TEXT)


def appliance_figure(res):
    """Fig 3: shifted energy per appliance group [TWh], stacked, for the 9 cases.
    Clusters = participation, bars inside = shift time."""
    groups = list(ps.DR_GROUP_COLORS)  # fixed order and colours from plot_style
    xs, centres = clustered_x(len(PART), len(SHIFT))
    fig, ax = ps.new_fig("tall")
    for k, p in enumerate(PART):
        for i, sft in enumerate(SHIFT):
            case = f"w13-{p}-{sft}"
            r = res.get(case)
            if r is None or "shifted_g" not in r:
                print(f"Fig 3: {case} missing")
                continue
            sh = pd.Series(r["shifted_g"]).groupby(ps.dr_group).sum().reindex(groups, fill_value=0)
            bottom = 0.0
            for g, v in sh.items():
                rec("A", case, "shifted_by_appliance_group", v, "TWh",
                    f"{r['nc']}: DR down links summed per appliance group with plot_style.dr_group", group=g)
                ax.bar(xs[k][i], v, bottom=bottom, width=0.8, color=ps.DR_GROUP_COLORS[g],
                       edgecolor=ps.TEXT, linewidth=0.4, label=g if (k, i) == (0, 0) else None)
                bottom += v
    ax.set_xticks([x for row in xs for x in row])
    cluster_labels(ax, centres, [f"{NAMES_P[p]}\nparticipation" for p in PART], y=-0.13)
    ax.set_xticklabels([f"{NAMES_S[s_]}\nshift" for _ in PART for s_ in SHIFT])
    ax.set_ylabel("Shifted energy [TWh]")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper left", bbox_to_anchor=(1.02, 1))
    save(fig, "8_1_7_shifted_by_appliance")


def value_figure(res):
    """Fig 4: saving per shifted MWh [EUR/MWh] for the 9 cases.
    Clusters = shift time (colour as in Fig 1), bars inside = participation."""
    ref = res.get("w13-nodr")
    xs, centres = clustered_x(len(SHIFT), len(PART))
    colours = dict(zip(SHIFT, ps.sequential(3)))
    fig, ax = ps.new_fig("full")
    for k, sft in enumerate(SHIFT):
        for i, p in enumerate(PART):
            case = f"w13-{p}-{sft}"
            r = res.get(case)
            if r is None or ref is None:
                print(f"Fig 4: {case} missing")
                continue
            v = (ref["opex"] - r["opex"]) / r["shifted"]
            ax.bar(xs[k][i], v, width=0.8, color=colours[sft], edgecolor=ps.TEXT, linewidth=0.4)
            ax.text(xs[k][i], v + 0.3, f"{v:.1f}", ha="center", va="bottom", fontsize=7, color=ps.TEXT)
    ax.set_xticks([x for row in xs for x in row])
    ax.set_xticklabels([NAMES_P[p] for _ in SHIFT for p in PART], fontsize=7)
    cluster_labels(ax, centres, [f"{NAMES_S[s_]} shift time" for s_ in SHIFT])
    ax.set_ylabel("Saving per shifted MWh [€/MWh]")
    ax.set_ylim(0, None)
    save(fig, "8_1_7_value_per_mwh")


def heatmap_figure(res):
    """Fig 5: cost saving [M€] for the 3x3 grid. x = shift time, y = participation.
    Colour scale built from ps.sequential (one hue, light -> dark)."""
    ref = res.get("w13-nodr")
    grid = pd.DataFrame(index=PART, columns=SHIFT, dtype=float)
    pct = grid.copy()
    for p in PART:
        for sft in SHIFT:
            r = res.get(f"w13-{p}-{sft}")
            if r is None or ref is None:
                print(f"Fig 5: w13-{p}-{sft} missing")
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
    """Like ps.save_fig, but into ~/sens_817/figures instead of the repo."""
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"saved: {FIG / name}.pdf")


if __name__ == "__main__":
    main()
