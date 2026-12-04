"""
Figur 8.1.6: vinter og sommer side om side i full tekstbredde. Legenden for
driftspanelene står mellom de to radene, legenden for DR og pris står under figuren.
Bruker funksjonene i thesis-tools/plot_dispatch.py uten å endre dem.

Kjøres på Mac fra repo-roten, når thesis-tools/data/ er hentet ned fra Solstorm
(se extract_node_dispatch.py):

    python thesis-tools/plot_dispatch_combined.py

Land og startdager leses fra thesis-tools/data/node_dispatch_choice.csv
(nå DE, 2013-01-22 og 2013-07-10). Skriver thesis-tools/figures/8_1_6_dispatch_DE.pdf (+ .png).
"""
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path("thesis-tools").resolve()))
import plot_dispatch as pdp  # noqa: E402
import plot_style as ps  # noqa: E402

choice = pd.read_csv(pdp.DATA / "node_dispatch_choice.csv").iloc[0]
level, ident = choice.level, choice["id"]
TITLES = {"winter": "Winter, {:%d}–{:%d %B}", "summer": "Summer, {:%d}–{:%d %B}"}


def legend_items(ax):
    """Henter (handle, tekst) fra legenden plot_dispatch lagde, og fjerner den."""
    leg = ax.get_legend()
    items = list(zip(getattr(leg, "legend_handles", None) or leg.legendHandles,
                     [t.get_text() for t in leg.get_texts()]))
    leg.remove()
    return items


ps.apply_style()
# matplotlibrc i repo-roten (fra PyPSA-Eur) slår på figure.autolayout, som flytter
# panelene inn under legendene når figuren lagres. Slås av bare her.
plt.rcParams["figure.autolayout"] = False
fig, axes = plt.subplots(2, 2, figsize=(ps.TEXTWIDTH_IN, ps.TEXTWIDTH_IN * 0.95),
                         gridspec_kw={"height_ratios": [3, 2]}, sharex="col", layout="none")
fig.subplots_adjust(left=0.08, right=0.92, top=0.96, bottom=0.125, wspace=0.42, hspace=0.40)

dispatch_legends, price_legend = [], None
for col, season in enumerate(pdp.SEASONS):
    start = pd.Timestamp(choice[season])
    nodr = pdp.read(choice.nodr, ident, start)
    dr = pdp.read(choice.base, ident, start)
    ax_d, ax_p = axes[0, col], axes[1, col]
    pdp.dispatch_panel(ax_d, dr, level)
    pdp.dr_price_panel(ax_p, dr, nodr, level)
    dispatch_legends.append(legend_items(ax_d))
    price_legend = legend_items(ax_p)

    end = start + pd.Timedelta(hours=pdp.HOURS - 1)
    ax_d.set_title(TITLES[season].format(start, end), loc="center")
    ax_p.set_xlim(dr.index[0], dr.index[-1])
    ax_p.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
    ax_p.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))

for ax in axes[1]:
    plt.setp(ax.get_xticklabels(), rotation=0, ha="center", visible=True)
for ax in axes[0]:
    plt.setp(ax.get_xticklabels(), visible=False)

# Samme y-akse i de to driftspanelene, så vinter og sommer kan sammenlignes
lo = min(ax.get_ylim()[0] for ax in axes[0])
hi = max(ax.get_ylim()[1] for ax in axes[0])
for ax in axes[0]:
    ax.set_ylim(lo, hi)

# Felles driftslegende: sommerens rekkefølge, pluss det som bare finnes om vinteren
merged = list(dispatch_legends[1])
for h, lab in dispatch_legends[0]:
    if lab not in [m[1] for m in merged]:
        i = next(k for k, m in enumerate(merged) if m[1].startswith("Demand"))
        merged.insert(i, (h, lab))

# Driftslegenden mellom de to radene, DR- og prislegenden under figuren
left = axes[0, 0].get_position().x0
middle = (left + axes[0, 1].get_position().x1) / 2  # midt mellom vinter og sommer
gap = (axes[0, 0].get_position().y0 + axes[1, 0].get_position().y1) / 2  # midt mellom radene
fig.legend(*zip(*merged), ncols=4, loc="center", bbox_to_anchor=(middle, gap),
           columnspacing=1.2)
fig.legend(*zip(*price_legend), ncols=3, loc="upper left", bbox_to_anchor=(left, 0.14),
           columnspacing=1.2)

path = ps.save_fig(fig, f"8_1_6_dispatch_{ident}", png=True)
print("lagret:", path)
