"""Shared paths and helpers for the Section 7.1 plotting scripts."""

import sys
from pathlib import Path

import pandas as pd

TOOLS = Path(__file__).resolve().parent.parent
sys.path.append(str(TOOLS))
import plot_style as ps  # noqa: E402

DATA = TOOLS / "data"
BASE, NODR = ps.BASE, ps.NODR


def have(run, f="summary.csv"):
    ok = (DATA / run / f).exists()
    if not ok:
        print(f"  missing {run}/{f}, skipping")
    return ok


def read(run, f, **kw):
    return pd.read_csv(DATA / run / f, **kw)


def dr_cases():
    return [r for r in ps.CASE_LABELS if (DATA / r / "dr_country_group.csv").exists()]


def dr_value_file():
    return TOOLS / f"dr_value_per_mwh_{BASE}.csv"
