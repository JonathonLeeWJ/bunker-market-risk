"""
Ship & Bunker (USDA open-data mirror) loader.

Turns the public 'Daily Bunker Fuel Prices' CSV into a clean daily price series
for the VaR engine. Global average prices across ~20 major bunkering ports, so
there is no port-mix artefact — each row is one consistent benchmark.

Source: USDA Ag Transport Open Data (data provided by Ship & Bunker), free/public.
Grades: VLSFO 0.5%, Marine Gas Oil, IFO 180cSt, IFO 380cSt.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

_RENAME = {
    "VLSFO Fuel Oil, IMO 2020 Grade, 0.5%": "VLSFO",
    "Marine Gas Oil": "MGO",
    "Intermdiate Fuel Oil, 180cSt": "IFO180",   # (sic) — original header misspelling
    "Intermdiate Fuel Oil, 380cSt": "IFO380",
}


def load_raw(csv_path: str) -> pd.DataFrame:
    """Load and clean the full multi-grade daily price table."""
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["Day"], format="%m/%d/%Y")

    for orig, new in _RENAME.items():
        cleaned = (
            df[orig].astype(str)
            .str.replace("$", "", regex=False)
            .str.replace(",", "", regex=False)
            .str.strip()
        )
        df[new] = pd.to_numeric(cleaned, errors="coerce")

    out = df[["date", "VLSFO", "MGO", "IFO180", "IFO380"]].set_index("date").sort_index()
    return out


def load_series(csv_path: str, grade: str = "VLSFO") -> pd.Series:
    """
    Return one grade as a clean daily price series (business-day continuous,
    forward-filled over the occasional missing print). Ready for the VaR engine.
    """
    raw = load_raw(csv_path)
    if grade not in raw.columns:
        raise ValueError(f"grade must be one of {list(raw.columns)}")
    s = raw[grade].dropna()
    # continuous business-day index; ffill isolated gaps (holidays / missing prints)
    s = s.reindex(pd.bdate_range(s.index.min(), s.index.max())).ffill()
    s.name = f"ShipBunker_{grade}_global_avg"
    return s


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "Daily_Bunker_Fuel_Prices_20260701.csv"
    raw = load_raw(path)
    print(f"Span {raw.index.min().date()} -> {raw.index.max().date()} | {len(raw)} rows")
    print("Non-null per grade:", dict(raw.count()))
    print()
    for g in ["VLSFO", "MGO", "IFO380"]:
        s = load_series(path, g)
        r = np.log(s / s.shift(1)).dropna()
        print(f"{g:6s}: {len(r)} returns | daily vol {r.std():.2%} | "
              f"ann {r.std()*np.sqrt(252):.0%} | 99% 1d VaR {np.quantile(-r, 0.99):.2%}")

    # Write a VaR-engine-ready wide file (one column per grade)
    wide = pd.concat([load_series(path, g) for g in ["VLSFO", "MGO", "IFO180", "IFO380"]], axis=1)
    wide.columns = ["VLSFO", "MGO", "IFO180", "IFO380"]
    wide.to_csv("sb_prices.csv")
    print("\nWrote sb_prices.csv (business-day continuous, VaR-ready)")
