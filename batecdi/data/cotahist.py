"""B3 official daily price files (COTAHIST) and the CDI rate from Banco Central.

B3 publishes one fixed-width file per year with one record per instrument per day. Prices
are NOT adjusted for splits or dividends; `adjust.py` deals with splits.

Layout of a type-01 record (1-based positions): date 3-10, ticker 13-24, market type 25-27
(010 = spot), open 57-69, high 70-82, low 83-95, close 109-121, number of trades 148-152,
shares traded 153-170, R$ traded 171-188, price factor 211-217, ISIN 231-242. Prices and
R$ volume have two implied decimals.

Two sources are accepted, so the project runs with or without the fund's repository:
  * raw `COTAHIST_A<year>.ZIP` downloaded from B3 (`python -m batecdi.data.download`);
  * `COTAHIST_A<year>.avista.csv.gz`, the spot-market cache written by the student fund.
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pandas as pd

B3_URL = "https://bvmf.bmfbovespa.com.br/InstDados/SerHist/COTAHIST_A{year}.ZIP"
CDI_URL = ("https://api.bcb.gov.br/dados/serie/bcdata.sgs.12/dados"
           "?formato=json&dataInicial={start}&dataFinal={end}")   # dd/mm/yyyy, % per day
COLUMNS = ["ticker", "date", "open", "high", "low", "close", "volume", "turnover", "trades", "isin"]
STOCK_ISIN_TYPES = ("ACNO", "ACNP", "CDAM")  # common shares, preferred shares, units


def parse_lines(lines) -> pd.DataFrame:
    """Spot-market records from the lines of a COTAHIST text file."""
    rows = []
    for line in lines:
        if not line.startswith("01") or len(line) < 242 or line[24:27] != "010":
            continue
        factor = int(line[210:217].strip() or 1) or 1
        rows.append((
            line[12:24].strip(),
            f"{line[2:6]}-{line[6:8]}-{line[8:10]}",
            int(line[56:69]) / 100 / factor,
            int(line[69:82]) / 100 / factor,
            int(line[82:95]) / 100 / factor,
            int(line[108:121]) / 100 / factor,
            int(line[152:170]),
            int(line[170:188]) / 100,
            int(line[147:152]),
            line[230:242].strip(),
        ))
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["date"] = pd.to_datetime(df["date"])
    return df


def read_zip(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.upper().endswith(".TXT"))
        with z.open(name) as f:
            return parse_lines(io.TextIOWrapper(f, encoding="latin-1"))


def read_fund_cache(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["time"], dtype={"isin": str, "simbolo": str})
    df = df.rename(columns={"simbolo": "ticker", "time": "date", "financeiro": "turnover",
                            "negocios": "trades"})
    return df[COLUMNS]


def load_year(folder: Path, year: int) -> pd.DataFrame | None:
    """One year of spot-market records, from the raw zip or from the fund's cache."""
    raw, cache = folder / f"COTAHIST_A{year}.ZIP", folder / f"COTAHIST_A{year}.avista.csv.gz"
    if raw.exists():
        return read_zip(raw)
    if cache.exists():
        return read_fund_cache(cache)
    return None


def load_stocks(folder: Path, market: str) -> pd.DataFrame:
    """Every year found in `folder`: stocks and units only, plus the market ETF."""
    years = sorted({int(p.name[10:14]) for p in folder.glob("COTAHIST_A*")})
    if not years:
        raise FileNotFoundError(f"No COTAHIST files in {folder}. See README, 'Data'.")
    frames = []
    for year in years:
        df = load_year(folder, year)
        keep = df["isin"].str[6:10].isin(STOCK_ISIN_TYPES) | (df["ticker"] == market)
        frames.append(df[keep])
    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(["ticker", "date"], keep="last")
    return out.sort_values(["ticker", "date"]).reset_index(drop=True)


def load_cdi(folder: Path) -> pd.Series:
    """Daily CDI as a decimal rate (0.0005 = 0.05% per day), indexed by date.

    Accepts {date: rate} (the student fund's cdi.json) or Banco Central's raw answer
    [{"data": "02/01/2019", "valor": "0.024620"}, ...] (percent per day).
    """
    raw = json.loads((folder / "cdi.json").read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        s = pd.Series(raw, dtype=float)
        s.index = pd.to_datetime(s.index)
    else:
        s = pd.Series({pd.to_datetime(r["data"], format="%d/%m/%Y"): float(r["valor"]) / 100
                       for r in raw})
    return s.sort_index().rename("cdi")
