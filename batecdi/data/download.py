"""Download the raw data: B3 COTAHIST (one zip per year, 50-100 MB each) and the CDI.

    python -m batecdi.data.download --start 2010

Files go to data/raw/ and are reused on the next run (the current year is refreshed).
If you already have the student fund's B3 cache folder, skip this and point the build to it:

    python -m batecdi.data.build --raw-dir path/to/the/fund/b3-cache
"""
from __future__ import annotations

import argparse
import io
import urllib.request
import zipfile
from datetime import date

from .. import config
from .cotahist import B3_URL, CDI_URL

AGENT = {"User-Agent": "Mozilla/5.0 (bate-cdi; student project)"}


def _get(url: str, timeout: int = 300) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=timeout) as r:
        return r.read()


def download_cotahist(year: int, force: bool = False) -> None:
    path = config.RAW_DIR / f"COTAHIST_A{year}.ZIP"
    if path.exists() and not force and year < date.today().year:
        print(f"{path.name}: already here")
        return
    content = _get(B3_URL.format(year=year))
    if not zipfile.is_zipfile(io.BytesIO(content)):
        raise RuntimeError(f"COTAHIST {year}: B3 did not return a zip file")
    path.write_bytes(content)
    print(f"{path.name}: {len(content) / 1e6:.0f} MB")


def download_cdi(start_year: int) -> None:
    """Banco Central limits daily series to 10 years per request, so ask in chunks."""
    rows, today = [], date.today()
    for y in range(start_year, today.year + 1, 5):
        end = min(date(y + 4, 12, 31), today)
        url = CDI_URL.format(start=f"01/01/{y}", end=end.strftime("%d/%m/%Y"))
        rows.append(_get(url, timeout=60).decode("utf-8").strip()[1:-1])
    (config.RAW_DIR / "cdi.json").write_text("[" + ",".join(r for r in rows if r) + "]",
                                             encoding="utf-8")
    print("cdi.json: done")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--start", type=int, default=2010, help="first year (default 2010)")
    ap.add_argument("--end", type=int, default=date.today().year)
    args = ap.parse_args()
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    for year in range(args.start, args.end + 1):
        download_cotahist(year)
    download_cdi(args.start)


if __name__ == "__main__":
    main()
