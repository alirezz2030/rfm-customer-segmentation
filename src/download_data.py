"""
Download the real UCI Online Retail II dataset and build the analysis file.

Source
------
Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5CG6D  (CC BY 4.0)

The UCI archive contains one Excel workbook with two sheets:
"Year 2009-2010" (525,461 rows) and "Year 2010-2011" (541,910 rows). This script
downloads the archive, combines both sheets, standardises column names and
dates, and writes ``data/raw/online_retail_ii.csv.gz``.

Run from the project root:
    python src/download_data.py
"""

from __future__ import annotations

import argparse
import hashlib
import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

UCI_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
EXPECTED_ROWS = 1_067_371


def _strip_float_strings(series: pd.Series) -> pd.Series:
    """Turn Excel numeric IDs such as 489434.0 into clean strings."""
    return (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .replace({"<NA>": pd.NA, "nan": pd.NA, "": pd.NA})
    )


def build_raw(output: Path, zip_path: Path | None = None) -> pd.DataFrame:
    """Download (unless ``zip_path`` is given), parse and save the combined raw data."""
    if zip_path is None:
        print(f"Downloading {UCI_URL} ...")
        response = requests.get(UCI_URL, timeout=300)
        response.raise_for_status()
        payload = response.content
        print(f"Downloaded {len(payload):,} bytes ({hashlib.sha256(payload).hexdigest()[:16]}…)")
        archive = zipfile.ZipFile(io.BytesIO(payload))
    else:
        archive = zipfile.ZipFile(zip_path)

    xlsx_names = [name for name in archive.namelist() if name.lower().endswith(".xlsx")]
    if not xlsx_names:
        raise FileNotFoundError("No .xlsx workbook found in the UCI archive")
    excel_bytes = archive.read(xlsx_names[0])
    sheets = pd.read_excel(io.BytesIO(excel_bytes), sheet_name=None)
    print("Sheets:", {name: len(frame) for name, frame in sheets.items()})

    frames = []
    for name, frame in sheets.items():
        frame = frame.rename(columns={
            "Invoice": "InvoiceNo",
            "Price": "UnitPrice",
            "Customer ID": "CustomerID",
        })
        frame["InvoiceNo"] = _strip_float_strings(frame["InvoiceNo"])
        frame["StockCode"] = _strip_float_strings(frame["StockCode"])
        frame["CustomerID"] = _strip_float_strings(frame["CustomerID"])
        frame["Description"] = frame["Description"].astype("string").str.strip()
        frame["Country"] = frame["Country"].astype("string").str.strip()
        frame["InvoiceDate"] = pd.to_datetime(frame["InvoiceDate"])
        frames.append(frame)

    combined = pd.concat(frames, ignore_index=True)
    expected_columns = [
        "InvoiceNo", "StockCode", "Description", "Quantity",
        "InvoiceDate", "UnitPrice", "CustomerID", "Country",
    ]
    combined = combined[expected_columns]
    if len(combined) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS:,} rows, got {len(combined):,}")

    output.parent.mkdir(parents=True, exist_ok=True)
    out = combined.copy()
    out["InvoiceDate"] = out["InvoiceDate"].dt.strftime("%Y-%m-%d %H:%M:%S")
    out.to_csv(output, index=False, compression="gzip")
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    print(f"Wrote {len(out):,} rows x {out.shape[1]} columns to {output}")
    print(f"Date range: {combined['InvoiceDate'].min()} to {combined['InvoiceDate'].max()}")
    print(f"SHA-256: {digest}")
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw/online_retail_ii.csv.gz"))
    parser.add_argument(
        "--zip", type=Path, default=None,
        help="Use a local copy of online+retail+ii.zip instead of downloading it again.",
    )
    args = parser.parse_args()
    build_raw(args.output, args.zip)


if __name__ == "__main__":
    main()
