#!/usr/bin/env python3
"""
Convert .dat (tab-delimited) files to CSV using column headers extracted from matching .htm files.

Notebook usage
--------------
from convert_dat_htm_to_csv import run
results = run(input_dir="./data", output_dir="./csv", recurse=True, strict=False, encoding="utf-8")
for r in results:
    print(r["ok"], r["dat"], "->", r.get("csv") or r.get("error"))

CLI usage
---------
python convert_dat_htm_to_csv.py --in ./data --out ./csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
import pandas as pd


def _read_html_headers(htm_path: Path, encoding: str = "utf-8") -> List[str]:
    """
    Parse headers from an HTML spec file.
    Pulls the first <td> of each <tr> under the first <tbody>.
    De-duplicates and fills blanks as col_1, col_2, ...
    """
    from bs4 import BeautifulSoup
    import re

    with open(htm_path, encoding=encoding) as f:
        soup = BeautifulSoup(f, "html.parser")

    tbody = soup.find("tbody")
    if not tbody:
        raise ValueError(f"No <tbody> found in {htm_path.name}")

    trs = tbody.find_all("tr")
    if len(trs) < 1:
        raise ValueError(f"Not enough rows in <tbody> of {htm_path.name}")

    headers: List[Optional[str]] = []
    for tr in trs:
        td = tr.find("td")
        if td:
            val = td.get_text(strip=True)
            val = re.sub(r"<[^>]*>", "", val).strip()
            headers.append(val if val else None)
        else:
            headers.append(None)

    clean_headers: List[str] = []
    seen: Dict[str, int] = {}
    for i, h in enumerate(headers, start=1):
        if not h or h.lower() in {"nan", "none"}:
            h = f"col_{i}"
        base = h
        if h in seen:
            seen[h] += 1
            h = f"{base}_{seen[base]}"
        else:
            seen[h] = 1
        clean_headers.append(h)

    return clean_headers


def _pair_files(base_dir: Path, recurse: bool = True) -> List[Tuple[Path, Path]]:
    """
    Return list of (dat_path, htm_path) pairs matched by stem and folder.
    """
    pattern = "**/*.htm" if recurse else "*.htm"
    htm_files = list(base_dir.glob(pattern))
    pairs: List[Tuple[Path, Path]] = []
    for h in htm_files:
        dat = h.with_suffix(".dat")
        if dat.exists():
            pairs.append((dat, h))
    return pairs


def convert_pair(
    dat_path: Path,
    htm_path: Path,
    out_dir: Path,
    *,
    encoding: str = "utf-8",
    strict: bool = False,
    sort_columns: bool = True,
) -> Path:
    """
    Convert a single .dat/.htm pair to CSV, returning the output CSV path.
    """
    headers = _read_html_headers(htm_path, encoding=encoding)

    # Read .dat as tab-delimited, keep raw strings
    df = pd.read_csv(dat_path, sep="\t", header=None, dtype=str, encoding=encoding, engine="python")

    # Align header count with data width
    n_cols = df.shape[1]
    if len(headers) != n_cols:
        if strict:
            raise ValueError(
                f"Header count ({len(headers)}) does not match data columns ({n_cols}) for {dat_path.name}"
            )
        if len(headers) > n_cols:
            headers = headers[:n_cols]
        else:
            headers = headers + [f"col_{i}" for i in range(len(headers) + 1, n_cols + 1)]

    df.columns = headers
    if sort_columns:
        df = df[sorted(df.columns)]

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / (dat_path.stem + ".csv")
    df.to_csv(out_path, index=False)
    return out_path


def run(
    *,
    input_dir: str | Path,
    output_dir: Optional[str | Path] = None,
    recurse: bool = True,
    strict: bool = False,
    encoding: str = "utf-8",
    sort_columns: bool = True,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """
    Programmatic entry point (import-friendly).

    Returns a list of dicts, one per attempted pair:
    {
      "dat": Path, "htm": Path, "ok": bool, "csv": Optional[Path], "error": Optional[str]
    }
    """
    base_dir = Path(input_dir).expanduser().resolve()
    out_dir = Path(output_dir).expanduser().resolve() if output_dir else (base_dir / "csv")

    pairs = _pair_files(base_dir, recurse=recurse)
    if verbose:
        print(f"Found {len(pairs)} pair(s) in {base_dir} (recurse={recurse}). Output -> {out_dir}")

    results: List[Dict[str, Any]] = []
    if not pairs:
        if verbose:
            print("No .htm/.dat pairs found. Ensure files share the same basename and folder.")
        return results

    for dat_path, htm_path in pairs:
        rec: Dict[str, Any] = {"dat": dat_path, "htm": htm_path, "ok": False, "csv": None, "error": None}
        try:
            out_path = convert_pair(
                dat_path, htm_path, out_dir, encoding=encoding, strict=strict, sort_columns=sort_columns
            )
            rec["ok"] = True
            rec["csv"] = out_path
            if verbose:
                print(f"✔ {dat_path.name} + {htm_path.name} -> {out_path.name}")
        except Exception as e:
            rec["error"] = str(e)
            if verbose:
                print(f"✖ Failed for {dat_path.name} ({htm_path.name}): {e}")
        results.append(rec)

    return results


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert .dat (tab-delimited) files to CSV using headers from .htm specs.")
    parser.add_argument("--in", "--input_dir", dest="input_dir", required=True, help="Input directory containing .dat/.htm pairs")
    parser.add_argument("--out", "--output_dir", dest="output_dir", default=None, help="Output directory for CSVs (default: <input_dir>/csv)")
    parser.add_argument("--no-recurse", dest="recurse", action="store_false", help="Do not search subdirectories")
    parser.add_argument("--strict", dest="strict", action="store_true", help="Fail if header count doesn't match data columns")
    parser.add_argument("--encoding", dest="encoding", default="utf-8", help="File encoding (default: utf-8)")
    parser.add_argument("--no-sort", dest="sort_columns", action="store_false", help="Do not sort columns alphabetically")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = _parse_args(argv)
    run(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        recurse=args.recurse,
        strict=args.strict,
        encoding=args.encoding,
        sort_columns=args.sort_columns,
        verbose=True,
    )


if __name__ == "__main__":
    main()
