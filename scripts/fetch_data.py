#!/usr/bin/env python3
"""Fetch and/or verify primary-source public option-chain datasets for smile-silicon.

Primary sources (zero mock data):
  1. CRAN `RND` v1.2 (`sp500.2013.06.24.rda`): Cboe S&P 500 (SPX) single-expiry
     European option chain snapshot on 2013-06-24 (S0 = 1573.09, 53 days to expiry;
     risk-free rate from FRED `DTB3 = 0.06%` on 2013-06-24 bank-discount ACT/360
     converted to ACT/365 continuous yield). OTM smile constructed strictly from
     OTM puts (K < F) and OTM calls (K >= F) with non-zero bid/ask quotes.
  2. Deribit Public API (`get_book_summary_by_currency?currency=BTC&kind=option`):
     live European coin-settled BTC option chains grouped strictly by exact
     individual expiry dates (ZERO multi-expiry pooling!). Each contract stores
     `forward_equiv_usd = mark_price_coin * underlying_price_usd`, explicitly
     labeled as forward-equivalent USD premium on the matched futures contract
     (`underlying_index`, Black-76 r = 0), distinct from spot-index display value.

CLI contract (fail-closed):
  - Default (no flags or `--verify`): READ-ONLY verification against
    `data/manifest.json`. Fails closed if manifest is missing, malformed, has
    duplicate entries, path traversal, missing/extra files, size mismatch,
    SHA-256 mismatch, or CRLF line endings.
  - `--refresh`: mutually exclusive with `--verify`; intentionally fetches fresh
    snapshots from CRAN and Deribit, derives cleaned single-expiry CSVs, and
    rewrites `data/manifest.json` with SHA-256 hashes.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import math
import pathlib
import sys
import tarfile
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MANIFEST_PATH = DATA_DIR / "manifest.json"

CRAN_RND_URL = "https://cran.r-project.org/src/contrib/RND_1.2.tar.gz"
DERIBIT_BTC_URL = "https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency=BTC&kind=option"

SPX_SPOT = 1573.09
SPX_DAYS_TO_EXPIRY = 53.0
SPX_T = SPX_DAYS_TO_EXPIRY / 365.0
# Primary source: FRED series DTB3 on 2013-06-24 = 0.06% (0.0006, 91-day ACT/360 discount)
SPX_DTB3_DISCOUNT = 0.0006
SPX_R = -(365.0 / 91.0) * math.log(1.0 - SPX_DTB3_DISCOUNT * (91.0 / 360.0))

REQUIRED_DATA_FILES = frozenset(
    {
        "data/RND_1.2.tar.gz",
        "data/sp500_2013_06_24_smile.csv",
        "data/deribit_btc_options.json",
        "data/deribit_btc_smiles.csv",
    }
)

OPTIONAL_PINNED_FILES = frozenset(
    {
        "data/oracle_reference.json",
        "data/benchmark_results.json",
    }
)

TEXT_SUFFIXES = {".csv", ".json", ".txt", ".md"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _bs76_price(F: float, K: float, T: float, r: float, sigma: float, is_call: bool) -> float:
    from scipy.stats import norm

    df = math.exp(-r * T)
    if sigma <= 0.0 or T <= 0.0:
        return df * max((F - K) if is_call else (K - F), 0.0)
    s = sigma * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * s * s) / s
    d2 = d1 - s
    if is_call:
        return df * (F * float(norm.cdf(d1)) - K * float(norm.cdf(d2)))
    return df * (K * float(norm.cdf(-d2)) - F * float(norm.cdf(-d1)))


def _bs76_iv(F: float, K: float, T: float, r: float, price: float, is_call: bool) -> float | None:
    from scipy.optimize import brentq

    df = math.exp(-r * T)
    intrinsic = df * max((F - K) if is_call else (K - F), 0.0)
    upper = df * (F if is_call else K)
    if not (intrinsic + 1e-12 < price < upper - 1e-12):
        return None
    try:
        return float(
            brentq(
                lambda s: _bs76_price(F, K, T, r, s, is_call) - price,
                1e-6,
                8.0,
                xtol=1e-13,
                rtol=1e-13,
                maxiter=200,
            )
        )
    except ValueError:
        return None


def parse_deribit_expiry_utc(instrument_name: str) -> tuple[str, dt.datetime, float, str]:
    """Parse Deribit instrument name like `BTC-27MAR26-90000-C` -> (expiry_str, dt_utc, strike, opt_type)."""
    parts = instrument_name.split("-")
    if len(parts) != 4:
        raise ValueError(f"Unexpected Deribit instrument name: {instrument_name}")
    expiry_str = parts[1]
    expiry_dt = dt.datetime.strptime(expiry_str, "%d%b%y").replace(
        hour=8, minute=0, second=0, tzinfo=dt.UTC
    )
    strike = float(parts[2])
    opt_type = parts[3]
    return expiry_str, expiry_dt, strike, opt_type


def _derive_spx_smile(rnd_tar_bytes: bytes) -> tuple[bytes, dict]:
    import numpy as np
    import pandas as pd
    import rdata

    with tarfile.open(fileobj=io.BytesIO(rnd_tar_bytes), mode="r:gz") as tf:
        rda_bytes = tf.extractfile("RND/data/sp500.2013.06.24.rda").read()
    parsed = rdata.parser.parse_data(rda_bytes)
    spx_raw = rdata.conversion.convert(parsed)["sp500.2013.06.24"].copy()

    spx_raw["mid.c"] = 0.5 * (spx_raw["bid.c"] + spx_raw["ask.c"])
    spx_raw["mid.p"] = 0.5 * (spx_raw["bid.p"] + spx_raw["ask.p"])
    near_atm = spx_raw[(spx_raw["strike"] >= 1550.0) & (spx_raw["strike"] <= 1600.0)]
    f_imp = float(
        np.median(near_atm["strike"] + np.exp(SPX_R * SPX_T) * (near_atm["mid.c"] - near_atm["mid.p"]))
    )
    q_imp = float(SPX_R - math.log(f_imp / SPX_SPOT) / SPX_T)
    df_disc = math.exp(-SPX_R * SPX_T)

    rows = []
    for _, r in spx_raw.iterrows():
        k = float(r["strike"])
        is_call = k >= f_imp
        bid = float(r["bid.c"] if is_call else r["bid.p"])
        ask = float(r["ask.c"] if is_call else r["ask.p"])
        mid = 0.5 * (bid + ask)
        vol = int(r["vol.c"] if is_call else r["vol.p"])
        oi = int(r["openint.c"] if is_call else r["openint.p"])
        # Require active two-sided quote (bid > 0 and ask > bid) to filter stale/illiquid tails
        if bid <= 0.0 or ask <= bid:
            continue
        iv = _bs76_iv(f_imp, k, SPX_T, SPX_R, mid, is_call)
        if iv is None or not (0.02 <= iv <= 2.5):
            continue
        # Convert OTM put price to call-equivalent via exact put-call parity for Heston call pricer
        call_equiv = mid if is_call else (mid + df_disc * (f_imp - k))
        rows.append(
            {
                "symbol": "SPX",
                "quote_date": "2013-06-24",
                "expiry_label": "2013-08-16",
                "option_type": "C" if is_call else "P",
                "forward": f_imp,
                "spot": SPX_SPOT,
                "strike": k,
                "maturity": SPX_T,
                "rate": SPX_R,
                "div_yield": q_imp,
                "bid": bid,
                "ask": ask,
                "mid_price": mid,
                "call_equiv_price": call_equiv,
                "market_iv": iv,
                "volume": vol,
                "open_interest": oi,
            }
        )
    df = pd.DataFrame(rows).sort_values("strike").reset_index(drop=True)
    csv_bytes = df.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode("utf-8")
    meta = {
        "source": "CRAN RND v1.2 (sp500.2013.06.24.rda, originally Cboe Delayed Quote Table)",
        "quote_date": "2013-06-24",
        "expiry_label": "2013-08-16",
        "spot": SPX_SPOT,
        "forward": f_imp,
        "days_to_expiry": SPX_DAYS_TO_EXPIRY,
        "maturity_years": SPX_T,
        "fred_dtb3_discount_rate": SPX_DTB3_DISCOUNT,
        "rate": SPX_R,
        "div_yield": q_imp,
        "n_raw_strikes": len(spx_raw),
        "n_otm_smile_strikes": len(df),
        "strike_min": float(df["strike"].min()),
        "strike_max": float(df["strike"].max()),
    }
    return csv_bytes, meta


def _json_loads_no_duplicates(text: str) -> dict:
    """Parse JSON while failing closed on duplicate object keys."""

    def _check_pairs(pairs: list[tuple[str, object]]) -> dict:
        obj: dict = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"Duplicate JSON key detected: {k!r}")
            obj[k] = v
        return obj

    obj = json.loads(text, object_pairs_hook=_check_pairs)
    if not isinstance(obj, dict):
        raise TypeError("Top-level manifest JSON must be an object")
    return obj


def _derive_deribit_smiles(raw_json_bytes: bytes, snapshot_utc: dt.datetime) -> tuple[bytes, dict]:
    import numpy as np
    import pandas as pd

    payload = json.loads(raw_json_bytes.decode("utf-8"))
    records = payload.get("result", [])
    raw_by_expiry: dict[str, list[dict]] = {}

    for rec in records:
        inst = rec.get("instrument_name", "")
        if not inst.startswith("BTC-"):
            continue
        try:
            expiry_str, expiry_dt, strike, opt_type = parse_deribit_expiry_utc(inst)
        except ValueError:
            continue
        dt_sec = (expiry_dt - snapshot_utc).total_seconds()
        T = dt_sec / (365.0 * 86400.0)
        if T < 7.0 / 365.0 or T > 2.0:
            continue
        fwd = rec.get("underlying_price")
        mark_coin = rec.get("mark_price")
        mark_iv_pct = rec.get("mark_iv")
        bid_coin = rec.get("bid_price")
        ask_coin = rec.get("ask_price")
        oi = rec.get("open_interest") or 0.0
        if fwd is None or mark_coin is None or mark_iv_pct is None:
            continue
        fwd = float(fwd)
        mark_coin = float(mark_coin)
        mark_iv = float(mark_iv_pct) / 100.0
        if fwd <= 0.0 or mark_coin <= 0.0 or not (0.05 <= mark_iv <= 3.0):
            continue
        has_book = (
            bid_coin is not None
            and ask_coin is not None
            and float(bid_coin) > 0.0
            and float(ask_coin) > float(bid_coin)
        )
        if not has_book and float(oi) < 10.0:
            continue
        raw_by_expiry.setdefault(expiry_str, []).append(
            {
                "expiry_dt": expiry_dt,
                "underlying_index": rec.get("underlying_index", ""),
                "opt_type": opt_type,
                "raw_fwd": fwd,
                "strike": strike,
                "T": T,
                "mark_coin": mark_coin,
                "mark_iv": mark_iv,
                "oi": float(oi),
                "has_book": has_book,
            }
        )

    # Use ONE consistent canonical snapshot forward (median futures forward) per expiry
    # for OTM selection, forward_equiv_usd, put-call parity call_equiv_usd, IV inversion,
    # and SABR/Heston calibration (eliminates mixed per-row forward inconsistencies!).
    by_expiry: dict[str, list[dict]] = {}
    for expiry_str, recs in raw_by_expiry.items():
        canon_fwd = float(np.median([r["raw_fwd"] for r in recs]))
        for r in recs:
            strike = r["strike"]
            is_call = r["opt_type"] == "C"
            if (is_call and strike < canon_fwd) or ((not is_call) and strike >= canon_fwd):
                continue
            fwd_equiv_usd = r["mark_coin"] * canon_fwd
            call_equiv_usd = fwd_equiv_usd if is_call else (fwd_equiv_usd + (canon_fwd - strike))
            bs_iv = _bs76_iv(canon_fwd, strike, r["T"], 0.0, fwd_equiv_usd, is_call)
            if bs_iv is None or not (0.05 <= bs_iv <= 3.0):
                continue
            by_expiry.setdefault(expiry_str, []).append(
                {
                    "symbol": "BTC",
                    "snapshot_utc": snapshot_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "expiry_label": expiry_str,
                    "expiry_utc": r["expiry_dt"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "underlying_index": r["underlying_index"],
                    "option_type": r["opt_type"],
                    "forward": canon_fwd,
                    "raw_underlying_price": r["raw_fwd"],
                    "strike": strike,
                    "maturity": r["T"],
                    "rate": 0.0,
                    "mark_price_coin": r["mark_coin"],
                    "forward_equiv_usd": fwd_equiv_usd,
                    "call_equiv_usd": call_equiv_usd,
                    "deribit_mark_iv": r["mark_iv"],
                    "market_iv": bs_iv,
                    "open_interest": r["oi"],
                    "has_two_sided_book": int(r["has_book"]),
                }
            )

    # Keep the top 3 single-expiry slices by strike count (each expiry >= 15 strikes), NEVER pooled!
    ranked = sorted(
        [(exp, rows) for exp, rows in by_expiry.items() if len(rows) >= 15],
        key=lambda x: (-len(x[1]), x[1][0]["maturity"]),
    )
    selected = ranked[:3]
    if not selected:
        raise RuntimeError("No Deribit BTC single-expiry slice had >= 15 liquid OTM strikes")

    all_rows = []
    expiry_summary = []
    for exp, rows in selected:
        rows_sorted = sorted(rows, key=lambda r: r["strike"])
        all_rows.extend(rows_sorted)
        expiry_summary.append(
            {
                "expiry_label": exp,
                "expiry_utc": rows_sorted[0]["expiry_utc"],
                "maturity_years": rows_sorted[0]["maturity"],
                "days_to_expiry": round(rows_sorted[0]["maturity"] * 365.0, 2),
                "forward_usd": rows_sorted[0]["forward"],
                "n_strikes": len(rows_sorted),
                "strike_min": rows_sorted[0]["strike"],
                "strike_max": rows_sorted[-1]["strike"],
            }
        )

    df = pd.DataFrame(all_rows)
    csv_bytes = df.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode("utf-8")
    meta = {
        "source": "Deribit Public API v2 (get_book_summary_by_currency?currency=BTC&kind=option)",
        "snapshot_utc": snapshot_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "settlement_note": (
            "Deribit BTC options are coin-settled (premiums quoted in BTC per 1 BTC underlying). "
            "Each individual expiry uses ONE canonical snapshot median futures forward (`forward`, "
            "Black-76 r = 0 on `underlying_index`) for OTM selection, `forward_equiv_usd = mark_price_coin * forward`, "
            "put-call parity `call_equiv_usd`, Black-76 IV inversion, and SABR/Heston calibration "
            "(eliminating mixed per-row forward drift; raw per-instrument `raw_underlying_price` is preserved "
            "for audit transparency). All slices are grouped strictly by exact individual expiry date (zero pooling)."
        ),
        "n_total_instruments": len(records),
        "n_selected_expiries": len(expiry_summary),
        "expiries": expiry_summary,
    }
    return csv_bytes, meta


def verify_manifest(*, require_derived_receipts: bool = False) -> None:
    """Read-only verification of data/manifest.json. Fails closed on any anomaly."""
    if not MANIFEST_PATH.is_file():
        print(f"ERROR: Missing manifest: {MANIFEST_PATH}", file=sys.stderr)
        sys.exit(1)
    raw_manifest = MANIFEST_PATH.read_bytes()
    if b"\r\n" in raw_manifest:
        print("ERROR: CRLF line ending detected in data/manifest.json", file=sys.stderr)
        sys.exit(1)
    try:
        manifest = _json_loads_no_duplicates(raw_manifest.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, TypeError) as exc:
        print(f"ERROR: Invalid manifest JSON: {exc}", file=sys.stderr)
        sys.exit(1)

    if manifest.get("schema_version") != 1:
        print(f"ERROR: Unsupported or missing manifest schema_version: {manifest.get('schema_version')!r}", file=sys.stderr)
        sys.exit(1)
    if not isinstance(manifest.get("generated_utc"), str) or not manifest["generated_utc"]:
        print("ERROR: Manifest missing `generated_utc` metadata.", file=sys.stderr)
        sys.exit(1)
    spx_meta = manifest.get("spx_chain")
    btc_meta = manifest.get("deribit_btc_chains")
    if not isinstance(spx_meta, dict) or "forward" not in spx_meta or "n_otm_smile_strikes" not in spx_meta:
        print("ERROR: Manifest missing required `spx_chain` metadata.", file=sys.stderr)
        sys.exit(1)
    if not isinstance(btc_meta, dict) or not isinstance(btc_meta.get("expiries"), list) or not btc_meta["expiries"]:
        print("ERROR: Manifest missing required `deribit_btc_chains` metadata.", file=sys.stderr)
        sys.exit(1)

    files = manifest.get("files")
    if not isinstance(files, list) or len(files) == 0:
        print("ERROR: Manifest `files` list is missing or empty.", file=sys.stderr)
        sys.exit(1)

    root_resolved = ROOT.resolve()
    seen: set[str] = set()

    for entry in files:
        if not isinstance(entry, dict):
            print(f"ERROR: Malformed manifest entry: {entry}", file=sys.stderr)
            sys.exit(1)
        rel = entry.get("file")
        if not rel or not isinstance(rel, str):
            print(f"ERROR: Invalid manifest entry: {entry}", file=sys.stderr)
            sys.exit(1)
        rel_path = pathlib.Path(rel)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            print(f"ERROR: Unsafe path in manifest: {rel}", file=sys.stderr)
            sys.exit(1)
        if rel in seen:
            print(f"ERROR: Duplicate manifest entry: {rel}", file=sys.stderr)
            sys.exit(1)
        seen.add(rel)

        p = (ROOT / rel_path).resolve()
        if not p.is_relative_to(root_resolved):
            print(f"ERROR: Manifest path escapes repository root: {rel}", file=sys.stderr)
            sys.exit(1)
        if not p.is_file():
            print(f"ERROR: Missing pinned file: {rel}", file=sys.stderr)
            sys.exit(1)
        raw = p.read_bytes()
        if len(raw) != entry.get("size_bytes"):
            print(
                f"ERROR: Size mismatch for {rel}: got {len(raw)}, expected {entry.get('size_bytes')}",
                file=sys.stderr,
            )
            sys.exit(1)
        digest = sha256_bytes(raw)
        if digest != entry.get("sha256"):
            print(
                f"ERROR: SHA-256 mismatch for {rel}: got {digest}, expected {entry.get('sha256')}",
                file=sys.stderr,
            )
            sys.exit(1)
        if p.suffix.lower() in TEXT_SUFFIXES and b"\r\n" in raw:
            print(f"ERROR: CRLF line ending detected in {rel}", file=sys.stderr)
            sys.exit(1)

    allowed = REQUIRED_DATA_FILES | OPTIONAL_PINNED_FILES
    expected = allowed if require_derived_receipts else REQUIRED_DATA_FILES
    missing = sorted(expected - seen)
    extra = sorted(seen - allowed)
    if missing or extra:
        print(
            f"ERROR: Manifest coverage mismatch (missing={missing}, unexpected={extra})",
            file=sys.stderr,
        )
        sys.exit(1)

    # Exact physical file-set check on disk inside data/ (reject unlisted files or subdirectories!)
    physical: set[str] = set()
    for child in sorted(DATA_DIR.iterdir()):
        if child.name == "manifest.json":
            continue
        if not child.is_file():
            print(f"ERROR: Unexpected non-file entry in data/: {child.name}", file=sys.stderr)
            sys.exit(1)
        physical.add(f"data/{child.name}")
    unlisted = sorted(physical - seen)
    if unlisted:
        print(f"ERROR: Unlisted physical file(s) found in data/: {unlisted}", file=sys.stderr)
        sys.exit(1)

    print(f"Verified all {len(files)} pinned manifest SHA-256 receipts (read-only, exact disk set).")


def recompute_derived_offline() -> None:
    """Re-derive cleaned CSVs strictly from already pinned local primary snapshots (zero network)."""
    manifest = _json_loads_no_duplicates(MANIFEST_PATH.read_text(encoding="utf-8"))
    snap_str = manifest["deribit_btc_chains"]["snapshot_utc"]
    snapshot_utc = dt.datetime.strptime(snap_str, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.UTC)
    deribit_json_bytes = (DATA_DIR / "deribit_btc_options.json").read_bytes()
    deribit_csv_bytes, deribit_meta = _derive_deribit_smiles(deribit_json_bytes, snapshot_utc)
    (DATA_DIR / "deribit_btc_smiles.csv").write_bytes(deribit_csv_bytes)
    manifest["deribit_btc_chains"] = deribit_meta
    for entry in manifest["files"]:
        if entry["file"] == "data/deribit_btc_smiles.csv":
            entry["size_bytes"] = len(deribit_csv_bytes)
            entry["sha256"] = sha256_bytes(deribit_csv_bytes)
    MANIFEST_PATH.write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    print(
        f"Recomputed data/deribit_btc_smiles.csv offline from pinned snapshot ({snap_str}) "
        f"with 1 canonical median forward per expiry."
    )


def pin_optional_receipt(rel_path: str) -> None:
    """Update or insert an optional derived receipt (`oracle_reference.json` / `benchmark_results.json`)."""
    if rel_path not in OPTIONAL_PINNED_FILES:
        raise ValueError(f"Not an allowed optional receipt: {rel_path}")
    p = ROOT / rel_path
    raw = p.read_bytes()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    files = [e for e in manifest["files"] if e.get("file") != rel_path]
    files.append(
        {
            "file": rel_path,
            "size_bytes": len(raw),
            "sha256": sha256_bytes(raw),
        }
    )
    manifest["files"] = files
    MANIFEST_PATH.write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))


def refresh_data() -> None:
    """Download fresh CRAN RND v1.2 + Deribit BTC snapshots and write immutable manifest."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "smile-silicon/1.0 (+https://github.com/deluair/smile-silicon)"}

    print(f"Fetching {CRAN_RND_URL} ...")
    with urllib.request.urlopen(urllib.request.Request(CRAN_RND_URL, headers=headers), timeout=30) as resp:
        rnd_tar_bytes = resp.read()
    (DATA_DIR / "RND_1.2.tar.gz").write_bytes(rnd_tar_bytes)

    print(f"Fetching {DERIBIT_BTC_URL} ...")
    snapshot_utc = dt.datetime.now(dt.UTC).replace(microsecond=0)
    with urllib.request.urlopen(urllib.request.Request(DERIBIT_BTC_URL, headers=headers), timeout=30) as resp:
        deribit_raw = resp.read()
    # Canonical LF-normalized JSON formatting for reproducibility
    deribit_obj = json.loads(deribit_raw.decode("utf-8"))
    deribit_json_bytes = (json.dumps(deribit_obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (DATA_DIR / "deribit_btc_options.json").write_bytes(deribit_json_bytes)

    spx_csv_bytes, spx_meta = _derive_spx_smile(rnd_tar_bytes)
    (DATA_DIR / "sp500_2013_06_24_smile.csv").write_bytes(spx_csv_bytes)

    deribit_csv_bytes, deribit_meta = _derive_deribit_smiles(deribit_json_bytes, snapshot_utc)
    (DATA_DIR / "deribit_btc_smiles.csv").write_bytes(deribit_csv_bytes)

    files = []
    for rel, raw in (
        ("data/RND_1.2.tar.gz", rnd_tar_bytes),
        ("data/sp500_2013_06_24_smile.csv", spx_csv_bytes),
        ("data/deribit_btc_options.json", deribit_json_bytes),
        ("data/deribit_btc_smiles.csv", deribit_csv_bytes),
    ):
        files.append({"file": rel, "size_bytes": len(raw), "sha256": sha256_bytes(raw)})

    manifest = {
        "schema_version": 1,
        "generated_utc": snapshot_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "spx_chain": spx_meta,
        "deribit_btc_chains": deribit_meta,
        "files": files,
    }
    MANIFEST_PATH.write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    print(
        f"Pinned SPX ({spx_meta['n_otm_smile_strikes']} OTM strikes) and "
        f"Deribit BTC ({deribit_meta['n_selected_expiries']} individual expiries) in {MANIFEST_PATH}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify or refresh primary-source smile-silicon datasets.")
    grp = parser.add_mutually_exclusive_group()
    grp.add_argument("--verify", action="store_true", help="Read-only SHA-256 manifest verification (default).")
    grp.add_argument("--refresh", action="store_true", help="Download fresh snapshots and update manifest.")
    grp.add_argument(
        "--recompute-derived",
        action="store_true",
        help="Offline re-derivation of cleaned CSVs from pinned local snapshots.",
    )
    parser.add_argument(
        "--require-receipts",
        action="store_true",
        help="Also require pinned oracle_reference.json and benchmark_results.json in manifest.",
    )
    args = parser.parse_args()

    if args.refresh:
        refresh_data()
    elif args.recompute_derived:
        recompute_derived_offline()
    else:
        verify_manifest(require_derived_receipts=args.require_receipts)


if __name__ == "__main__":
    main()
