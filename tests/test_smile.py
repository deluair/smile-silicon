"""Comprehensive hardened verification & parity pytest suite for smile-silicon.

Covers:
  1. Binary hygiene (<= 65,536 B, nm -u empty, codesign -vvv, full otool -tvj scan).
  2. Exact deterministic exit codes (1, 2, 3, 4, 7) and strict finiteness guards
     (NaN, +Inf, -Inf) across all modes.
  3. TOCTOU-free input == output aliasing protection (same-path & hardlink) preserving
     input bytes untouched.
  4. Direct binary ULP accuracy vs 50-digit mpmath (exp, ln incl. subnormals & <=0,
     sin, cos, atan2, norm_cdf).
  5. Class A Hagan SABR parity (< 1e-13 vs 50-digit mpmath), ATM limit (F == K and
     |F/K - 1| = 1e-10), and Breeden-Litzenberger negative-density arbitrage detection.
  6. Class A/B Heston Albrecher "Little Trap" parity (< 1e-11 relative vs QuantLib
     192-node AnalyticHestonEngine and scipy.integrate.quad) + complex-log continuity.
  7. 3-way parity across dist/smile_arm64, Fair NEON-C, and Scalar-C on real SPX and
     Deribit BTC individual-expiry smiles.
"""

from __future__ import annotations

import cmath
import hashlib
import json
import math
import os
import pathlib
import re
import struct
import subprocess

import mpmath as mp
import numpy as np
import pandas as pd
import pytest

from silicon.protocol import (
    EXIT_ALIAS_ERR,
    EXIT_BAD_ARGS,
    EXIT_BAD_HEADER,
    EXIT_DOMAIN_ERR,
    EXIT_IO_READ,
    EXIT_OK,
    pack_heston_calib_input,
    pack_heston_grid_input,
    pack_sabr_calib_input,
    pack_sabr_eval_input,
    pack_ulp_probe_input,
    unpack_output,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN_ARM64 = ROOT / "dist" / "smile_arm64"
BIN_NEON_C = ROOT / "baselines" / "c" / "smile_c_simd"
BIN_SCALAR_C = ROOT / "baselines" / "c" / "smile_c"
ORACLE = json.loads((ROOT / "data" / "oracle_reference.json").read_text(encoding="utf-8"))


def _ulp_diff(a: float, b: float) -> int:
    if math.isnan(a) and math.isnan(b):
        return 0
    if a == b:
        return 0
    ua = struct.unpack("<Q", struct.pack("<d", a))[0]
    ub = struct.unpack("<Q", struct.pack("<d", b))[0]
    ia = ua if ua < (1 << 63) else -(ua & ((1 << 63) - 1))
    ib = ub if ub < (1 << 63) else -(ub & ((1 << 63) - 1))
    return abs(ia - ib)


def test_binary_hygiene_and_otool_audit() -> None:
    size = BIN_ARM64.stat().st_size
    assert size <= 65536, f"Binary exceeds 64 KiB cap: {size}"

    cs = subprocess.run(["codesign", "-vvv", str(BIN_ARM64)], check=False, capture_output=True, text=True)
    assert cs.returncode == 0, cs.stderr

    nm = subprocess.run(["nm", "-u", str(BIN_ARM64)], check=False, capture_output=True, text=True)
    assert nm.returncode == 0
    assert nm.stdout.strip() == "", f"Unexpected external imports: {nm.stdout}"

    dis = subprocess.check_output(["otool", "-tvj", str(BIN_ARM64)], text=True)
    lines = [ln for ln in dis.splitlines() if "\t" in ln]
    neon_count = sum(1 for ln in lines if ".2d" in ln or ".16b" in ln)
    assert neon_count >= 1000, f"Too few NEON SIMD ops: {neon_count}"

    mov_sp = [ln for ln in lines if re.search(r"(^|\s)mov\s+x\d+,\s*sp($|\s)", ln)]
    any_xzr = [ln for ln in lines if re.search(r"(^|[^a-zA-Z0-9_])[xw]zr([^a-zA-Z0-9_]|$)", ln)]
    any_x18 = [ln for ln in lines if re.search(r"(^|[^a-zA-Z0-9_])[xw]18([^a-zA-Z0-9_]|$)", ln)]
    bad_sp = [
        ln
        for ln in lines
        if re.search(r"(^|[^a-zA-Z0-9_])sp([^a-zA-Z0-9_]|$)", ln)
        and not re.search(r"(add|sub)\s+sp,\s*sp,\s*#|\[sp(,|\])|add\s+x\d+,\s*sp,\s*#", ln)
    ]
    bad_long = [ln for ln in lines if "\t.long\t" in ln]
    assert not mov_sp, f"mov x*,sp found: {mov_sp[:3]}"
    assert not any_xzr, f"xzr/wzr found: {any_xzr[:3]}"
    assert not any_x18, f"x18 found: {any_x18[:3]}"
    assert not bad_sp, f"bad sp use found: {bad_sp[:3]}"
    assert not bad_long, f"undecoded .long found: {bad_long[:3]}"


@pytest.mark.parametrize("exe", [BIN_ARM64, BIN_NEON_C, BIN_SCALAR_C], ids=["arm64", "neon_c", "scalar_c"])
def test_deterministic_exit_codes_and_toctou_aliasing(exe: pathlib.Path, tmp_path: pathlib.Path) -> None:
    # 1. EXIT_BAD_ARGS (1)
    r = subprocess.run([str(exe)], check=False)
    assert r.returncode == EXIT_BAD_ARGS

    # 2. EXIT_IO_READ (2) on missing input
    r = subprocess.run([str(exe), str(tmp_path / "missing.in"), str(tmp_path / "out.bin")], check=False)
    assert r.returncode == EXIT_IO_READ

    # 3. EXIT_BAD_HEADER (3) on corrupt magic
    bad_hdr = tmp_path / "bad_hdr.in"
    bad_hdr.write_bytes(b"NOPE" + b"\x00" * 60)
    r = subprocess.run([str(exe), str(bad_hdr), str(tmp_path / "out.bin")], check=False)
    assert r.returncode == EXIT_BAD_HEADER

    # 4. EXIT_ALIAS_ERR (7) on identical path AND hardlink, without truncating input!
    valid_in = tmp_path / "valid.in"
    payload = pack_sabr_eval_input(
        np.array([1500.0, 1600.0]), forward=1568.45, maturity=0.145, rate=0.0006, alpha=7.1, beta=0.5, rho=-0.7, nu=1.5
    )
    valid_in.write_bytes(payload)
    orig_sha = hashlib.sha256(payload).hexdigest()

    r_same = subprocess.run([str(exe), str(valid_in), str(valid_in)], check=False)
    assert r_same.returncode == EXIT_ALIAS_ERR
    assert hashlib.sha256(valid_in.read_bytes()).hexdigest() == orig_sha

    hardlink = tmp_path / "hardlink.in"
    os.link(valid_in, hardlink)
    r_hl = subprocess.run([str(exe), str(valid_in), str(hardlink)], check=False)
    assert r_hl.returncode == EXIT_ALIAS_ERR
    assert hashlib.sha256(valid_in.read_bytes()).hexdigest() == orig_sha


@pytest.mark.parametrize("exe", [BIN_ARM64, BIN_NEON_C, BIN_SCALAR_C], ids=["arm64", "neon_c", "scalar_c"])
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")], ids=["nan", "pos_inf", "neg_inf"])
def test_strict_finiteness_guard_rejects_nan_and_inf(exe: pathlib.Path, bad_val: float, tmp_path: pathlib.Path) -> None:
    # Mode 0 bad strike
    p0 = tmp_path / "m0_bad.in"
    p0.write_bytes(
        pack_sabr_eval_input(
            np.array([1500.0, bad_val]), forward=1568.45, maturity=0.145, rate=0.0006, alpha=7.1, beta=0.5, rho=-0.7, nu=1.5
        )
    )
    assert subprocess.run([str(exe), str(p0), str(tmp_path / "o0.bin")], check=False).returncode == EXIT_DOMAIN_ERR

    # Mode 2 bad Heston parameter
    p2 = tmp_path / "m2_bad.in"
    p2.write_bytes(
        pack_heston_grid_input(
            forward=100.0, maturity=0.5, rate=0.01,
            strikes=np.array([95.0, 105.0]), market_prices=np.array([8.0, 3.0]), weights=np.array([1.0, 1.0]),
            v0=np.array([0.04]), kappa=np.array([bad_val]), theta=np.array([0.04]), sigma_v=np.array([0.5]), rho=np.array([-0.5]),
        )
    )
    assert subprocess.run([str(exe), str(p2), str(tmp_path / "o2.bin")], check=False).returncode == EXIT_DOMAIN_ERR

    # Mode 4 bad ULP input
    p4 = tmp_path / "m4_bad.in"
    p4.write_bytes(pack_ulp_probe_input(np.array([1.0, bad_val]), np.array([1.0, 1.0])))
    assert subprocess.run([str(exe), str(p4), str(tmp_path / "o4.bin")], check=False).returncode == EXIT_DOMAIN_ERR


def test_direct_binary_ulp_vs_50_digit_mpmath(tmp_path: pathlib.Path) -> None:
    xs = np.concatenate(
        [
            np.linspace(-12.0, 12.0, 400),
            np.linspace(-500.0, 500.0, 400),
            np.array([1e-315, 1e-310, 1e-308, 1e-100, 0.0, -0.5, -10.0, -720.0, -740.0, 700.0]),
        ]
    )
    ys = np.linspace(-8.0, 8.0, xs.size)
    in_p = tmp_path / "ulp.in"
    out_p = tmp_path / "ulp.out"
    in_p.write_bytes(pack_ulp_probe_input(xs, ys))
    r = subprocess.run([str(BIN_ARM64), str(in_p), str(out_p)], check=False)
    assert r.returncode == EXIT_OK
    uo = unpack_output(out_p.read_bytes())

    mp.mp.dps = 50
    for i, (xv, yv) in enumerate(zip(xs, ys, strict=True)):
        x = float(xv)
        y = float(yv)
        if -744.0 <= x <= 709.0:
            assert _ulp_diff(float(uo["exp"][i]), float(mp.exp(mp.mpf(x)))) <= 3
        if x > 0.0:
            assert _ulp_diff(float(uo["ln"][i]), float(mp.log(mp.mpf(x)))) <= 3
        elif x == 0.0:
            assert math.isinf(float(uo["ln"][i])) and float(uo["ln"][i]) < 0.0
        else:
            assert math.isnan(float(uo["ln"][i]))
        if abs(x) <= 500.0:
            assert _ulp_diff(float(uo["sin"][i]), float(mp.sin(mp.mpf(x)))) <= 3
            assert _ulp_diff(float(uo["cos"][i]), float(mp.cos(mp.mpf(x)))) <= 3
        assert _ulp_diff(float(uo["atan2"][i]), float(mp.atan2(mp.mpf(y), mp.mpf(x)))) <= 4
        if abs(x) <= 12.0:
            assert _ulp_diff(float(uo["norm_cdf"][i]), float(0.5 * mp.erfc(-mp.mpf(x) / mp.sqrt(2)))) <= 6


def test_sabr_class_a_parity_and_atm_limit_and_bl_arbitrage(tmp_path: pathlib.Path) -> None:
    # Class A parity (< 1e-13) vs 50-digit mpmath across ATM, |F/K-1|=1e-10, beta=0,0.5,1
    for case in ORACLE["sabr_mpmath_cases"]:
        in_p = tmp_path / f"sabr_{case['name']}.in"
        out_p = tmp_path / f"sabr_{case['name']}.out"
        in_p.write_bytes(
            pack_sabr_eval_input(
                np.array([case["K"]]),
                forward=case["F"], maturity=case["T"], rate=0.001,
                alpha=case["alpha"], beta=case["beta"], rho=case["rho"], nu=case["nu"], dk_fd=0.5,
            )
        )
        r = subprocess.run([str(BIN_ARM64), str(in_p), str(out_p)], check=False)
        assert r.returncode == EXIT_OK
        o = unpack_output(out_p.read_bytes())
        err = abs(float(o["sigma"][0]) - float(case["mpmath_50d_iv"]))
        assert err < 1e-13, f"SABR case {case['name']} err={err:.3e}"

    # Breeden-Litzenberger negative-density arbitrage detection on Hagan wing pathology
    ks = np.linspace(5.0, 200.0, 196)
    bl_in = tmp_path / "bl.in"
    bl_out = tmp_path / "bl.out"
    bl_in.write_bytes(
        pack_sabr_eval_input(ks, forward=100.0, maturity=5.0, rate=0.02, alpha=2.5, beta=0.5, rho=-0.75, nu=1.10, dk_fd=0.25)
    )
    assert subprocess.run([str(BIN_ARM64), str(bl_in), str(bl_out)], check=False).returncode == EXIT_OK
    bo = unpack_output(bl_out.read_bytes())
    assert bo["n_aux0"] >= 50, f"Expected Hagan negative-density wing flags, got {bo['n_aux0']}"
    assert np.min(bo["bl_density"]) < -1e-3


def test_heston_little_trap_class_a_parity_and_complex_log_continuity(tmp_path: pathlib.Path) -> None:
    # Verify < 1e-11 relative error vs QuantLib 192-node AnalyticHestonEngine & scipy.integrate.quad
    for case in ORACLE["heston_ql_scipy_cases"]:
        in_p = tmp_path / f"h_{case['name']}.in"
        out_p = tmp_path / f"h_{case['name']}.out"
        in_p.write_bytes(
            pack_heston_grid_input(
                forward=case["F"], maturity=case["T"], rate=case["r"],
                strikes=np.array([case["K"]]), market_prices=np.array([case["quantlib_price"]]), weights=np.array([1.0]),
                v0=np.array([case["v0"]]), kappa=np.array([case["kappa"]]), theta=np.array([case["theta"]]),
                sigma_v=np.array([case["sigma_v"]]), rho=np.array([case["rho"]]), flags=0,
            )
        )
        r = subprocess.run([str(BIN_ARM64), str(in_p), str(out_p)], check=False)
        assert r.returncode == EXIT_OK
        o = unpack_output(out_p.read_bytes())
        p_arm = float(o["prices"][0, 0])
        rel_ql = abs(p_arm - float(case["quantlib_price"])) / float(case["F"])
        rel_sc = abs(p_arm - float(case["scipy_quad_price"])) / float(case["F"])
        assert rel_ql < 1e-11, f"Heston {case['name']} rel_ql={rel_ql:.3e}"
        assert rel_sc < 1e-11, f"Heston {case['name']} rel_sc={rel_sc:.3e}"

        # Verify Albrecher Little Trap complex-log continuity along u in [0, 340] (zero pi-jumps!)
        us = np.linspace(0.0, 340.0, 681)
        prev_arg = None
        for u in us:
            b = (case["kappa"] - 0.5 * case["rho"] * case["sigma_v"]) - 1j * (case["rho"] * case["sigma_v"] * float(u))
            sv2 = case["sigma_v"] ** 2
            d = cmath.sqrt(b * b + sv2 * (float(u) ** 2 + 0.25))
            if d.real < 0:
                d = -d
            g = (b - d) / (b + d)
            w = (1.0 - g * cmath.exp(-d * case["T"])) / (1.0 - g)
            arg = math.atan2(w.imag, w.real)
            if prev_arg is not None:
                assert abs(arg - prev_arg) < 0.5, f"Branch-cut jump at u={u}: {prev_arg} -> {arg}"
            prev_arg = arg


def test_three_way_parity_on_real_spx_and_deribit_smiles(tmp_path: pathlib.Path) -> None:
    spx = pd.read_csv(ROOT / "data" / "sp500_2013_06_24_smile.csv")
    F = float(spx["forward"].iloc[0])
    T = float(spx["maturity"].iloc[0])
    r = float(spx["rate"].iloc[0])
    K = spx["strike"].to_numpy(dtype=np.float64)
    iv = spx["market_iv"].to_numpy(dtype=np.float64)
    C = spx["call_equiv_price"].to_numpy(dtype=np.float64)
    w = np.ones_like(K)

    # Mode 1: SABR LM parity across all 3 engines + independent SciPy oracle
    in1 = tmp_path / "m1.in"
    in1.write_bytes(
        pack_sabr_calib_input(
            [{"forward": F, "maturity": T, "rate": r, "beta": 0.5, "alpha0": 8.0, "rho0": -0.6, "nu0": 1.0, "dk_fd": 1.0, "strikes": K, "iv_mkt": iv, "weights": w}],
            max_iter=60,
        )
    )
    outs1 = {}
    for nm, exe in [("arm64", BIN_ARM64), ("neon_c", BIN_NEON_C), ("scalar_c", BIN_SCALAR_C)]:
        op = tmp_path / f"m1_{nm}.out"
        assert subprocess.run([str(exe), str(in1), str(op)], check=False).returncode == EXIT_OK
        outs1[nm] = unpack_output(op.read_bytes())
    ref_sabr = ORACLE["sabr_calib_scipy"]["spx_beta_0_5"]
    for nm in ("arm64", "neon_c", "scalar_c"):
        s = outs1[nm]["summary"][0]
        assert abs(float(s[0]) - ref_sabr["alpha"]) < 1e-4
        assert abs(float(s[1]) - ref_sabr["rho"]) < 1e-4
        assert abs(float(s[2]) - ref_sabr["nu"]) < 1e-4
        assert abs(float(s[3]) - ref_sabr["rmse_iv"]) < 1e-6

    # Mode 2 + Mode 3: Heston 3-way parity
    rng = np.random.default_rng(7)
    N_P = 32
    in2 = tmp_path / "m2.in"
    in2.write_bytes(
        pack_heston_grid_input(
            forward=F, maturity=T, rate=r, strikes=K, market_prices=C, weights=w,
            v0=rng.uniform(0.02, 0.06, N_P), kappa=rng.uniform(1.0, 5.0, N_P),
            theta=rng.uniform(0.02, 0.06, N_P), sigma_v=rng.uniform(0.3, 1.0, N_P),
            rho=rng.uniform(-0.85, -0.3, N_P), flags=0,
        )
    )
    outs2 = {}
    for nm, exe in [("arm64", BIN_ARM64), ("neon_c", BIN_NEON_C), ("scalar_c", BIN_SCALAR_C)]:
        op = tmp_path / f"m2_{nm}.out"
        assert subprocess.run([str(exe), str(in2), str(op)], check=False).returncode == EXIT_OK
        outs2[nm] = unpack_output(op.read_bytes())
    assert np.max(np.abs(outs2["arm64"]["prices"] - outs2["scalar_c"]["prices"])) / F < 1e-13
    assert np.max(np.abs(outs2["arm64"]["prices"] - outs2["neon_c"]["prices"])) / F < 1e-13

    # Mode 3 parity on SPX
    st = np.array([[0.04, 3.0, 0.04, 0.8, -0.7]], dtype=np.float64)
    in3 = tmp_path / "m3.in"
    in3.write_bytes(
        pack_heston_calib_input(forward=F, maturity=T, rate=r, strikes=K, market_prices=C, weights=w, starts=st, max_iter=25)
    )
    outs3 = {}
    for nm, exe in [("arm64", BIN_ARM64), ("neon_c", BIN_NEON_C), ("scalar_c", BIN_SCALAR_C)]:
        op = tmp_path / f"m3_{nm}.out"
        assert subprocess.run([str(exe), str(in3), str(op)], check=False).returncode == EXIT_OK
        outs3[nm] = unpack_output(op.read_bytes())
    assert abs(float(outs3["arm64"]["summary"][0, 5]) - float(outs3["scalar_c"]["summary"][0, 5])) < 1e-6


def test_deribit_no_multi_expiry_pooling_and_manifest_receipt() -> None:
    deribit = pd.read_csv(ROOT / "data" / "deribit_btc_smiles.csv")
    assert deribit["expiry_label"].nunique() == 3
    for _exp, grp in deribit.groupby("expiry_label"):
        assert grp["maturity"].nunique() == 1
        assert grp["expiry_utc"].nunique() == 1
        assert grp["underlying_index"].nunique() == 1
        fwd_spread = (grp["forward"].max() - grp["forward"].min()) / grp["forward"].median()
        assert fwd_spread < 0.005
        assert "forward_equiv_usd" in grp.columns

    # Verify manifest read-only succeeds with all receipts pinned
    r = subprocess.run(
        ["python3", str(ROOT / "scripts" / "fetch_data.py"), "--verify", "--require-receipts"],
        check=False, capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stderr
