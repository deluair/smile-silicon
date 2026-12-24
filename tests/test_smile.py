"""Comprehensive hardened verification & parity pytest suite for smile-silicon.

Covers:
  1. Binary hygiene (<= 65,536 B, nm -u empty, codesign -vvv, full otool -tvj scan).
  2. Exact deterministic exit codes (1, 2, 3, 4, 5, 6, 7, 8) across ALL 3 binaries.
  3. Negative SABR IV / negative call price rejection and all-zero calibration weight rejection.
  4. Strict finiteness guards (NaN, +Inf, -Inf) across ALL FIVE modes (0..4).
  5. TOCTOU-free input == output aliasing protection (same-path, hardlink, symlink).
  6. Direct binary ULP & edge-case verification (5e-324, -746->0, +710->+Inf, atan2(-0.0,-1.0)==-pi)
     vs 50-digit mpmath with tight bounds matching README.
  7. Class A Hagan SABR parity (< 1e-13 vs 50-digit mpmath incl. exact ATM, |z|=1.1e-4, high rho)
     and exact Breeden-Litzenberger negative-density arbitrage detection (68/196, min -0.0180).
  8. Heston Albrecher "Little Trap" 160-pt Kahl-Jäckel TRUE price-relative parity vs QuantLib
     (192-pt) and multi-panel scipy.integrate.quad across core 8 + sigma_v=4.0 BTC deep wings,
     zero negative prices across the 730,000-valuation SPX grid, and direct binary continuity.
  9. 3-way parity across dist/smile_arm64, Matched NEON-C, and Scalar-C (incl. multi-start Heston LM).
 10. Single consistent forward per Deribit expiry + strict manifest (no duplicate keys / extra files).
"""

from __future__ import annotations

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

from scripts.fetch_data import _json_loads_no_duplicates
from silicon.protocol import (
    EXIT_ALIAS_ERR,
    EXIT_BAD_ARGS,
    EXIT_BAD_HEADER,
    EXIT_DOMAIN_ERR,
    EXIT_IO_READ,
    EXIT_IO_WRITE,
    EXIT_MMAP_FAIL,
    EXIT_NONFINITE_OUT,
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


def _load_oracle() -> dict:
    return json.loads((ROOT / "data" / "oracle_reference.json").read_text(encoding="utf-8"))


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
def test_deterministic_exit_codes_1_through_8_and_toctou_aliasing(exe: pathlib.Path, tmp_path: pathlib.Path) -> None:
    # 1. EXIT_BAD_ARGS (1)
    assert subprocess.run([str(exe)], check=False).returncode == EXIT_BAD_ARGS

    # 2. EXIT_IO_READ (2) on missing input
    assert subprocess.run([str(exe), str(tmp_path / "missing.in"), str(tmp_path / "out.bin")], check=False).returncode == EXIT_IO_READ

    # 3. EXIT_BAD_HEADER (3) on corrupt magic
    bad_hdr = tmp_path / "bad_hdr.in"
    bad_hdr.write_bytes(b"NOPE" + b"\x00" * 60)
    assert subprocess.run([str(exe), str(bad_hdr), str(tmp_path / "out.bin")], check=False).returncode == EXIT_BAD_HEADER

    valid_in = tmp_path / "valid.in"
    payload = pack_sabr_eval_input(
        np.array([1500.0, 1600.0]), forward=1568.45, maturity=0.145, rate=0.0006, alpha=7.1, beta=0.5, rho=-0.7, nu=1.5
    )
    valid_in.write_bytes(payload)
    orig_sha = hashlib.sha256(payload).hexdigest()

    # 5. EXIT_IO_WRITE (5) on unwritable/nonexistent directory and directory path
    assert subprocess.run([str(exe), str(valid_in), str(tmp_path / "no_dir" / "out.bin")], check=False).returncode == EXIT_IO_WRITE
    assert subprocess.run([str(exe), str(valid_in), str(tmp_path)], check=False).returncode == EXIT_IO_WRITE

    # 6. EXIT_MMAP_FAIL (6) on oversized Mode 2 output request (> 256 MiB allocation cap)
    nk_big, np_big = 4096, 8192  # 4096 * 8192 * 8 = 268 MiB > 256 MiB cap (input is only 426 KiB!)
    big_in = tmp_path / "big_m2.in"
    big_in.write_bytes(
        pack_heston_grid_input(
            forward=100.0, maturity=0.5, rate=0.01,
            strikes=np.linspace(80.0, 120.0, nk_big), market_prices=np.ones(nk_big), weights=np.ones(nk_big),
            v0=np.full(np_big, 0.04), kappa=np.full(np_big, 2.0), theta=np.full(np_big, 0.04),
            sigma_v=np.full(np_big, 0.5), rho=np.full(np_big, -0.5), flags=0,
        )
    )
    assert subprocess.run([str(exe), str(big_in), str(tmp_path / "big.out")], check=False).returncode == EXIT_MMAP_FAIL

    # 7. EXIT_ALIAS_ERR (7) on identical path, hardlink, AND symlink, without truncating input!
    assert subprocess.run([str(exe), str(valid_in), str(valid_in)], check=False).returncode == EXIT_ALIAS_ERR
    assert hashlib.sha256(valid_in.read_bytes()).hexdigest() == orig_sha

    hardlink = tmp_path / "hardlink.in"
    os.link(valid_in, hardlink)
    assert subprocess.run([str(exe), str(valid_in), str(hardlink)], check=False).returncode == EXIT_ALIAS_ERR
    assert hashlib.sha256(valid_in.read_bytes()).hexdigest() == orig_sha

    symlink = tmp_path / "symlink.in"
    os.symlink(valid_in, symlink)
    assert subprocess.run([str(exe), str(valid_in), str(symlink)], check=False).returncode == EXIT_ALIAS_ERR
    assert hashlib.sha256(valid_in.read_bytes()).hexdigest() == orig_sha

    # 8. EXIT_NONFINITE_OUT (8) across ALL FOUR compute modes (0..3) via finite inputs causing overflow!
    ov0 = tmp_path / "ov0.in"
    ov0.write_bytes(
        pack_sabr_eval_input(np.array([100.0]), forward=100.0, maturity=1e100, rate=0.0, alpha=1e150, beta=1.0, rho=0.0, nu=1e100, dk_fd=1.0)
    )
    assert subprocess.run([str(exe), str(ov0), str(tmp_path / "ov0.out")], check=False).returncode == EXIT_NONFINITE_OUT

    ov1 = tmp_path / "ov1.in"
    ov1.write_bytes(
        pack_sabr_calib_input(
            [{"forward": 100.0, "maturity": 1e308, "rate": 0.0, "beta": 0.0, "alpha0": 50.0, "rho0": 0.0, "nu0": 5.0, "dk_fd": 1.0,
              "strikes": np.array([95.0, 105.0]), "iv_mkt": np.array([0.2, 0.2]), "weights": np.array([1.0, 1.0])}],
            max_iter=1,
        )
    )
    assert subprocess.run([str(exe), str(ov1), str(tmp_path / "ov1.out")], check=False).returncode == EXIT_NONFINITE_OUT

    ov2 = tmp_path / "ov2.in"
    ov2.write_bytes(
        pack_heston_grid_input(
            forward=1e308, maturity=1.0, rate=-1000.0,
            strikes=np.array([1e308, 1e308]), market_prices=np.array([1.0, 1.0]), weights=np.array([1.0, 1.0]),
            v0=np.array([0.04]), kappa=np.array([2.0]), theta=np.array([0.04]), sigma_v=np.array([0.5]), rho=np.array([-0.5]),
        )
    )
    assert subprocess.run([str(exe), str(ov2), str(tmp_path / "ov2.out")], check=False).returncode == EXIT_NONFINITE_OUT

    ov3 = tmp_path / "ov3.in"
    ov3.write_bytes(
        pack_heston_calib_input(
            forward=1e308, maturity=1.0, rate=-1000.0,
            strikes=np.array([1e308, 1e308]), market_prices=np.array([1.0, 1.0]), weights=np.array([1.0, 1.0]),
            starts=np.array([[0.04, 2.0, 0.04, 0.5, -0.5]]), max_iter=1,
        )
    )
    assert subprocess.run([str(exe), str(ov3), str(tmp_path / "ov3.out")], check=False).returncode == EXIT_NONFINITE_OUT


@pytest.mark.parametrize("exe", [BIN_ARM64, BIN_NEON_C, BIN_SCALAR_C], ids=["arm64", "neon_c", "scalar_c"])
def test_sabr_negative_iv_and_zero_weights_rejected(exe: pathlib.Path, tmp_path: pathlib.Path) -> None:
    # Astra C#2 exact regression: F=K=100, T=5, alpha=0.2, beta=1, rho=-0.95, nu=3 -> sigma=-0.2078125!
    neg_sabr = tmp_path / "neg_sabr.in"
    neg_sabr.write_bytes(
        pack_sabr_eval_input(
            np.array([100.0]), forward=100.0, maturity=5.0, rate=0.0,
            alpha=0.2, beta=1.0, rho=-0.95, nu=3.0, dk_fd=0.5,
        )
    )
    assert subprocess.run([str(exe), str(neg_sabr), str(tmp_path / "neg_sabr.out")], check=False).returncode == EXIT_DOMAIN_ERR

    # Astra M#8 exact regression: all-zero calibration weights (sum(w) == 0) in Modes 1, 2, 3 -> EXIT_DOMAIN_ERR!
    zw1 = tmp_path / "zw1.in"
    zw1.write_bytes(
        pack_sabr_calib_input(
            [{"forward": 100.0, "maturity": 1.0, "rate": 0.0, "beta": 1.0, "alpha0": 0.2, "rho0": -0.3, "nu0": 0.5,
              "strikes": np.array([95.0, 105.0]), "iv_mkt": np.array([0.2, 0.2]), "weights": np.array([0.0, 0.0])}],
            max_iter=10,
        )
    )
    assert subprocess.run([str(exe), str(zw1), str(tmp_path / "zw1.out")], check=False).returncode == EXIT_DOMAIN_ERR

    zw2 = tmp_path / "zw2.in"
    zw2.write_bytes(
        pack_heston_grid_input(
            forward=100.0, maturity=1.0, rate=0.0,
            strikes=np.array([95.0, 105.0]), market_prices=np.array([8.0, 3.0]), weights=np.array([0.0, 0.0]),
            v0=np.array([0.04]), kappa=np.array([2.0]), theta=np.array([0.04]), sigma_v=np.array([0.5]), rho=np.array([-0.5]),
        )
    )
    assert subprocess.run([str(exe), str(zw2), str(tmp_path / "zw2.out")], check=False).returncode == EXIT_DOMAIN_ERR

    zw3 = tmp_path / "zw3.in"
    zw3.write_bytes(
        pack_heston_calib_input(
            forward=100.0, maturity=1.0, rate=0.0,
            strikes=np.array([95.0, 105.0]), market_prices=np.array([8.0, 3.0]), weights=np.array([0.0, 0.0]),
            starts=np.array([[0.04, 2.0, 0.04, 0.5, -0.5]]), max_iter=10,
        )
    )
    assert subprocess.run([str(exe), str(zw3), str(tmp_path / "zw3.out")], check=False).returncode == EXIT_DOMAIN_ERR


@pytest.mark.parametrize("exe", [BIN_ARM64, BIN_NEON_C, BIN_SCALAR_C], ids=["arm64", "neon_c", "scalar_c"])
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")], ids=["nan", "pos_inf", "neg_inf"])
def test_strict_finiteness_guard_rejects_nan_and_inf_all_modes(exe: pathlib.Path, bad_val: float, tmp_path: pathlib.Path) -> None:
    # Mode 0
    p0 = tmp_path / "m0_bad.in"
    p0.write_bytes(
        pack_sabr_eval_input(
            np.array([1500.0, bad_val]), forward=1568.45, maturity=0.145, rate=0.0006, alpha=7.1, beta=0.5, rho=-0.7, nu=1.5
        )
    )
    assert subprocess.run([str(exe), str(p0), str(tmp_path / "o0.bin")], check=False).returncode == EXIT_DOMAIN_ERR

    # Mode 1
    p1 = tmp_path / "m1_bad.in"
    p1.write_bytes(
        pack_sabr_calib_input(
            [{"forward": 100.0, "maturity": 1.0, "rate": 0.0, "beta": 1.0, "alpha0": 0.2, "rho0": -0.3, "nu0": 0.5,
              "strikes": np.array([95.0, 105.0]), "iv_mkt": np.array([0.2, bad_val]), "weights": np.array([1.0, 1.0])}],
            max_iter=5,
        )
    )
    assert subprocess.run([str(exe), str(p1), str(tmp_path / "o1.bin")], check=False).returncode == EXIT_DOMAIN_ERR

    # Mode 2
    p2 = tmp_path / "m2_bad.in"
    p2.write_bytes(
        pack_heston_grid_input(
            forward=100.0, maturity=0.5, rate=0.01,
            strikes=np.array([95.0, 105.0]), market_prices=np.array([8.0, 3.0]), weights=np.array([1.0, 1.0]),
            v0=np.array([0.04]), kappa=np.array([bad_val]), theta=np.array([0.04]), sigma_v=np.array([0.5]), rho=np.array([-0.5]),
        )
    )
    assert subprocess.run([str(exe), str(p2), str(tmp_path / "o2.bin")], check=False).returncode == EXIT_DOMAIN_ERR

    # Mode 3
    p3 = tmp_path / "m3_bad.in"
    p3.write_bytes(
        pack_heston_calib_input(
            forward=100.0, maturity=0.5, rate=0.01,
            strikes=np.array([95.0, 105.0]), market_prices=np.array([8.0, bad_val]), weights=np.array([1.0, 1.0]),
            starts=np.array([[0.04, 2.0, 0.04, 0.5, -0.5]]), max_iter=5,
        )
    )
    assert subprocess.run([str(exe), str(p3), str(tmp_path / "o3.bin")], check=False).returncode == EXIT_DOMAIN_ERR

    # Mode 4
    p4 = tmp_path / "m4_bad.in"
    p4.write_bytes(pack_ulp_probe_input(np.array([1.0, bad_val]), np.array([1.0, 1.0])))
    assert subprocess.run([str(exe), str(p4), str(tmp_path / "o4.bin")], check=False).returncode == EXIT_DOMAIN_ERR


@pytest.mark.parametrize("exe", [BIN_ARM64, BIN_NEON_C], ids=["arm64", "neon_c"])
def test_direct_binary_ulp_and_edge_cases_vs_50_digit_mpmath(exe: pathlib.Path, tmp_path: pathlib.Path) -> None:
    xs = np.concatenate(
        [
            np.linspace(-12.0, 12.0, 400),
            np.linspace(-500.0, 500.0, 400),
            np.array(
                [5e-324, 1e-315, 1e-310, 1e-308, 1e-100, 0.0, -0.5, -1.0, -1.0, -720.0, -740.0, -746.0, -750.0, 700.0, 710.0, 750.0],
                dtype=np.float64,
            ),
        ]
    )
    ys = np.linspace(-8.0, 8.0, xs.size)
    idx_neg0 = xs.size - 9  # first -1.0
    idx_pos0 = xs.size - 8  # second -1.0
    ys[idx_neg0] = -0.0
    ys[idx_pos0] = +0.0

    in_p = tmp_path / "ulp.in"
    out_p = tmp_path / "ulp.out"
    in_p.write_bytes(pack_ulp_probe_input(xs, ys))
    assert subprocess.run([str(exe), str(in_p), str(out_p)], check=False).returncode == EXIT_OK
    uo = unpack_output(out_p.read_bytes())

    # Exact edge-case verifications directly on binary
    assert float(uo["atan2"][idx_neg0]) == -math.pi
    assert float(uo["atan2"][idx_pos0]) == math.pi

    mp.mp.dps = 50
    for i, (xv, yv) in enumerate(zip(xs, ys, strict=True)):
        x = float(xv)
        y = float(yv)
        if -744.0 <= x <= 709.0:
            assert _ulp_diff(float(uo["exp"][i]), float(mp.exp(mp.mpf(x)))) <= 2
        elif x <= -746.0:
            assert float(uo["exp"][i]) == 0.0
        elif x >= 710.0:
            assert math.isinf(float(uo["exp"][i])) and float(uo["exp"][i]) > 0.0

        if x > 0.0:
            du = _ulp_diff(float(uo["ln"][i]), float(mp.log(mp.mpf(x))))
            assert du <= 2
            if x == 5e-324:
                assert du == 0
        elif x == 0.0:
            assert math.isinf(float(uo["ln"][i])) and float(uo["ln"][i]) < 0.0
        else:
            assert math.isnan(float(uo["ln"][i]))
        if abs(x) <= 500.0:
            assert _ulp_diff(float(uo["sin"][i]), float(mp.sin(mp.mpf(x)))) <= 2
            assert _ulp_diff(float(uo["cos"][i]), float(mp.cos(mp.mpf(x)))) <= 2
        ref_at = math.atan2(y, x) if (y == 0.0 and x < 0.0) else float(mp.atan2(mp.mpf(y), mp.mpf(x)))
        assert _ulp_diff(float(uo["atan2"][i]), ref_at) <= 2
        if abs(x) <= 12.0:
            max_cdf_ulp = 4 if exe == BIN_ARM64 else 5
            assert _ulp_diff(float(uo["norm_cdf"][i]), float(0.5 * mp.erfc(-mp.mpf(x) / mp.sqrt(2)))) <= max_cdf_ulp


def test_sabr_class_a_parity_near_atm_and_exact_bl_arbitrage(tmp_path: pathlib.Path) -> None:
    oracle = _load_oracle()
    # Class A parity (< 1e-13) vs 50-digit mpmath across ATM, |F/K-1|=1e-10, |z|=1.1e-4, |z|=5e-3 (rho=+0.95), beta=0,0.5,1
    for exe in (BIN_ARM64, BIN_NEON_C, BIN_SCALAR_C):
        for case in oracle["sabr_mpmath_cases"]:
            in_p = tmp_path / f"sabr_{exe.name}_{case['name']}.in"
            out_p = tmp_path / f"sabr_{exe.name}_{case['name']}.out"
            in_p.write_bytes(
                pack_sabr_eval_input(
                    np.array([case["K"]]),
                    forward=case["F"], maturity=case["T"], rate=0.001,
                    alpha=case["alpha"], beta=case["beta"], rho=case["rho"], nu=case["nu"], dk_fd=0.5,
                )
            )
            assert subprocess.run([str(exe), str(in_p), str(out_p)], check=False).returncode == EXIT_OK
            o = unpack_output(out_p.read_bytes())
            err = abs(float(o["sigma"][0]) - float(case["mpmath_50d_iv"]))
            assert err < 1e-13, f"SABR {exe.name} case {case['name']} err={err:.3e}"

    # Tight Breeden-Litzenberger negative-density arbitrage detection matching README (68/196, min -0.0180)
    ks = np.linspace(5.0, 200.0, 196)
    bl_in = tmp_path / "bl.in"
    bl_out = tmp_path / "bl.out"
    bl_in.write_bytes(
        pack_sabr_eval_input(ks, forward=100.0, maturity=5.0, rate=0.02, alpha=2.5, beta=0.5, rho=-0.75, nu=1.10, dk_fd=0.25)
    )
    assert subprocess.run([str(BIN_ARM64), str(bl_in), str(bl_out)], check=False).returncode == EXIT_OK
    bo = unpack_output(bl_out.read_bytes())
    assert bo["n_aux0"] == 68, f"Expected exact 68 negative-density flags, got {bo['n_aux0']}"
    assert abs(float(np.min(bo["bl_density"])) - (-0.0180166255)) < 1e-5


def test_heston_little_trap_price_relative_parity_and_binary_continuity(tmp_path: pathlib.Path) -> None:
    oracle = _load_oracle()
    # 1. TRUE price-relative AND forward-relative parity across ALL 13 oracle cases (core 8 + BTC sv=4 + SPX m3820)
    for case in oracle["heston_ql_scipy_cases"]:
        in_p = tmp_path / f"h_{case['name']}.in"
        out_p = tmp_path / f"h_{case['name']}.out"
        in_p.write_bytes(
            pack_heston_grid_input(
                forward=case["F"], maturity=case["T"], rate=case["r"],
                strikes=np.array([case["K"]]), market_prices=np.array([case["scipy_quad_price"]]), weights=np.array([1.0]),
                v0=np.array([case["v0"]]), kappa=np.array([case["kappa"]]), theta=np.array([case["theta"]]),
                sigma_v=np.array([case["sigma_v"]]), rho=np.array([case["rho"]]), flags=0,
            )
        )
        assert subprocess.run([str(BIN_ARM64), str(in_p), str(out_p)], check=False).returncode == EXIT_OK
        o = unpack_output(out_p.read_bytes())
        p_arm = float(o["prices"][0, 0])
        assert p_arm > 0.0, f"Non-positive Heston price on {case['name']}: {p_arm}"
        ref_sc = float(case["scipy_quad_price"])
        ref_ql = float(case["quantlib_price"])
        prel_sc = abs(p_arm - ref_sc) / ref_sc
        prel_ql = abs(p_arm - ref_ql) / ref_ql
        frel_sc = abs(p_arm - ref_sc) / float(case["F"])
        if case["group"] == "core":
            assert prel_sc < 1e-11, f"Heston core {case['name']} price_rel_sc={prel_sc:.3e}"
            assert prel_ql < 1e-11, f"Heston core {case['name']} price_rel_ql={prel_ql:.3e}"
        elif case["group"] == "btc_sv4_wing":
            assert prel_sc < 1e-8, f"Heston BTC sv=4 {case['name']} price_rel_sc={prel_sc:.3e}"
            assert frel_sc < 1e-9, f"Heston BTC sv=4 {case['name']} fwd_rel_sc={frel_sc:.3e}"
        else:
            # Extreme slow-decay tail m3820 K=1790 (true price +0.000137381): matches +0.000137 cleanly!
            assert prel_sc < 5e-3, f"Heston tail {case['name']} price_rel_sc={prel_sc:.3e}"
            assert frel_sc < 1e-9, f"Heston tail {case['name']} fwd_rel_sc={frel_sc:.3e}"

    # 2. Direct binary Heston Little Trap branch-cut continuity across long maturities T in [0.05, 5.0]
    # (Naive Heston jumps catastrophically for T > 1.5 at high sigma_v; Little Trap stays strictly monotone & smooth!)
    maturities = np.linspace(0.05, 5.0, 20)
    prices_t = []
    for idx, tm in enumerate(maturities):
        pi = tmp_path / f"cont_{idx}.in"
        po = tmp_path / f"cont_{idx}.out"
        pi.write_bytes(
            pack_heston_grid_input(
                forward=100.0, maturity=float(tm), rate=0.0,
                strikes=np.array([100.0]), market_prices=np.array([10.0]), weights=np.array([1.0]),
                v0=np.array([0.04]), kappa=np.array([1.5]), theta=np.array([0.05]),
                sigma_v=np.array([1.2]), rho=np.array([-0.8]), flags=0,
            )
        )
        assert subprocess.run([str(BIN_ARM64), str(pi), str(po)], check=False).returncode == EXIT_OK
        prices_t.append(float(unpack_output(po.read_bytes())["prices"][0, 0]))
    diffs = np.diff(prices_t)
    assert np.all(diffs > 0.0), f"Non-monotone Heston call prices across T (branch cut?): {prices_t}"
    assert np.all(np.diff(diffs) < 0.0), f"Non-concave ATM call prices across T (discontinuity?): {diffs}"

    # 3. ZERO negative European call prices across ALL 730,000 valuations of the SPX 5,000 x 146 grid!
    spx = pd.read_csv(ROOT / "data" / "sp500_2013_06_24_smile.csv")
    F_spx, T_spx, r_spx = float(spx["forward"].iloc[0]), float(spx["maturity"].iloc[0]), float(spx["rate"].iloc[0])
    K_spx = spx["strike"].to_numpy(dtype=np.float64)
    C_spx = spx["call_equiv_price"].to_numpy(dtype=np.float64)
    rng = np.random.default_rng(2026)
    N_P = 5000
    g_in = tmp_path / "grid730k.in"
    g_out = tmp_path / "grid730k.out"
    g_in.write_bytes(
        pack_heston_grid_input(
            forward=F_spx, maturity=T_spx, rate=r_spx, strikes=K_spx, market_prices=C_spx, weights=np.ones_like(K_spx),
            v0=rng.uniform(0.015, 0.08, N_P), kappa=rng.uniform(0.5, 8.0, N_P),
            theta=rng.uniform(0.02, 0.09, N_P), sigma_v=rng.uniform(0.2, 1.5, N_P),
            rho=rng.uniform(-0.95, -0.2, N_P), flags=0,
        )
    )
    assert subprocess.run([str(BIN_ARM64), str(g_in), str(g_out)], check=False).returncode == EXIT_OK
    g_prices = unpack_output(g_out.read_bytes())["prices"]
    assert int(np.sum(g_prices < 0.0)) == 0, f"Negative Heston prices detected: min={g_prices.min()}"


def test_three_way_parity_on_real_spx_and_deribit_smiles(tmp_path: pathlib.Path) -> None:
    oracle = _load_oracle()
    spx = pd.read_csv(ROOT / "data" / "sp500_2013_06_24_smile.csv")
    F = float(spx["forward"].iloc[0])
    T = float(spx["maturity"].iloc[0])
    r = float(spx["rate"].iloc[0])
    K = spx["strike"].to_numpy(dtype=np.float64)
    iv = spx["market_iv"].to_numpy(dtype=np.float64)
    C = spx["call_equiv_price"].to_numpy(dtype=np.float64)
    w = np.ones_like(K)

    # Mode 1: SABR LM parity + equal iteration count across all 3 engines + independent SciPy oracle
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
    ref_sabr = oracle["sabr_calib_scipy"]["spx_beta_0_5"]
    for nm in ("arm64", "neon_c", "scalar_c"):
        s = outs1[nm]["summary"][0]
        assert abs(float(s[0]) - ref_sabr["alpha"]) < 1e-4
        assert abs(float(s[1]) - ref_sabr["rho"]) < 1e-4
        assert abs(float(s[2]) - ref_sabr["nu"]) < 1e-4
        assert abs(float(s[3]) - ref_sabr["rmse_iv"]) < 1e-6
    assert int(outs1["arm64"]["summary"][0, 5]) == int(outs1["neon_c"]["summary"][0, 5]) == int(outs1["scalar_c"]["summary"][0, 5])

    # Mode 2: Heston 3-way parity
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

    # Mode 3: Multi-start (3 distinct starts!) Heston LM 3-way parity asserting BOTH neon_c AND scalar_c!
    st = np.array(
        [
            [0.04, 3.0, 0.04, 0.8, -0.7],
            [0.025, 6.0, 0.05, 1.2, -0.8],
            [0.05, 1.5, 0.03, 0.5, -0.6],
        ],
        dtype=np.float64,
    )
    in3 = tmp_path / "m3.in"
    in3.write_bytes(
        pack_heston_calib_input(forward=F, maturity=T, rate=r, strikes=K, market_prices=C, weights=w, starts=st, max_iter=25)
    )
    outs3 = {}
    for nm, exe in [("arm64", BIN_ARM64), ("neon_c", BIN_NEON_C), ("scalar_c", BIN_SCALAR_C)]:
        op = tmp_path / f"m3_{nm}.out"
        assert subprocess.run([str(exe), str(in3), str(op)], check=False).returncode == EXIT_OK
        outs3[nm] = unpack_output(op.read_bytes())
    assert np.max(np.abs(outs3["arm64"]["summary"][:, 5] - outs3["neon_c"]["summary"][:, 5])) < 1e-6
    assert np.max(np.abs(outs3["arm64"]["summary"][:, 5] - outs3["scalar_c"]["summary"][:, 5])) < 1e-6
    assert np.max(np.abs(outs3["arm64"]["prices"] - outs3["neon_c"]["prices"])) / F < 1e-6


def test_deribit_consistent_forward_per_expiry_and_strict_manifest() -> None:
    deribit = pd.read_csv(ROOT / "data" / "deribit_btc_smiles.csv")
    assert deribit["expiry_label"].nunique() == 3
    for _exp, grp in deribit.groupby("expiry_label"):
        assert grp["maturity"].nunique() == 1
        assert grp["expiry_utc"].nunique() == 1
        assert grp["underlying_index"].nunique() == 1
        # Strictly ONE consistent canonical forward per expiry (eliminating mixed-forward inconsistency!)
        assert grp["forward"].nunique() == 1
        fwd = float(grp["forward"].iloc[0])
        is_call = grp["option_type"] == "C"
        expected_fwd_eq = grp["mark_price_coin"] * fwd
        expected_call_eq = np.where(is_call, expected_fwd_eq, expected_fwd_eq + (fwd - grp["strike"]))
        assert np.max(np.abs(grp["forward_equiv_usd"] - expected_fwd_eq)) < 1e-10
        assert np.max(np.abs(grp["call_equiv_usd"] - expected_call_eq)) < 1e-10

    # Duplicate JSON key guard fails closed
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        _json_loads_no_duplicates('{"a": 1, "a": 2}')

    # Read-only manifest + exact physical disk-set verification
    r = subprocess.run(
        ["python3", str(ROOT / "scripts" / "fetch_data.py"), "--verify", "--require-receipts"],
        check=False, capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stderr
