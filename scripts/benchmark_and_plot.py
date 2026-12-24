#!/usr/bin/env python3
"""Interleaved multi-rep benchmark suite + dark-mode chart generator for smile-silicon.

Measures compute-only hardware CNTVCT_EL0 / CNTFRQ_EL0 timings across:
  - Raw ARM64+NEON Mach-O (`dist/smile_arm64`, zero libc/libm)
  - Matched Fair NEON-C (`baselines/c/smile_c_simd`, `-O3 -mcpu=native`)
  - Matched Scalar-C (`baselines/c/smile_c`, `-O3 -fno-tree-vectorize -fno-slp-vectorize`)
  - Python + QuantLib (`QuantLib.AnalyticHestonEngine`) & Python + SciPy (`scipy.optimize`/`quad`)

Records ALL 3 compiled binary SHA-256 hashes, live CNTFRQ_EL0 per binary, direct binary ULP
measurements, SPX & Deribit individual-expiry calibration fits, and generates
`assets/smile_benchmark.png` directly from `data/benchmark_results.json`.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import pathlib
import platform
import re
import struct
import subprocess
import tempfile
import time

import matplotlib
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np
import pandas as pd
import QuantLib as ql
from scipy import optimize
from scipy.stats import norm

from silicon.protocol import (
    pack_heston_calib_input,
    pack_heston_grid_input,
    pack_sabr_calib_input,
    pack_sabr_eval_input,
    pack_ulp_probe_input,
    unpack_output,
)

matplotlib.use("Agg")

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ASSETS_DIR = ROOT / "assets"

BIN_ARM64 = ROOT / "dist" / "smile_arm64"
BIN_NEON_C = ROOT / "baselines" / "c" / "smile_c_simd"
BIN_SCALAR_C = ROOT / "baselines" / "c" / "smile_c"


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ulp_diff(a: float, b: float) -> int:
    if math.isnan(a) and math.isnan(b):
        return 0
    if a == b:
        return 0
    ua = struct.unpack("<Q", struct.pack("<d", a))[0]
    ub = struct.unpack("<Q", struct.pack("<d", b))[0]
    ia = ua if ua < (1 << 63) else -(ua & ((1 << 63) - 1))
    ib = ub if ub < (1 << 63) else -(ub & ((1 << 63) - 1))
    return abs(ia - ib)


def inspect_arm64_binary() -> dict:
    dis = subprocess.check_output(["otool", "-tvj", str(BIN_ARM64)], text=True)
    lines = [ln for ln in dis.splitlines() if "\t" in ln]
    neon_count = sum(1 for ln in lines if ".2d" in ln or ".16b" in ln)
    mov_sp = sum(1 for ln in lines if re.search(r"(^|\s)mov\s+x\d+,\s*sp($|\s)", ln))
    any_xzr = sum(1 for ln in lines if re.search(r"(^|[^a-zA-Z0-9_])[xw]zr([^a-zA-Z0-9_]|$)", ln))
    any_x18 = sum(1 for ln in lines if re.search(r"(^|[^a-zA-Z0-9_])[xw]18([^a-zA-Z0-9_]|$)", ln))
    bad_sp = sum(
        1
        for ln in lines
        if re.search(r"(^|[^a-zA-Z0-9_])sp([^a-zA-Z0-9_]|$)", ln)
        and not re.search(r"(add|sub)\s+sp,\s*sp,\s*#|\[sp(,|\])|add\s+x\d+,\s*sp,\s*#", ln)
    )
    bad_long = sum(1 for ln in lines if "\t.long\t" in ln)
    return {
        "instruction_count": len(lines),
        "neon_simd_count": neon_count,
        "mov_sp": mov_sp,
        "any_xzr": any_xzr,
        "any_x18": any_x18,
        "bad_sp": bad_sp,
        "bad_long": bad_long,
    }


def measure_direct_ulp(td: pathlib.Path) -> dict:
    xs = np.concatenate(
        [
            np.linspace(-12.0, 12.0, 600),
            np.linspace(-500.0, 500.0, 600),
            np.array(
                [
                    5e-324, 1e-315, 1e-310, 1e-308, 1e-200, 1e-50, 0.5, 1.0, 2.0,
                    0.0, -1.0, -1.0, -720.0, -740.0, -746.0, -750.0, 700.0, 710.0, 750.0,
                ],
                dtype=np.float64,
            ),
        ]
    )
    ys = np.linspace(-9.0, 9.0, xs.size)
    # Explicitly test IEEE-754 signed-zero atan2(-0.0, -1.0) == -pi and atan2(+0.0, -1.0) == +pi
    idx_neg0 = xs.size - 9  # corresponds to first -1.0 in special array
    idx_pos0 = xs.size - 8  # corresponds to second -1.0 in special array
    ys[idx_neg0] = -0.0
    ys[idx_pos0] = +0.0

    in_p = td / "ulp.in"
    out_p = td / "ulp.out"
    in_p.write_bytes(pack_ulp_probe_input(xs, ys))
    subprocess.run([str(BIN_ARM64), str(in_p), str(out_p)], check=True)
    uo = unpack_output(out_p.read_bytes())

    mp.mp.dps = 50
    max_u = {"exp_2d": 0, "ln_2d": 0, "sin_2d": 0, "cos_2d": 0, "atan2_2d": 0, "norm_cdf_2d": 0}
    subnormal_ln_ulp = 0
    subnormal_5e324_ulp = 0
    neg_ln_nan_ok = True
    zero_ln_neginf_ok = True
    underflow_746_zero_ok = True
    overflow_710_inf_ok = True
    for i, (xv, yv) in enumerate(zip(xs, ys, strict=True)):
        x = float(xv)
        y = float(yv)
        if -744.0 <= x <= 709.0:
            max_u["exp_2d"] = max(max_u["exp_2d"], ulp_diff(float(uo["exp"][i]), float(mp.exp(mp.mpf(x)))))
        elif x <= -746.0:
            underflow_746_zero_ok = underflow_746_zero_ok and (float(uo["exp"][i]) == 0.0)
        elif x >= 710.0:
            overflow_710_inf_ok = overflow_710_inf_ok and (math.isinf(float(uo["exp"][i])) and float(uo["exp"][i]) > 0.0)

        if x > 0.0:
            du = ulp_diff(float(uo["ln"][i]), float(mp.log(mp.mpf(x))))
            max_u["ln_2d"] = max(max_u["ln_2d"], du)
            if x < 2.2250738585072014e-308:
                subnormal_ln_ulp = max(subnormal_ln_ulp, du)
            if x == 5e-324:
                subnormal_5e324_ulp = du
        elif x == 0.0:
            zero_ln_neginf_ok = zero_ln_neginf_ok and (math.isinf(float(uo["ln"][i])) and float(uo["ln"][i]) < 0.0)
        else:
            neg_ln_nan_ok = neg_ln_nan_ok and math.isnan(float(uo["ln"][i]))
        if abs(x) <= 500.0:
            max_u["sin_2d"] = max(max_u["sin_2d"], ulp_diff(float(uo["sin"][i]), float(mp.sin(mp.mpf(x)))))
            max_u["cos_2d"] = max(max_u["cos_2d"], ulp_diff(float(uo["cos"][i]), float(mp.cos(mp.mpf(x)))))
        ref_at = math.atan2(y, x) if (y == 0.0 and x < 0.0) else float(mp.atan2(mp.mpf(y), mp.mpf(x)))
        max_u["atan2_2d"] = max(max_u["atan2_2d"], ulp_diff(float(uo["atan2"][i]), ref_at))
        if abs(x) <= 12.0:
            max_u["norm_cdf_2d"] = max(
                max_u["norm_cdf_2d"],
                ulp_diff(float(uo["norm_cdf"][i]), float(0.5 * mp.erfc(-mp.mpf(x) / mp.sqrt(2)))),
            )
    atan2_neg0_ok = (float(uo["atan2"][idx_neg0]) == -math.pi) and (float(uo["atan2"][idx_pos0]) == math.pi)
    return {
        "n_probes": int(xs.size),
        "max_ulp_vs_mpmath_50d": max_u,
        "subnormal_ln_max_ulp": subnormal_ln_ulp,
        "subnormal_5e324_ln_ulp": subnormal_5e324_ulp,
        "ln_zero_is_neg_inf": zero_ln_neginf_ok,
        "ln_negative_is_nan": neg_ln_nan_ok,
        "exp_underflow_746_is_zero": underflow_746_zero_ok,
        "exp_overflow_710_is_pos_inf": overflow_710_inf_ok,
        "atan2_neg0_neg1_is_neg_pi": atan2_neg0_ok,
    }


def run_interleaved_native(in_bytes: bytes, td: pathlib.Path, reps: int = 9) -> dict:
    in_p = td / "bench.in"
    in_p.write_bytes(in_bytes)
    engines = [("arm64", BIN_ARM64), ("neon_c", BIN_NEON_C), ("scalar_c", BIN_SCALAR_C)]
    # Warmup
    for name, exe in engines:
        subprocess.run([str(exe), str(in_p), str(td / f"warm_{name}.out")], check=True)

    ns_map: dict[str, list[int]] = {name: [] for name, _ in engines}
    cntfrq_map: dict[str, int] = {}
    last_out: dict[str, dict] = {}
    for rep in range(reps):
        order = engines[rep % 3 :] + engines[: rep % 3]
        for name, exe in order:
            out_p = td / f"run_{name}.out"
            subprocess.run([str(exe), str(in_p), str(out_p)], check=True)
            o = unpack_output(out_p.read_bytes())
            ns_map[name].append(int(o["elapsed_ns"]))
            cntfrq_map[name] = int(o["cntfrq_hz"])
            last_out[name] = o

    summary = {}
    for name, _ in engines:
        arr = np.array(ns_map[name], dtype=np.float64)
        summary[name] = {
            "median_ns": float(np.median(arr)),
            "median_ms": float(np.median(arr) / 1e6),
            "min_ms": float(np.min(arr) / 1e6),
            "p95_ms": float(np.percentile(arr, 95) / 1e6),
            "cntfrq_hz": cntfrq_map[name],
            "reps": reps,
        }
    return {"timings": summary, "outputs": last_out}


def bench_python_sabr_calib_20x(F: float, T: float, beta: float, K: np.ndarray, iv: np.ndarray) -> float:
    """Measure Python + SciPy `least_squares` time for 20 SABR calibrations (median of 3)."""
    omb = 1.0 - beta
    y = np.log(F / K)
    fk_pow = (F * K) ** (0.5 * omb)
    a_den = 1.0 + (omb ** 2 / 24.0) * y ** 2 + (omb ** 4 / 1920.0) * y ** 4

    def res_fn(p: np.ndarray) -> np.ndarray:
        a, rh, nu = float(p[0]), float(p[1]), float(p[2])
        z = (nu / a) * fk_pow * y
        zx = np.where(
            np.abs(z) < 1e-4,
            1.0 / (1.0 + z * (0.5 * rh + z * ((3.0 * rh ** 2 - 1.0) / 6.0 + z * (rh * (5.0 * rh ** 2 - 3.0) / 8.0)))),
            z / np.log((np.sqrt(1.0 - 2.0 * rh * z + z ** 2) + z - rh) / (1.0 - rh)),
        )
        c1 = (omb ** 2 * a ** 2) / (24.0 * fk_pow ** 2)
        c2 = 0.25 * rh * beta * nu * a / fk_pow
        c3 = ((2.0 - 3.0 * rh ** 2) / 24.0) * nu ** 2
        return (a / (fk_pow * a_den)) * zx * (1.0 + T * (c1 + c2 + c3)) - iv

    times_ms = []
    for _ in range(3):
        t0 = time.perf_counter_ns()
        for _b in range(20):
            optimize.least_squares(
                res_fn, x0=np.array([8.0, -0.6, 1.0]), bounds=([1e-6, -0.999, 1e-6], [100.0, 0.999, 10.0])
            )
        t1 = time.perf_counter_ns()
        times_ms.append((t1 - t0) / 1e6)
    return float(np.median(times_ms))


def bench_quantlib_heston_grid(
    F: float, days: int, r: float, K: np.ndarray, v0: np.ndarray, ka: np.ndarray, th: np.ndarray, sv: np.ndarray, rh: np.ndarray,
    n_sample: int = 50,
    quad_order: int = 160,
) -> dict:
    """Measure QuantLib `AnalyticHestonEngine` (160-pt Gauss-Laguerre, matching our 160-node count)
    on `n_sample` models x len(K) strikes, and explicitly report both measured time and ×100 extrapolation."""
    today = ql.Date(24, 6, 2013)
    ql.Settings.instance().evaluationDate = today
    dc = ql.Actual365Fixed()
    spot_h = ql.QuoteHandle(ql.SimpleQuote(F))
    r_ts = ql.YieldTermStructureHandle(ql.FlatForward(today, r, dc))
    q_ts = ql.YieldTermStructureHandle(ql.FlatForward(today, r, dc))
    ex = ql.EuropeanExercise(today + days)
    opts = [ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Call, float(k)), ex) for k in K]

    times_ms = []
    for _ in range(3):
        t0 = time.perf_counter_ns()
        for p in range(n_sample):
            proc = ql.HestonProcess(
                r_ts, q_ts, spot_h, float(v0[p]), float(ka[p]), float(th[p]), float(sv[p]), float(rh[p])
            )
            eng = ql.AnalyticHestonEngine(ql.HestonModel(proc), quad_order)
            for opt in opts:
                opt.setPricingEngine(eng)
                _ = opt.NPV()
        t1 = time.perf_counter_ns()
        times_ms.append((t1 - t0) / 1e6)
    med_sample_ms = float(np.median(times_ms))
    scale = len(v0) / n_sample
    return {
        "n_models_measured": n_sample,
        "extrapolation_factor": int(scale),
        "measured_ms": med_sample_ms,
        "scaled_5000_ms": med_sample_ms * scale,
        "quadrature_order": quad_order,
    }


def _bs76_iv_from_call(F: float, K: float, T: float, r: float, call_p: float) -> float:
    df = math.exp(-r * T)
    intrinsic = df * max(F - K, 0.0)
    if call_p <= intrinsic + 1e-10:
        return float("nan")
    try:
        return float(
            optimize.brentq(
                lambda s: df
                * (
                    F * float(norm.cdf((math.log(F / K) + 0.5 * s * s * T) / (s * math.sqrt(T))))
                    - K * float(norm.cdf((math.log(F / K) - 0.5 * s * s * T) / (s * math.sqrt(T))))
                )
                - call_p,
                1e-5,
                5.0,
                xtol=1e-11,
            )
        )
    except ValueError:
        return float("nan")


def plot_dark_mode_chart(receipt: dict, spx_plot: dict, deribit_plots: list[dict], bl_stress: dict) -> None:
    """Generate publication-grade 4-panel dark-mode chart strictly from measured benchmark data."""
    plt.rcParams.update(
        {
            "figure.facecolor": "#0b0f17",
            "axes.facecolor": "#111827",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#e2e8f0",
            "text.color": "#f8fafc",
            "xtick.color": "#94a3b8",
            "ytick.color": "#94a3b8",
            "grid.color": "#1e293b",
            "grid.linewidth": 0.8,
            "font.family": "DejaVu Sans",
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=180)
    fig.patch.set_facecolor("#0b0f17")

    # Panel A: SPX 2013-06-24 Smile (Market vs SABR vs Heston)
    ax = axes[0, 0]
    ax.scatter(
        spx_plot["K"], np.array(spx_plot["iv_mkt"]) * 100.0, s=16, color="#94a3b8", alpha=0.85, label="Cboe SPX OTM Mid IV", zorder=3
    )
    ax.plot(
        spx_plot["K"], np.array(spx_plot["iv_sabr"]) * 100.0, color="#38bdf8", lw=2.2,
        label=f"Hagan SABR (β=0.5, RMSE={receipt['market_fits']['spx']['sabr']['rmse_iv_bps']:.1f} bps)", zorder=4,
    )
    ax.plot(
        spx_plot["K"], np.array(spx_plot["iv_heston"]) * 100.0, color="#f59e0b", lw=2.0, ls="--",
        label=f"Heston Little Trap (RMSE=${receipt['market_fits']['spx']['heston']['rmse_price_usd']:.3f})", zorder=5,
    )
    ax.axvline(spx_plot["F"], color="#475569", lw=1.0, ls=":", label=f"Forward F={spx_plot['F']:.1f}")
    ax.set_title("A. Cboe SPX Smile (2013-06-24, 53d, 146 OTM Strikes)", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("Strike K (Index Points)")
    ax.set_ylabel("Black-76 Implied Volatility (%)")
    ax.grid(True, alpha=0.5)
    ax.legend(frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=8.5, loc="upper right")

    # Panel B: Deribit BTC Individual-Expiry Smiles (ZERO multi-expiry pooling, ZERO clipped points!)
    ax = axes[0, 1]
    palette = ["#38bdf8", "#f59e0b", "#a78bfa"]
    max_mny = 1.0
    for idx, dp in enumerate(deribit_plots):
        col = palette[idx % len(palette)]
        mny = np.array(dp["K"]) / dp["F"]
        max_mny = max(max_mny, float(np.max(mny)))
        ax.scatter(mny, np.array(dp["iv_mkt"]) * 100.0, s=14, color=col, alpha=0.45)
        ax.plot(
            mny, np.array(dp["iv_sabr"]) * 100.0, color=col, lw=2.0,
            label=f"{dp['expiry']} ({dp['days']:.0f}d, {len(dp['K'])} strikes, ν={dp['nu']:.2f}, RMSE={dp['rmse_bps']:.0f} bps)",
        )
    ax.axvline(1.0, color="#475569", lw=1.0, ls=":")
    ax.set_title("B. Deribit BTC Individual-Expiry Smiles (1 Forward/Expiry, Zero Clipping)", fontsize=11.0, fontweight="bold", pad=10)
    ax.set_xlabel("Forward Moneyness K / F")
    ax.set_ylabel("Black-76 Implied Volatility (%)")
    ax.set_xlim(0.20, max_mny * 1.05)
    ax.grid(True, alpha=0.5)
    ax.legend(frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=8.0, loc="upper center")

    # Panel C: Interleaved Compute-Only Benchmark Shootout (ms, log scale)
    ax = axes[1, 0]
    b = receipt["benchmarks"]
    arm_kib = receipt["binaries"]["arm64"]["size_bytes"] / 1024.0
    labels = [
        "SABR LM Calib\n(20× SPX, 146 strikes)",
        "Heston 5,000×146\n(730k Prices, 160-pt)",
        "Heston 5-Start LM\n(146 strikes, 160-pt)",
    ]
    arm_ms = [
        b["mode1_sabr_calib_20x"]["arm64"]["median_ms"],
        b["mode2_heston_5000x146"]["arm64"]["median_ms"],
        b["mode3_heston_lm_5start"]["arm64"]["median_ms"],
    ]
    nc_ms = [
        b["mode1_sabr_calib_20x"]["neon_c"]["median_ms"],
        b["mode2_heston_5000x146"]["neon_c"]["median_ms"],
        b["mode3_heston_lm_5start"]["neon_c"]["median_ms"],
    ]
    sc_ms = [
        b["mode1_sabr_calib_20x"]["scalar_c"]["median_ms"],
        b["mode2_heston_5000x146"]["scalar_c"]["median_ms"],
        b["mode3_heston_lm_5start"]["scalar_c"]["median_ms"],
    ]
    py_ms = [
        b["mode1_sabr_calib_20x"]["python_scipy_ms"],
        b["mode2_heston_5000x146"]["quantlib_scaled_5000_ms"],
        np.nan,
    ]
    x = np.arange(len(labels))
    w = 0.20
    bars_arm = ax.bar(x - 1.5 * w, arm_ms, w, color="#38bdf8", label=f"Raw ARM64+NEON ({arm_kib:.1f} KiB)")
    bars_nc = ax.bar(x - 0.5 * w, nc_ms, w, color="#22c55e", label="Matched NEON-C (-O3 -mcpu=native)")
    bars_sc = ax.bar(x + 0.5 * w, sc_ms, w, color="#f59e0b", label="Scalar-C (-O3 no-vec)")
    py_x = [x[0] + 1.5 * w, x[1] + 1.5 * w]
    py_v = [py_ms[0], py_ms[1]]
    bars_py = ax.bar(py_x, py_v, w, color="#ef4444", label="SciPy / QuantLib (50-model × 100 extrap.)")

    ax.set_yscale("log")
    for b_idx, bars in enumerate((bars_arm, bars_nc, bars_sc, bars_py)):
        for j, bar in enumerate(bars):
            h = bar.get_height()
            if math.isfinite(h) and h > 0:
                if b_idx == 3 and j == 1:
                    txt = f"{h:,.0f}\n(50×100)"
                else:
                    txt = f"{h:.1f}" if h < 100 else f"{h:,.0f}"
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h * 1.14,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    color="#e2e8f0",
                )
    sp_m2_sc = sc_ms[1] / arm_ms[1]
    sp_m2_ql = py_ms[1] / arm_ms[1]
    ax.set_title(
        f"C. Compute-Only Latency (ms, Log Scale) — {sp_m2_sc:.2f}× vs Scalar-C, {sp_m2_ql:.0f}× vs QL (50×100 extrap.)",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylabel("Median Compute Time (ms, lower is better)")
    ax.set_ylim(1.0, max(py_v) * 6.5)
    ax.grid(True, axis="y", alpha=0.5)
    ax.legend(frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=7.8, loc="upper left")

    # Panel D: Breeden-Litzenberger Arbitrage Diagnostic (full strike range [5, 200]!)
    ax = axes[1, 1]
    ks = np.array(bl_stress["K"])
    dens = np.array(bl_stress["density"])
    ax.plot(ks, dens, color="#38bdf8", lw=2.0, label=r"Hagan 2002 Implied Density $e^{rT}\,\partial^2 C / \partial K^2$")
    ax.axhline(0.0, color="#94a3b8", lw=1.0, ls="--")
    ax.fill_between(
        ks, dens, 0.0, where=(dens < 0.0), color="#ef4444", alpha=0.45,
        label=f"Negative Local Density ({bl_stress['n_flagged']}/{len(ks)} strikes flagged)",
    )
    ax.fill_between(
        ks, dens, 0.0, where=(dens >= 0.0), color="#22c55e", alpha=0.20,
        label="Non-Negative Local Density (f_Q ≥ 0)",
    )
    ax.set_title("D. Breeden-Litzenberger Diagnostic (Hagan T=5y, ν=1.10, Full K ∈ [5, 200])", fontsize=10.8, fontweight="bold", pad=10)
    ax.set_xlabel("Strike K (Forward F = 100)")
    ax.set_ylabel("Risk-Neutral Density f_Q(K)")
    ax.set_xlim(5.0, 200.0)
    ax.grid(True, alpha=0.5)
    ax.legend(frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=8.3, loc="upper right")

    fig.suptitle(
        f"smile-silicon — Raw Apple Silicon ARM64+NEON SABR & Heston Engine ({receipt['binaries']['arm64']['size_bytes']:,} B, {receipt['arm64_disasm']['neon_simd_count']:,} NEON Ops, Zero libc)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
        color="#f8fafc",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    out_png = ASSETS_DIR / "smile_benchmark.png"
    fig.savefig(out_png, dpi=180, facecolor="#0b0f17")
    plt.close(fig)
    print(f"Saved dark-mode chart: {out_png}")


def main() -> None:
    spx = pd.read_csv(DATA_DIR / "sp500_2013_06_24_smile.csv")
    deribit = pd.read_csv(DATA_DIR / "deribit_btc_smiles.csv")

    F_spx = float(spx["forward"].iloc[0])
    T_spx = float(spx["maturity"].iloc[0])
    r_spx = float(spx["rate"].iloc[0])
    K_spx = spx["strike"].to_numpy(dtype=np.float64)
    iv_spx = spx["market_iv"].to_numpy(dtype=np.float64)
    C_spx = spx["call_equiv_price"].to_numpy(dtype=np.float64)
    w_spx = np.ones_like(K_spx)

    disasm = inspect_arm64_binary()

    with tempfile.TemporaryDirectory() as td_str:
        td = pathlib.Path(td_str)

        # 1. Direct binary ULP audit
        ulp_receipt = measure_direct_ulp(td)

        # 2. Mode 0 benchmark: SPX 146 strikes SABR + Breeden-Litzenberger
        inp_m0 = pack_sabr_eval_input(
            K_spx, forward=F_spx, maturity=T_spx, rate=r_spx, alpha=7.1048, beta=0.5, rho=-0.7447, nu=1.5683, dk_fd=1.0
        )
        m0_res = run_interleaved_native(inp_m0, td, reps=11)
        m0_max_iv_diff = float(np.max(np.abs(m0_res["outputs"]["arm64"]["sigma"] - m0_res["outputs"]["scalar_c"]["sigma"])))
        m0_max_call_diff = float(
            np.max(np.abs(m0_res["outputs"]["arm64"]["call_price"] - m0_res["outputs"]["scalar_c"]["call_price"]))
        )

        # 3. Mode 1 benchmark: 20x SPX SABR LM calibration
        batches_20 = [
            {
                "forward": F_spx, "maturity": T_spx, "rate": r_spx, "beta": 0.5,
                "alpha0": 8.0, "rho0": -0.6, "nu0": 1.0, "dk_fd": 1.0,
                "strikes": K_spx, "iv_mkt": iv_spx, "weights": w_spx,
            }
        ] * 20
        inp_m1 = pack_sabr_calib_input(batches_20, max_iter=60)
        m1_res = run_interleaved_native(inp_m1, td, reps=9)
        py_m1_ms = bench_python_sabr_calib_20x(F_spx, T_spx, 0.5, K_spx, iv_spx)
        spx_sabr_sum = m1_res["outputs"]["arm64"]["summary"][0]
        spx_sabr_iv = m1_res["outputs"]["arm64"]["smile"][0, :, 0]

        # 4. Mode 2 benchmark: 5,000 Heston parameter sets x 146 SPX strikes = 730,000 valuations
        rng = np.random.default_rng(2026)
        N_P = 5000
        v0 = rng.uniform(0.015, 0.08, N_P)
        ka = rng.uniform(0.5, 8.0, N_P)
        th = rng.uniform(0.02, 0.09, N_P)
        sv = rng.uniform(0.2, 1.5, N_P)
        rh = rng.uniform(-0.95, -0.2, N_P)
        inp_m2 = pack_heston_grid_input(
            forward=F_spx, maturity=T_spx, rate=r_spx, strikes=K_spx, market_prices=C_spx, weights=w_spx,
            v0=v0, kappa=ka, theta=th, sigma_v=sv, rho=rh, flags=1,
        )
        m2_res = run_interleaved_native(inp_m2, td, reps=9)
        ql_m2 = bench_quantlib_heston_grid(F_spx, 53, r_spx, K_spx, v0, ka, th, sv, rh, n_sample=50, quad_order=160)
        m2_max_rmse_diff = float(
            np.max(np.abs(m2_res["outputs"]["arm64"]["summary"][:, 0] - m2_res["outputs"]["scalar_c"]["summary"][:, 0]))
        )
        m2_max_rmse_diff_nc = float(
            np.max(np.abs(m2_res["outputs"]["arm64"]["summary"][:, 0] - m2_res["outputs"]["neon_c"]["summary"][:, 0]))
        )

        # Full-matrix (flags=0) zero-negative-price verification across ALL 730,000 SPX grid valuations
        inp_m2_full = pack_heston_grid_input(
            forward=F_spx, maturity=T_spx, rate=r_spx, strikes=K_spx, market_prices=C_spx, weights=w_spx,
            v0=v0, kappa=ka, theta=th, sigma_v=sv, rho=rh, flags=0,
        )
        p_m2f = td / "m2_full.in"
        o_m2f = td / "m2_full.out"
        p_m2f.write_bytes(inp_m2_full)
        subprocess.run([str(BIN_ARM64), str(p_m2f), str(o_m2f)], check=True)
        m2_full = unpack_output(o_m2f.read_bytes())
        prices_730k = m2_full["prices"]
        idx_1790 = int(np.where(K_spx == 1790.0)[0][0])
        heston_grid_audit = {
            "n_valuations": int(prices_730k.size),
            "n_negative_prices": int(np.sum(prices_730k < 0.0)),
            "min_price": float(np.min(prices_730k)),
            "model_3820_k1790_price": float(prices_730k[3820, idx_1790]),
        }

        # Measure true price-relative AND forward-relative accuracy across ALL oracle Heston cases!
        oracle = json.loads((DATA_DIR / "oracle_reference.json").read_text(encoding="utf-8"))
        heston_acc = {"core": [], "btc_sv4_wing": [], "spx_extreme_tail": []}
        for c in oracle["heston_ql_scipy_cases"]:
            pi = td / f"oh_{c['name']}.in"
            po = td / f"oh_{c['name']}.out"
            pi.write_bytes(
                pack_heston_grid_input(
                    forward=c["F"], maturity=c["T"], rate=c["r"],
                    strikes=np.array([c["K"]]), market_prices=np.array([c["scipy_quad_price"]]), weights=np.array([1.0]),
                    v0=np.array([c["v0"]]), kappa=np.array([c["kappa"]]), theta=np.array([c["theta"]]),
                    sigma_v=np.array([c["sigma_v"]]), rho=np.array([c["rho"]]), flags=0,
                )
            )
            subprocess.run([str(BIN_ARM64), str(pi), str(po)], check=True)
            p_arm = float(unpack_output(po.read_bytes())["prices"][0, 0])
            ref = float(c["scipy_quad_price"])
            heston_acc.setdefault(c["group"], []).append(
                {
                    "name": c["name"],
                    "arm64_price": p_arm,
                    "scipy_quad_price": ref,
                    "quantlib_price": float(c["quantlib_price"]),
                    "price_rel_err": abs(p_arm - ref) / max(abs(ref), 1e-30),
                    "fwd_rel_err": abs(p_arm - ref) / float(c["F"]),
                }
            )

        # 5. Mode 3 benchmark: 5-start Heston Damped LM Calibration on SPX
        top5 = np.argsort(m2_res["outputs"]["arm64"]["summary"][:, 0])[:5]
        starts5 = np.column_stack([v0[top5], ka[top5], th[top5], sv[top5], rh[top5]])
        inp_m3 = pack_heston_calib_input(
            forward=F_spx, maturity=T_spx, rate=r_spx, strikes=K_spx, market_prices=C_spx, weights=w_spx,
            starts=starts5, max_iter=40,
        )
        m3_res = run_interleaved_native(inp_m3, td, reps=9)
        best_s3 = int(np.argmin(m3_res["outputs"]["arm64"]["summary"][:, 5]))
        spx_h_sum = m3_res["outputs"]["arm64"]["summary"][best_s3]
        spx_h_prices = m3_res["outputs"]["arm64"]["prices"][best_s3]
        spx_h_iv = [_bs76_iv_from_call(F_spx, float(k), T_spx, r_spx, float(cp)) for k, cp in zip(K_spx, spx_h_prices, strict=True)]

        # 6. Deribit BTC individual-expiry fits (ZERO pooling!)
        deribit_fits = {}
        deribit_plots = []
        for exp, grp in deribit.groupby("expiry_label", sort=False):
            exp_s = str(exp)
            F_b = float(grp["forward"].iloc[0])
            T_b = float(grp["maturity"].iloc[0])
            K_b = grp["strike"].to_numpy(dtype=np.float64)
            iv_b = grp["market_iv"].to_numpy(dtype=np.float64)
            C_b = grp["call_equiv_usd"].to_numpy(dtype=np.float64)
            w_b = np.ones_like(K_b)

            # SABR (beta=1.0)
            p1 = td / f"btc_sabr_{exp_s}.in"
            o1_p = td / f"btc_sabr_{exp_s}.out"
            p1.write_bytes(
                pack_sabr_calib_input(
                    [
                        {
                            "forward": F_b, "maturity": T_b, "rate": 0.0, "beta": 1.0,
                            "alpha0": float(np.median(iv_b)), "rho0": -0.2, "nu0": 1.0, "dk_fd": 50.0,
                            "strikes": K_b, "iv_mkt": iv_b, "weights": w_b,
                        }
                    ],
                    max_iter=80,
                )
            )
            subprocess.run([str(BIN_ARM64), str(p1), str(o1_p)], check=True)
            o1 = unpack_output(o1_p.read_bytes())
            s1 = o1["summary"][0]

            # Heston 5000-grid + 5-start LM
            v0b = rng.uniform(0.10, 0.90, N_P)
            kab = rng.uniform(0.5, 10.0, N_P)
            thb = rng.uniform(0.10, 0.90, N_P)
            svb = rng.uniform(0.3, 2.5, N_P)
            rhb = rng.uniform(-0.85, 0.50, N_P)
            p2 = td / f"btc_hgrid_{exp_s}.in"
            o2_p = td / f"btc_hgrid_{exp_s}.out"
            p2.write_bytes(
                pack_heston_grid_input(
                    forward=F_b, maturity=T_b, rate=0.0, strikes=K_b, market_prices=C_b, weights=w_b,
                    v0=v0b, kappa=kab, theta=thb, sigma_v=svb, rho=rhb, flags=1,
                )
            )
            subprocess.run([str(BIN_ARM64), str(p2), str(o2_p)], check=True)
            o2 = unpack_output(o2_p.read_bytes())
            top5b = np.argsort(o2["summary"][:, 0])[:5]
            stb = np.column_stack([v0b[top5b], kab[top5b], thb[top5b], svb[top5b], rhb[top5b]])
            p3 = td / f"btc_hlm_{exp_s}.in"
            o3_p = td / f"btc_hlm_{exp_s}.out"
            p3.write_bytes(
                pack_heston_calib_input(
                    forward=F_b, maturity=T_b, rate=0.0, strikes=K_b, market_prices=C_b, weights=w_b,
                    starts=stb, max_iter=50,
                )
            )
            subprocess.run([str(BIN_ARM64), str(p3), str(o3_p)], check=True)
            o3 = unpack_output(o3_p.read_bytes())
            bi = int(np.argmin(o3["summary"][:, 5]))
            s3 = o3["summary"][bi]

            deribit_fits[exp_s] = {
                "days_to_expiry": round(T_b * 365.0, 2),
                "forward_usd": F_b,
                "n_strikes": int(K_b.size),
                "sabr_beta1": {
                    "alpha": float(s1[0]), "rho": float(s1[1]), "nu": float(s1[2]),
                    "rmse_iv_bps": float(s1[3] * 1e4), "arb_flags": int(s1[6]),
                    "elapsed_us": float(o1["elapsed_ns"] / 1e3),
                },
                "heston": {
                    "v0": float(s3[0]), "kappa": float(s3[1]), "theta": float(s3[2]),
                    "sigma_v": float(s3[3]), "rho": float(s3[4]),
                    "rmse_usd": float(s3[5]), "rmse_bps_of_fwd": float(s3[5] / F_b * 1e4),
                    "feller_margin": float(s3[6]),
                    "iters": int(s3[7]),
                    "max_iter": 50,
                    "grid_5000_ms": float(o2["elapsed_ns"] / 1e6),
                    "lm_5start_ms": float(o3["elapsed_ns"] / 1e6),
                },
            }
            deribit_plots.append(
                {
                    "expiry": exp_s, "days": T_b * 365.0, "F": F_b,
                    "K": K_b.tolist(), "iv_mkt": iv_b.tolist(),
                    "iv_sabr": o1["smile"][0, :, 0].tolist(),
                    "nu": float(s1[2]), "rmse_bps": float(s1[3] * 1e4),
                }
            )

        # 7. Breeden-Litzenberger Hagan wing pathology stress test
        ks_bl = np.linspace(5.0, 200.0, 196)
        bl_in = td / "bl.in"
        bl_out = td / "bl.out"
        bl_in.write_bytes(
            pack_sabr_eval_input(ks_bl, forward=100.0, maturity=5.0, rate=0.02, alpha=2.5, beta=0.5, rho=-0.75, nu=1.10, dk_fd=0.25)
        )
        subprocess.run([str(BIN_ARM64), str(bl_in), str(bl_out)], check=True)
        bl_o = unpack_output(bl_out.read_bytes())
        bl_stress = {
            "K": ks_bl.tolist(),
            "density": bl_o["bl_density"].tolist(),
            "n_flagged": int(bl_o["n_aux0"]),
            "min_density": float(np.min(bl_o["bl_density"])),
            "min_density_strike": float(ks_bl[int(np.argmin(bl_o["bl_density"]))]),
        }

    cpu_brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()

    receipt = {
        "schema_version": 1,
        "generated_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": {
            "cpu": cpu_brand,
            "arch": platform.machine(),
            "os": platform.platform(),
            "quantlib_version": ql.__version__,
        },
        "binaries": {
            "arm64": {
                "path": "dist/smile_arm64",
                "size_bytes": BIN_ARM64.stat().st_size,
                "sha256": sha256_file(BIN_ARM64),
            },
            "neon_c": {
                "path": "baselines/c/smile_c_simd",
                "size_bytes": BIN_NEON_C.stat().st_size,
                "sha256": sha256_file(BIN_NEON_C),
            },
            "scalar_c": {
                "path": "baselines/c/smile_c",
                "size_bytes": BIN_SCALAR_C.stat().st_size,
                "sha256": sha256_file(BIN_SCALAR_C),
            },
        },
        "arm64_disasm": disasm,
        "direct_binary_ulp": ulp_receipt,
        "parity": {
            "mode0_sabr_iv_max_abs_vs_scalar_c": m0_max_iv_diff,
            "mode0_sabr_iv_max_abs_vs_neon_c": float(
                np.max(np.abs(m0_res["outputs"]["arm64"]["sigma"] - m0_res["outputs"]["neon_c"]["sigma"]))
            ),
            "mode0_call_max_abs_vs_scalar_c": m0_max_call_diff,
            "mode2_heston_5000_rmse_max_abs_vs_scalar_c": m2_max_rmse_diff,
            "mode2_heston_5000_rmse_max_abs_vs_neon_c": m2_max_rmse_diff_nc,
            "heston_730k_grid_audit": heston_grid_audit,
            "heston_oracle_accuracy": {
                "core_8_max_price_rel": max(r["price_rel_err"] for r in heston_acc["core"]),
                "core_8_max_fwd_rel": max(r["fwd_rel_err"] for r in heston_acc["core"]),
                "btc_sv4_wing_max_price_rel": max(r["price_rel_err"] for r in heston_acc["btc_sv4_wing"]),
                "btc_sv4_wing_max_fwd_rel": max(r["fwd_rel_err"] for r in heston_acc["btc_sv4_wing"]),
                "spx_m3820_k1790_price_rel": heston_acc["spx_extreme_tail"][0]["price_rel_err"],
                "spx_m3820_k1790_fwd_rel": heston_acc["spx_extreme_tail"][0]["fwd_rel_err"],
                "cases": heston_acc["core"] + heston_acc["btc_sv4_wing"] + heston_acc["spx_extreme_tail"],
            },
        },
        "breeden_litzenberger_stress": {
            "params": {"F": 100.0, "T": 5.0, "r": 0.02, "alpha": 2.5, "beta": 0.5, "rho": -0.75, "nu": 1.10},
            "n_strikes": 196,
            "n_negative_density_flagged": bl_stress["n_flagged"],
            "min_density": bl_stress["min_density"],
            "min_density_strike": bl_stress["min_density_strike"],
        },
        "market_fits": {
            "spx": {
                "quote_date": "2013-06-24",
                "days_to_expiry": 53.0,
                "forward": F_spx,
                "n_strikes": int(K_spx.size),
                "sabr": {
                    "beta": 0.5,
                    "alpha": float(spx_sabr_sum[0]),
                    "rho": float(spx_sabr_sum[1]),
                    "nu": float(spx_sabr_sum[2]),
                    "rmse_iv_bps": float(spx_sabr_sum[3] * 1e4),
                    "max_iv_err_bps": float(spx_sabr_sum[4] * 1e4),
                    "iters": int(spx_sabr_sum[5]),
                    "arb_flags": int(spx_sabr_sum[6]),
                },
                "heston": {
                    "v0": float(spx_h_sum[0]),
                    "kappa": float(spx_h_sum[1]),
                    "theta": float(spx_h_sum[2]),
                    "sigma_v": float(spx_h_sum[3]),
                    "rho": float(spx_h_sum[4]),
                    "rmse_price_usd": float(spx_h_sum[5]),
                    "rmse_bps_of_fwd": float(spx_h_sum[5] / F_spx * 1e4),
                    "feller_margin": float(spx_h_sum[6]),
                    "iters": int(spx_h_sum[7]),
                    "max_iter": 40,
                },
            },
            "deribit_btc": deribit_fits,
        },
        "benchmarks": {
            "mode0_sabr_bl_146k": {
                **m0_res["timings"],
                "speedup_vs_neon_c": m0_res["timings"]["neon_c"]["median_ns"] / m0_res["timings"]["arm64"]["median_ns"],
                "speedup_vs_scalar_c": m0_res["timings"]["scalar_c"]["median_ns"] / m0_res["timings"]["arm64"]["median_ns"],
            },
            "mode1_sabr_calib_20x": {
                **m1_res["timings"],
                "iters": {
                    "arm64": int(m1_res["outputs"]["arm64"]["summary"][0, 5]),
                    "neon_c": int(m1_res["outputs"]["neon_c"]["summary"][0, 5]),
                    "scalar_c": int(m1_res["outputs"]["scalar_c"]["summary"][0, 5]),
                },
                "python_scipy_ms": py_m1_ms,
                "speedup_vs_neon_c": m1_res["timings"]["neon_c"]["median_ns"] / m1_res["timings"]["arm64"]["median_ns"],
                "speedup_vs_scalar_c": m1_res["timings"]["scalar_c"]["median_ns"] / m1_res["timings"]["arm64"]["median_ns"],
                "speedup_vs_scipy": py_m1_ms / m1_res["timings"]["arm64"]["median_ms"],
            },
            "mode2_heston_5000x146": {
                **m2_res["timings"],
                "quadrature_nodes": 160,
                "n_valuations": int(N_P * K_spx.size),
                "feller_ok_count": int(m2_res["outputs"]["arm64"]["n_aux0"]),
                "quantlib_quadrature_order": ql_m2["quadrature_order"],
                "quantlib_extrapolated": True,
                "quantlib_sample_50_ms": ql_m2["measured_ms"],
                "quantlib_scaled_5000_ms": ql_m2["scaled_5000_ms"],
                "speedup_vs_neon_c": m2_res["timings"]["neon_c"]["median_ns"] / m2_res["timings"]["arm64"]["median_ns"],
                "speedup_vs_scalar_c": m2_res["timings"]["scalar_c"]["median_ns"] / m2_res["timings"]["arm64"]["median_ns"],
                "speedup_vs_quantlib": ql_m2["scaled_5000_ms"] / m2_res["timings"]["arm64"]["median_ms"],
                "million_valuations_per_sec": (N_P * K_spx.size) / (m2_res["timings"]["arm64"]["median_ns"] / 1e9) / 1e6,
            },
            "mode3_heston_lm_5start": {
                **m3_res["timings"],
                "iters": {
                    "arm64": [int(v) for v in m3_res["outputs"]["arm64"]["summary"][:, 7]],
                    "neon_c": [int(v) for v in m3_res["outputs"]["neon_c"]["summary"][:, 7]],
                    "scalar_c": [int(v) for v in m3_res["outputs"]["scalar_c"]["summary"][:, 7]],
                },
                "speedup_vs_neon_c": m3_res["timings"]["neon_c"]["median_ns"] / m3_res["timings"]["arm64"]["median_ns"],
                "speedup_vs_scalar_c": m3_res["timings"]["scalar_c"]["median_ns"] / m3_res["timings"]["arm64"]["median_ns"],
            },
        },
    }

    bench_path = DATA_DIR / "benchmark_results.json"
    bench_path.write_bytes((json.dumps(receipt, indent=2) + "\n").encode("utf-8"))
    print(f"Wrote benchmark receipt: {bench_path}")

    spx_plot = {
        "F": F_spx, "K": K_spx.tolist(), "iv_mkt": iv_spx.tolist(),
        "iv_sabr": spx_sabr_iv.tolist(), "iv_heston": spx_h_iv,
    }
    plot_dark_mode_chart(receipt, spx_plot, deribit_plots, bl_stress)


if __name__ == "__main__":
    main()
