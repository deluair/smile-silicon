#!/usr/bin/env python3
"""Build independent third-party numerical oracle (`data/oracle_reference.json`) for smile-silicon.

Oracle sources (100% independent of dist/smile_arm64 and C baselines):
  1. 50-digit `mpmath`: Hagan (2002) SABR IV (incl. exact ATM limit F == K and |F/K-1|=1e-10).
  2. `QuantLib.AnalyticHestonEngine` (192-node Gauss-Laguerre) AND `scipy.integrate.quad`
     (`epsabs=1e-13, epsrel=1e-13`) for Heston (1993) call prices across SPX, Deribit BTC,
     deep-wing, short/long maturity, and Feller-violated/satisfied regimes.
  3. `scipy.optimize.least_squares` for independent SABR calibration verification on SPX & Deribit.
"""

from __future__ import annotations

import cmath
import json
import math
import pathlib

import mpmath as mp
import numpy as np
import pandas as pd
import QuantLib as ql
from scipy import integrate, optimize

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def mp_sabr_iv(F: float, K: float, T: float, alpha: float, beta: float, rho: float, nu: float) -> float:
    """50-digit mpmath Hagan (2002) SABR implied volatility (exact ATM formula when F == K)."""
    mp.mp.dps = 50
    Fm, Km, Tm = mp.mpf(F), mp.mpf(K), mp.mpf(T)
    am, bm, rm, nm = mp.mpf(alpha), mp.mpf(beta), mp.mpf(rho), mp.mpf(nu)
    omb = 1 - bm
    if Fm == Km:
        p0 = Fm ** omb
        c1 = (omb ** 2) * (am ** 2) / (24 * p0 ** 2)
        c2 = rm * bm * nm * am / (4 * p0)
        c3 = (2 - 3 * rm ** 2) * (nm ** 2) / 24
        return float((am / p0) * (1 + Tm * (c1 + c2 + c3)))
    y = mp.log(Fm / Km)
    fk_pow = (Fm * Km) ** (omb / 2)
    a_den = 1 + (omb ** 2 / 24) * y ** 2 + (omb ** 4 / 1920) * y ** 4
    z = (nm / am) * fk_pow * y
    if abs(z) < mp.mpf("1e-25"):
        z_over_x = mp.mpf(1)
    else:
        sq = mp.sqrt(1 - 2 * rm * z + z ** 2)
        xz = mp.log((sq + z - rm) / (1 - rm))
        z_over_x = z / xz
    c1 = (omb ** 2) * (am ** 2) / (24 * fk_pow ** 2)
    c2 = rm * bm * nm * am / (4 * fk_pow)
    c3 = (2 - 3 * rm ** 2) * (nm ** 2) / 24
    return float((am / (fk_pow * a_den)) * z_over_x * (1 + Tm * (c1 + c2 + c3)))


def heston_cf_little_trap(u: float, T: float, v0: float, kappa: float, theta: float, sigma_v: float, rho: float) -> complex:
    b = (kappa - 0.5 * rho * sigma_v) - 1j * (rho * sigma_v * u)
    sv2 = sigma_v * sigma_v
    d = cmath.sqrt(b * b + sv2 * (u * u + 0.25))
    if d.real < 0.0:
        d = -d
    g = (b - d) / (b + d)
    E = cmath.exp(-d * T)
    D = ((b - d) / sv2) * ((1.0 - E) / (1.0 - g * E))
    C = (kappa * theta / sv2) * ((b - d) * T - 2.0 * cmath.log((1.0 - g * E) / (1.0 - g)))
    return cmath.exp(C + D * v0)


def scipy_heston_call(F: float, K: float, T: float, r: float, v0: float, kappa: float, theta: float, sigma_v: float, rho: float) -> float:
    k = math.log(F / K)
    df = math.exp(-r * T)

    def integrand(u: float) -> float:
        phi = heston_cf_little_trap(u, T, v0, kappa, theta, sigma_v, rho)
        return (cmath.exp(1j * u * k) * phi).real / (u * u + 0.25)

    # Multi-panel adaptive quadrature for rock-solid convergence across both deep BTC wings & slow-decay regimes
    val = 0.0
    for a, b in ((0.0, 20.0), (20.0, 120.0), (120.0, 600.0), (600.0, 2500.0), (2500.0, 10000.0)):
        v, _ = integrate.quad(integrand, a, b, epsabs=1e-14, epsrel=1e-13, limit=500)
        val += v
    return df * (F - math.sqrt(F * K) / math.pi * val)


def ql_heston_call(F: float, K: float, days: int, r: float, v0: float, kappa: float, theta: float, sigma_v: float, rho: float) -> tuple[float, float]:
    today = ql.Date(24, 6, 2013)
    ql.Settings.instance().evaluationDate = today
    dc = ql.Actual365Fixed()
    T_exact = days / 365.0
    spot_h = ql.QuoteHandle(ql.SimpleQuote(F))
    r_ts = ql.YieldTermStructureHandle(ql.FlatForward(today, r, dc))
    q_ts = ql.YieldTermStructureHandle(ql.FlatForward(today, r, dc))
    proc = ql.HestonProcess(r_ts, q_ts, spot_h, v0, kappa, theta, sigma_v, rho)
    opt = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Call, K), ql.EuropeanExercise(today + days))
    opt.setPricingEngine(ql.AnalyticHestonEngine(ql.HestonModel(proc), 192))
    return float(opt.NPV()), T_exact


def scipy_sabr_calib(F: float, T: float, beta: float, K: np.ndarray, iv_mkt: np.ndarray, x0: tuple[float, float, float]) -> dict:
    def residuals(params: np.ndarray) -> np.ndarray:
        a, rh, nu = float(params[0]), float(params[1]), float(params[2])
        omb = 1.0 - beta
        y = np.log(F / K)
        fk_pow = (F * K) ** (0.5 * omb)
        a_den = 1.0 + (omb ** 2 / 24.0) * y ** 2 + (omb ** 4 / 1920.0) * y ** 4
        z = (nu / a) * fk_pow * y
        zx = np.where(
            np.abs(z) < 1e-4,
            1.0 / (1.0 + z * (0.5 * rh + z * ((3.0 * rh ** 2 - 1.0) / 6.0 + z * (rh * (5.0 * rh ** 2 - 3.0) / 8.0)))),
            z / np.log((np.sqrt(1.0 - 2.0 * rh * z + z ** 2) + z - rh) / (1.0 - rh)),
        )
        c1 = (omb ** 2 * a ** 2) / (24.0 * fk_pow ** 2)
        c2 = 0.25 * rh * beta * nu * a / fk_pow
        c3 = ((2.0 - 3.0 * rh ** 2) / 24.0) * nu ** 2
        sig = (a / (fk_pow * a_den)) * zx * (1.0 + T * (c1 + c2 + c3))
        return sig - iv_mkt

    res = optimize.least_squares(
        residuals,
        x0=np.array(x0, dtype=np.float64),
        bounds=([1e-6, -0.999, 1e-6], [100.0, 0.999, 10.0]),
        ftol=1e-14,
        xtol=1e-14,
        gtol=1e-14,
    )
    rmse = float(np.sqrt(np.mean(res.fun ** 2)))
    return {
        "alpha": float(res.x[0]),
        "rho": float(res.x[1]),
        "nu": float(res.x[2]),
        "rmse_iv": rmse,
    }


def main() -> None:
    spx = pd.read_csv(DATA_DIR / "sp500_2013_06_24_smile.csv")
    deribit = pd.read_csv(DATA_DIR / "deribit_btc_smiles.csv")

    # 1. Exact 50-digit mpmath SABR cases (incl. F==K and |F/K - 1| = 1e-10)
    sabr_cases = []
    F_spx = float(spx["forward"].iloc[0])
    T_spx = float(spx["maturity"].iloc[0])
    test_specs = [
        ("exact_atm", F_spx, F_spx, T_spx, 7.1048, 0.5, -0.7447, 1.5683),
        ("near_atm_1e-10_pos", F_spx, F_spx * (1.0 + 1e-10), T_spx, 7.1048, 0.5, -0.7447, 1.5683),
        ("near_atm_1e-10_neg", F_spx, F_spx * (1.0 - 1e-10), T_spx, 7.1048, 0.5, -0.7447, 1.5683),
        ("near_atm_z_1p1e-4_spx", F_spx, F_spx * math.exp(-1.1e-4 * 7.1048 / (1.5683 * math.sqrt(F_spx))), T_spx, 7.1048, 0.5, -0.7447, 1.5683),
        ("near_atm_z_1p1e-4_btc", 49482.23, 49482.23 * math.exp(-1.1e-4 * 0.5669 / 2.8203), 35.69 / 365.0, 0.5669, 1.0, -0.3883, 2.8203),
        ("near_atm_z_5e-3_high_rho", 100.0, 100.0 * math.exp(-5e-3 * 0.2 / 1.0), 1.0, 0.2, 1.0, 0.95, 1.0),
        ("spx_otm_put_1200", F_spx, 1200.0, T_spx, 7.1048, 0.5, -0.7447, 1.5683),
        ("spx_otm_call_1750", F_spx, 1750.0, T_spx, 7.1048, 0.5, -0.7447, 1.5683),
        ("lognormal_beta1_btc", 49482.23, 70000.0, 35.69 / 365.0, 0.5669, 1.0, -0.3883, 2.8203),
        ("normal_beta0_atm", 100.0, 100.0, 1.0, 20.0, 0.0, -0.40, 0.65),
        ("normal_beta0_wing", 100.0, 80.0, 1.0, 20.0, 0.0, -0.40, 0.65),
    ]
    for name, F, K, T, a, b, rh, nu in test_specs:
        sabr_cases.append(
            {
                "name": name,
                "F": F, "K": K, "T": T, "alpha": a, "beta": b, "rho": rh, "nu": nu,
                "mpmath_50d_iv": mp_sabr_iv(F, K, T, a, b, rh, nu),
            }
        )

    # 2. Exact QuantLib (192-pt) + scipy.integrate.quad Heston cases (including sigma_v = 4.0 BTC deep wings!)
    heston_specs = [
        ("spx_53d_atm", 1568.45, 1570.0, 53, 0.00060838, 0.035, 2.5, 0.04, 0.65, -0.75, "core"),
        ("spx_53d_otm_put", 1568.45, 1300.0, 53, 0.00060838, 0.035, 2.5, 0.04, 0.65, -0.75, "core"),
        ("spx_53d_deep_put", 1568.45, 1100.0, 53, 0.00060838, 0.035, 2.5, 0.04, 0.65, -0.75, "core"),
        ("spx_53d_otm_call", 1568.45, 1750.0, 53, 0.00060838, 0.035, 2.5, 0.04, 0.65, -0.75, "core"),
        ("btc_36d_otm_call", 49482.23, 60000.0, 36, 0.0, 0.36, 3.0, 0.40, 1.20, -0.35, "core"),
        ("btc_36d_otm_put", 49482.23, 35000.0, 36, 0.0, 0.36, 3.0, 0.40, 1.20, -0.35, "core"),
        ("long_2y_feller_viol", 100.0, 110.0, 730, 0.04, 0.04, 1.5, 0.05, 0.90, -0.80, "core"),
        ("short_7d_feller_ok", 100.0, 100.0, 7, 0.02, 0.09, 4.0, 0.09, 0.50, -0.50, "core"),
        # Fitted BTC sigma_v = 4.0 deep-wing stress cases (exact integer days for QuantLib + SciPy parity!)
        ("btc_29jan_sv4_k15k", 49482.23, 15000.0, 36, 0.0, 0.4355, 3.0025, 0.5803, 4.0, -0.3674, "btc_sv4_wing"),
        ("btc_29jan_sv4_k120k", 49482.23, 120000.0, 36, 0.0, 0.4355, 3.0025, 0.5803, 4.0, -0.3674, "btc_sv4_wing"),
        ("btc_26mar_sv4_k200k", 49767.42, 200000.0, 92, 0.0, 0.2771, 6.4776, 0.6127, 4.0, -0.4051, "btc_sv4_wing"),
        ("btc_24sep_sv4_k220k", 50713.61, 220000.0, 274, 0.0, 0.0886, 5.0325, 0.5754, 4.0, -0.4291, "btc_sv4_wing"),
        # SPX grid slow-decay extreme wing (model 3820, K=1790 -> true price +0.000137381)
        ("spx_53d_m3820_k1790", F_spx, 1790.0, 53, float(spx["rate"].iloc[0]), 0.01947472808470569, 1.2599889747010966, 0.029498068758422282, 1.3576607907710327, -0.9322448347687292, "spx_extreme_tail"),
    ]
    heston_cases = []
    for name, F, K, days, r, v0, ka, th, sv, rh, group in heston_specs:
        ql_p, T_ex = ql_heston_call(F, K, days, r, v0, ka, th, sv, rh)
        sc_p = scipy_heston_call(F, K, T_ex, r, v0, ka, th, sv, rh)
        diff = abs(ql_p - sc_p)
        heston_cases.append(
            {
                "name": name,
                "group": group,
                "F": F, "K": K, "T": T_ex, "days": days, "r": r,
                "v0": v0, "kappa": ka, "theta": th, "sigma_v": sv, "rho": rh,
                "feller_margin": 2.0 * ka * th - sv * sv,
                "quantlib_price": ql_p,
                "scipy_quad_price": sc_p,
                "ql_vs_scipy_abs": diff,
                "ql_vs_scipy_price_rel": diff / max(abs(sc_p), 1e-30),
                "ql_vs_scipy_fwd_rel": diff / F,
            }
        )

    # 3. Independent SciPy SABR calibrations on SPX + first Deribit expiry
    spx_sabr_ref = scipy_sabr_calib(
        F_spx, T_spx, 0.5, spx["strike"].to_numpy(), spx["market_iv"].to_numpy(), (8.0, -0.6, 1.0)
    )
    first_exp = str(deribit["expiry_label"].iloc[0])
    d_sub = deribit[deribit["expiry_label"] == first_exp]
    btc_sabr_ref = scipy_sabr_calib(
        float(d_sub["forward"].iloc[0]),
        float(d_sub["maturity"].iloc[0]),
        1.0,
        d_sub["strike"].to_numpy(),
        d_sub["market_iv"].to_numpy(),
        (float(np.median(d_sub["market_iv"])), -0.2, 1.0),
    )

    oracle = {
        "schema_version": 1,
        "quantlib_version": ql.__version__,
        "sabr_mpmath_cases": sabr_cases,
        "heston_ql_scipy_cases": heston_cases,
        "sabr_calib_scipy": {
            "spx_beta_0_5": spx_sabr_ref,
            f"deribit_btc_{first_exp}_beta_1_0": btc_sabr_ref,
        },
    }
    out_path = DATA_DIR / "oracle_reference.json"
    out_path.write_bytes((json.dumps(oracle, indent=2) + "\n").encode("utf-8"))
    print(f"Wrote independent oracle receipt: {out_path} (QuantLib {ql.__version__}, 50-digit mpmath, SciPy)")


if __name__ == "__main__":
    main()
