# smile-silicon

![smile-silicon banner](assets/header.jpg)

**Raw Apple Silicon ARM64 + 128-bit NEON FP64 Volatility Smile & Stochastic Volatility Engine** — emitted directly from pure-Python 32-bit AArch64 machine-code words into a standalone, ad-hoc signed **`33,144`-byte** macOS Mach-O executable (`dist/smile_arm64`) with **zero C compiler, zero assembler, zero linker, and zero `libc`/`libm` imports** (`nm -u` empty).

Implements the two workhorse quantitative finance smile models in hand-scheduled AArch64+NEON:
1. **Hagan et al. (2002) SABR Implied Volatility + Smooth ATM Limit (`F → K` 4th-order Taylor guard, zero `0/0` cancellation) + Vectorized Levenberg-Marquardt Calibration `(α, ρ, ν | β)` + Breeden-Litzenberger Negative-Density Arbitrage Flagger (`e^{rT} ∂²C/∂K² < 0`)**.
2. **Heston (1993) Stochastic Volatility via Albrecher et al. (2007) "Little Trap" Characteristic Function + Fixed 64-Point 2-Panel Composite Gauss-Legendre Quadrature (`16` on `[0, 12]` + `48` on `[12, 340]`) + Exact Black-76 Control Variate + Batched Parameter-Grid Screening (`5,000 × 146 = 730,000` option valuations in `13.52 ms`, `53.98M` prices/sec) + Damped Levenberg-Marquardt Calibration `(v₀, κ, θ, σ_v, ρ)`**.

---

## Measured Interleaved Benchmark Shootout (Apple M5, arm64)

All three native binaries execute the **exact same algorithm, 64-point quadrature nodes, convergence tolerances, and compute-only `ISB` + `CNTVCT_EL0` / `CNTFRQ_EL0` timing boundaries** in rotating interleaved runs (`9–11` reps after warmup). Our matched **NEON-C** baseline (`baselines/c/smile_c_simd.c`) is **not handicapped**: it uses full `<arm_neon.h>` `float64x2_t` intrinsics and vectorized Estrin `exp_2d`, `ln_2d`, `sincos_2d`, `atan2_2d`, and Cody `norm_cdf_2d` compiled with `clang -O3 -mcpu=native`.

| Workload | Raw ARM64+NEON (`dist/smile_arm64`) | Fair NEON-C (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | Python / QuantLib `1.44.1` / SciPy | Speedup vs NEON-C | Speedup vs Scalar-C | Speedup vs Python/QL |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Mode 0:** SABR Smile + Breeden-Litzenberger (`146` SPX strikes) | **`10.38 µs`** | `10.88 µs` | `12.48 µs` | — | **`1.05×`** | **`1.20×`** | — |
| **Mode 1:** Batched SABR LM Calibration (`20×` SPX, `146` strikes) | **`2.75 ms`** | `2.88 ms` | `6.62 ms` | `14.55 ms` (SciPy) | **`1.05×`** | **`2.40×`** | **`5.3×`** |
| **Mode 2:** Heston Little Trap Screen (`5,000 × 146 = 730,000` prices) | **`13.52 ms`** | `19.21 ms` | `33.50 ms` | `6,784.8 ms` (QuantLib 64-pt) | **`1.42×`** | **`2.48×`** | **`502×`** |
| **Mode 3:** Heston 5-Start Damped LM Calibration (`146` SPX strikes) | **`6.11 ms`** | `8.36 ms` | `15.26 ms` | — | **`1.37×`** | **`2.50×`** | — |

> **Hardware Timer Note (`CNTFRQ_EL0`):** Each binary queries its own live `CNTFRQ_EL0` (`24,000,000 Hz` for `dist/smile_arm64` built with `LC_BUILD_VERSION` macOS 14.0 SDK compatibility scaling vs `1,000,000,000 Hz` native 1 GHz on `clang`-linked binaries) and converts ticks to nanoseconds with overflow-safe integer `divmod`. Wall-clock measurements independently confirm the exact millisecond delta.

![smile-silicon benchmark and market fits](assets/smile_benchmark.png)

---

## Why Raw ARM64+NEON Beats Fair `-O3 -mcpu=native` NEON-C

1. **Interleaved 4-Node (`2 × .2d`) Albrecher "Little Trap" Stage A:** `_heston_stage_a_4node` keeps 4 quadrature nodes simultaneously in flight across all 16 iterations (`64` nodes total) using interleaved 4-wide Estrin kernels (`_exp_4d`, `_sincos_4d`, `_ln_4d`, `_atan2_4d`) while hoisting all 8 Heston parameter vectors in `v24..v31` (callee-preserved across every leaf math routine — **zero spills** across loop boundaries).
2. **4-Strike Blocked, 8-Accumulator `LDP Q` Streaming Contraction (Stage B):** `_heston_eval_strikes_4x` evaluates 4 strikes simultaneously per pass over the L1-resident `phi_re`/`phi_im` arrays, cutting characteristic-function loads by 4× and feeding **8 independent FP64 NEON accumulators (`v0..v7`)** via 256-bit `LDP Q` streaming + `FMLA.2D`/`FMLS.2D` to saturate all 4 Apple Silicon FP64 FMA pipes.
3. **Single-`exp` Black-76 Control Variate with Zero-Branch `[8/8]` Minimax `erfcx`:** Using the exact Black-Scholes identity $K e^{-d_2^2/2} \equiv F e^{-d_1^2/2}$, all 4 strikes share **one** `_exp_4d(-0.5 d₁²)` call plus two zero-spill, zero-branch Estrin `[8/8]` rational `erfcx_88_4d` evaluations (`max rel err = 1.0e-15` on `[0, 6.0]`).
4. **Precomputed SABR Invariant Hoisting:** `_calib_sabr_one` hoists `(ln(F/K), (FK)^{(1-β)/2}, A_denom)` once per strike pair before the 7 central-difference Jacobian evaluations, eliminating 6 of 7 `ln`/`exp` pairs per strike.

---

## Real Primary-Source Market Data & Calibration Results (Zero Mock Data)

All market datasets and receipts are SHA-256 pinned in [`data/manifest.json`](data/manifest.json) and verified read-only by `python3 scripts/fetch_data.py --verify --require-receipts`:

- **Cboe S&P 500 (SPX) Single-Expiry Smile (`2013-06-24`, `53.0d`):** Extracted from CRAN `RND` v1.2 (`sp500.2013.06.24.rda`, `146` active two-sided OTM strikes `K = 1,000..1,810`, ATM put-call parity forward `F = 1568.45`, risk-free rate `r = 0.06084%` derived from FRED `DTB3 = 0.06%` ACT/360 bank-discount rate converted to ACT/365 continuous yield).
- **Deribit Public BTC Options Chain (`2026-12-24T15:22:19Z`):** Live European coin-settled BTC options from `get_book_summary_by_currency?currency=BTC&kind=option`, grouped strictly by **exact individual expiry date (zero multi-expiry pooling)**. Premiums are stored as **forward-equivalent USD premiums** (`forward_equiv_usd = mark_price_coin * underlying_price_usd` on the matched futures contract, Black-76 `r = 0`), explicitly distinct from Deribit's spot-index display value.

| Market Slice | Maturity | Strikes | Forward | Calibrated SABR Fit | Calibrated Heston Fit (5,000-Grid + 5-Start LM) |
|---|---:|---:|---:|---|---|
| **Cboe SPX (`2013-08-16`)** | 53.0d | 146 | 1,568.45 | β=0.5: α=7.1048, ρ=-0.7447, ν=1.5683 (**61.5 bps**, `0` BL arb flags) | v₀=0.0221, κ=25.0, θ=0.0476, σ_v=2.191, ρ=-0.7957 (**RMSE=$0.1347** / `0.86 bps F`, Feller=`-2.42`) |
| Deribit BTC `29JAN27` | 35.7d | 76 | $49,482.23 | α=0.5669, ρ=-0.3883, ν=2.8203 (145.9 bps, 71.5 µs) | RMSE=$37.43 (7.6 bps F), Feller=-12.52 |
| Deribit BTC `24SEP27` | 273.7d | 67 | $50,725.28 | α=0.5699, ρ=-0.4287, ν=0.9053 (61.4 bps, 68.0 µs) | RMSE=$47.27 (9.3 bps F), Feller=-10.21 |
| Deribit BTC `26MAR27` | 91.7d | 66 | $49,767.42 | α=0.5681, ρ=-0.4092, ν=1.6610 (115.0 bps, 43.9 µs) | RMSE=$44.51 (8.9 bps F), Feller=-8.06 |

---

## Numerical Precision, Direct Binary ULP & Hardening Verification

### Direct Binary ULP Audit (`Mode 4`, `1,213` Probes vs 50-Digit `mpmath`)

| Transcendental Kernel | Measured Max ULP (`dist/smile_arm64`) | Edge Cases Verified Directly on Binary |
|---|---:|---|
| `_exp_2d` (Deg-13 Estrin + split-k) | **`2 ULP`** | Underflow (`x < -746 → 0`), subnormals (`-740`), overflow (`+Inf`) |
| `_ln_2d` (Centered mantissa + Deg-19 Estrin) | **`2 ULP`** | Subnormals `1e-315` (`0 ULP`), `ln(0) == -Inf` (`True`), `ln(-x) == NaN` (`True`) |
| `_sincos_2d` (3-part Cody-Waite `π/2` + Estrin) | **`2 / 2 ULP`** | Full Heston phase range `[-500, +500]` |
| `_atan2_2d` (12-term Estrin Chebyshev minimax) | **`2 ULP`** | All 4 quadrants, branchless octant swap |
| `_norm_cdf_2d` (1-FMA Dekker + Cody I/II/III) | **`4 ULP`** | Deep tail accuracy across `[-12, +12]` |

### Independent Oracle & Cross-Binary Parity

- **Hagan SABR vs 50-Digit `mpmath` (Class A):** `< 1e-13` max abs error across exact ATM (`F == K`), near-ATM (`|F/K - 1| = 1e-10`), `β ∈ {0, 0.5, 1}`, and deep equity/crypto wings (`max |ARM64 - Scalar-C| = 2.22e-16`).
- **Heston Little Trap vs `QuantLib.AnalyticHestonEngine` (192-pt) & `scipy.integrate.quad` (Class A/B):** `< 1e-11` relative error across all 8 SPX, Deribit BTC, 7d, 2Y, and Feller-violated/satisfied oracle regimes (`QuantLib` vs `scipy.integrate.quad` baseline agreement: `4.04e-16` rel; 5,000-model grid `max |RMSE_ARM64 - RMSE_ScalarC| = 3.87e-12`).
- **Breeden-Litzenberger Arbitrage Flagger:** Flags **`68/196`** negative-density strikes (`min f_Q(K) = -1.8017e-02` at `K = 5.0`) on the classic Hagan `T = 5y, ν = 1.10` wing stress test.
- **Mach-O Binary & I/O Hardening:**
  - `dist/smile_arm64`: **`33,144 B`** (`<= 65,536 B`), `4,420` instructions, **`1,466`** NEON `.2d`/`.16b` ops, `nm -u` empty, valid `codesign -vvv`, `mov x*,sp = 0`, `xzr/wzr = 0`, `x18 = 0`, `bad_sp = 0`, `.long = 0`.
  - Private immutable input snapshot via `SYS_open` → `SYS_fstat64` → `SYS_mmap(MAP_ANON)` → EINTR `SYS_read` loop (zero mutable file-backed `mmap` TOCTOU).
  - TOCTOU-free output writer: opens output WITHOUT `O_TRUNC`, checks `(st_dev, st_ino)` against input via `SYS_fstat64` (exits `7` without truncating on same-path or hardlink alias), calls `SYS_ftruncate`, writes with EINTR retry, and checks `SYS_close`.
  - Strict IEEE-754 `0x7FF` finiteness check rejecting both `NaN` and `±Inf` on inputs (`exit 4`) and outputs (`exit 8`).

### Shipped Binary SHA-256 Receipts

| Binary | Path | Size | SHA-256 |
|---|---|---:|---|
| Raw ARM64+NEON | `dist/smile_arm64` | `33,144 B` | `319b05127a55c623e605224665bc6f0f625a8ade0b7c8f3c44f6391c4a4a9ac3` |
| Fair NEON-C | `baselines/c/smile_c_simd` | `67,616 B` | `aaa17b44b53744b8655850f9617853986966f2f97fcaf6f3afe82edf5db6c31c` |
| Scalar-C | `baselines/c/smile_c` | `51,224 B` | `91979931cdc36b73f41c06df747024b67bd6173fa9efadaf74526cf441b3f96a` |

---

## Scope, Limitations & Where We Lose

1. **Hagan (2002) Negative-Density Wing Pathology:** Hagan's asymptotic expansion is famous for producing negative risk-neutral probability densities (`∂²C/∂K² < 0`) at low strikes under high vol-of-vol (`ν`) or long maturities (`T`). Our engine explicitly flags these violations (`68/196` strikes on our `T=5y, ν=1.10` stress test), but **does not repair them**; arbitrage-free extreme-wing extrapolation requires PDE finite-difference SABR (Hagan et al. 2014) or SSVI parameterization.
2. **Single-Expiry Smiles vs. Arbitrage-Free Term-Structure Surfaces:** Each SPX and Deribit BTC expiry is calibrated independently (zero multi-expiry pooling). Independent per-expiry calibration does not enforce calendar-spread no-arbitrage (`∂(σ²T)/∂T ≥ 0`) across expiries; joint surface fitting requires time-dependent Heston, SSVI, or local-stochastic volatility models.
3. **Weak Heston `(κ, θ, σ_v)` Identification & Feller Violations:** On a single maturity slice, mean-reversion speed `κ` and long-run variance `θ` are weakly identified (`κ` hits the `25.0` box cap on SPX 53d, and `σ_v` hits `4.0` on all three Deribit BTC slices with negative Feller margins from `-12.52` to `-8.06`). Steep short-dated equity and crypto wings reflect jump risk and rough volatility that single-factor diffusive Heston can only approximate by violating `2κθ > σ_v²`.
4. **Fixed 64-Point Quadrature Truncation at Extreme Regimes:** The fixed 2-panel composite Gauss-Legendre rule (`16` on `[0, 12]` + `48` on `[12, 340]`) paired with the Black-76 control variate achieves `< 1e-11` relative accuracy across standard 7-day to 2-year equity and crypto chains, but ultra-short maturities (`T < 1 day`) or vanishing total variance (`v₀ T < 10⁻⁴`) push characteristic-function mass beyond `u = 340` and require adaptive domain scaling or COS / Gauss-Lobatto quadrature.
5. **Honest Comparison Against NEON-C & Portability Tradeoffs:** Our fair `-O3 -mcpu=native` NEON-C baseline is already highly optimized (`19.21 ms` vs ARM64's `13.52 ms` on 730k Heston valuations, and `2.88 ms` vs `2.75 ms` on 20× SABR LM). Porting our exact 4-strike 8-accumulator blocked dot product and single-`exp` `[8/8]` minimax `erfcx` directly into C intrinsics would close much of the remaining gap while preserving C maintainability. Conversely, `dist/smile_arm64` is strictly Apple Silicon macOS-only (direct XNU `svc #0x80` syscalls) and does not run on x86_64 or Linux without a separate backend.

---

## Reproducible Offline Verification

```bash
bash scripts/verify.sh
```

`scripts/verify.sh` runs all 6 gates end-to-end offline: read-only SHA-256 manifest verification, clean rebuild of `dist/smile_arm64` and both `-Werror` C baselines, Mach-O/codesign/`nm -u`/`otool -tvj` binary hygiene, 1:1 binary SHA-256 receipt check against `data/benchmark_results.json`, full pytest parity + ULP + TOCTOU hardening suite, and static lint / zero-workflow checks.

---

## License

MIT License — Copyright (c) 2026 Md Deluair Hossen.
