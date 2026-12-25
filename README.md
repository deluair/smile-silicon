# smile-silicon

![smile-silicon banner](assets/header.jpg)

**Raw Apple Silicon ARM64 + 128-bit NEON FP64 Volatility Smile & Stochastic Volatility Engine** — emitted directly from pure-Python 32-bit AArch64 machine-code words into a standalone, ad-hoc signed **`33,144`-byte (`32.4 KiB`)** macOS Mach-O executable (`dist/smile_arm64`) with **zero C compiler, zero assembler, zero linker, and zero `libc`/`libm` imports** (`nm -u` empty).

Implements the two workhorse quantitative finance smile models in hand-scheduled AArch64+NEON:
1. **Hagan et al. (2002) SABR Implied Volatility + Exact-at-Zero Cancellation-Free Rationalized `log1p` Guard (`< 1e-15` near ATM, zero `0/0` cancellation) + Vectorized Levenberg-Marquardt Calibration `(α, ρ, ν | β)` + Breeden-Litzenberger Negative-Density Flagger (`e^{rT} ∂²C/∂K² < 0`) + Strict Negative-Vol/Negative-Price Rejection (`exit 4`)**.
2. **Heston (1993) Stochastic Volatility via Albrecher et al. (2007) "Little Trap" Characteristic Function + Fixed 160-Point 2-Panel Kahl-Jäckel Exponential-Mapped Gauss-Legendre Quadrature (`u = -ln(x)/0.003`: `124` nodes on `x ∈ [0.02, 1]` + `36` tail nodes on `x ∈ [0, 0.02]`, `u_max = 3,579`) + Exact Black-76 Control Variate + Batched Parameter-Grid Screening (`5,000 × 146 = 730,000` option valuations in `32.81 ms`, `22.25M` prices/sec, `0` negative prices) + Damped Levenberg-Marquardt Calibration `(v₀, κ, θ, σ_v, ρ)`**.

---

## Measured Interleaved Benchmark Shootout (Apple M5 Max, arm64)

All three native binaries execute the **exact same 160-point Kahl-Jäckel quadrature nodes, LM stopping rules, pre-touched buffers allocated outside the timer, and compute-only `ISB` + `CNTVCT_EL0` / `CNTFRQ_EL0` timing boundaries** in rotating interleaved runs (`9–11` reps after warmup). Our matched **NEON-C** baseline (`baselines/c/smile_c_simd.c`, `84,208 B`, `clang -O3 -mcpu=native`) implements **every single optimization** of `dist/smile_arm64`: 4-node interleaved Heston CF, 4-strike 8-accumulator Stage B contraction, single-`exp` + `[8/8]` minimax `erfcx` control variate, hoisted SABR Jacobian invariants, and NEON RMSE accumulation. Scalar-C (`baselines/c/smile_c.c`, `-O3 -fno-tree-vectorize -fno-slp-vectorize`) uses standard scalar `libm` (`-lm`) with the same models, quadrature nodes, and stopping rules.

| Workload | Raw ARM64+NEON (`32.4 KiB`) | Matched NEON-C (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | Python / QuantLib `1.44.1` / SciPy | Ratio vs NEON-C | Speedup vs Scalar-C | Speedup vs Python/QL |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Mode 0:** SABR Smile + Breeden-Litzenberger (`146` strikes) | **`10.83 µs`** | `11.56 µs` | `13.60 µs` | — | **`1.07×`** | **`1.26×`** | — |
| **Mode 1:** Batched SABR LM Calib (`20×` SPX, `146` strikes; equal `9` iters) | `1.73 ms` (`9` it) | **`1.44 ms`** (`9` it) | `2.34 ms` (`9` it) | `15.18 ms` (SciPy) | `0.83×` | **`1.35×`** | **`8.8×`** |
| **Mode 2:** Heston Little Trap Screen (`5,000 × 146 = 730,000` prices, `160-pt`) | **`32.81 ms`** | `33.17 ms` | `87.07 ms` | `18,170.0 ms` (`181.7 ms` × 100 extrap., QL 160-pt) | **`1.01×`** | **`2.65×`** | **`554×`** (extrap.) |
| **Mode 3:** Heston 5-Start Damped LM Calib (`146` strikes, `40` it/start) | `14.64 ms` | **`14.43 ms`** | `38.31 ms` | — | `0.99×` | **`2.62×`** | — |

> **Hardware Timer & Extrapolation Disclosures:**
> - **Timer Resolution (`CNTFRQ_EL0`):** Each binary queries its own live `CNTFRQ_EL0` (`24,000,000 Hz` = `41.67 ns/tick` for `dist/smile_arm64` built with `LC_BUILD_VERSION` macOS 14.0 SDK compatibility scaling vs `1,000,000,000 Hz` native 1 GHz on `clang`-linked binaries). On Mode 0, the `+0.73 µs` difference spans `17` ticks of the 24 MHz counter.
> - **QuantLib Extrapolation:** QuantLib `AnalyticHestonEngine` (`160`-pt Gauss-Laguerre) was measured directly on `50` models × `146` strikes (`181.70 ms` median) and linearly extrapolated `× 100` to `5,000` models (`18,170.0 ms`).
> - **Equal-Work Verification:** On Mode 1, all three native engines converged in the exact same iteration count (`arm64=9`, `neon_c=9`, `scalar_c=9`) to identical RMSE (`61.4694 bps`). On Mode 3, all three engines ran identical iterations (`[40, 40, 40, 40, 40]`) across all 5 starts.

![smile-silicon benchmark and market fits](assets/smile_benchmark.png)

---

## Architecture Highlights (Raw ARM64+NEON vs Matched Clang `-O3 -mcpu=native`)

1. **Interleaved 4-Node (`2 × .2d`) Albrecher "Little Trap" Stage A:** `_heston_stage_a_4node` keeps 4 quadrature nodes simultaneously in flight across all 40 iterations (`160` Kahl-Jäckel nodes total) using interleaved 4-wide Estrin kernels (`_exp_4d`, `_sincos_4d`, `_ln_4d`, `_atan2_4d`) while hoisting all 8 Heston parameter vectors in `v24..v31`.
2. **Phase-Separated 4-Strike, 8-Accumulator `LDP Q` Streaming Contraction (Stage B):** `_heston_eval_strikes_4x` evaluates 4 strikes simultaneously per pass over the L1-resident `phi_re`/`phi_im` arrays using 8 auto-incrementing row pointers (`LDP Q` post-index), executing all 8 cosine `FMLA.2D` ops before all 8 sine `FMLS.2D` ops so every accumulator has full 8-instruction latency separation.
3. **Single-`exp` Black-76 Control Variate with Zero-Branch `[8/8]` Minimax `erfcx`:** Using the exact Black-Scholes identity $K e^{-d_2^2/2} \equiv F e^{-d_1^2/2}$, all 4 strikes share **one** `_exp_4d(-0.5 d₁²)` call plus two zero-spill, zero-branch Estrin `[8/8]` rational `erfcx_88_4d` evaluations (`max rel err = 9.4e-16 < 1.0e-15` across `[0, 6.0]`).
4. **Compact Zero-Dependency Footprint:** `dist/smile_arm64` achieves within **1–2%** of `clang -O3 -mcpu=native` matched NEON-C on Heston Modes 2 & 3 (`1.01×` / `0.99×`) in **`33,144 B` (`32.4 KiB`)** — **`2.54×` smaller** than `baselines/c/smile_c_simd` (`84,208 B`) with zero `libc`/`libm` imports.

---

## Real Primary-Source Market Data & Calibration Results (Zero Mock Data)

All market datasets and receipts are SHA-256 pinned in [`data/manifest.json`](data/manifest.json) and verified read-only (with duplicate-key rejection, metadata validation, and exact disk file-set checks) by `python3 scripts/fetch_data.py --verify --require-receipts`:

- **Cboe S&P 500 (SPX) Single-Expiry Smile (`2013-06-24`, `53.0d`):** Extracted from CRAN `RND` v1.2 (`sp500.2013.06.24.rda`, `146` active two-sided OTM strikes `K = 1,000..1,810`, ATM put-call parity forward `F = 1568.45`, risk-free rate `r = 0.06084%` derived from FRED `DTB3 = 0.06%` ACT/360 bank-discount rate converted to ACT/365 continuous yield).
- **Deribit Public BTC Options Chain (`2026-12-24T15:22:19Z`):** Live European coin-settled BTC options from `get_book_summary_by_currency?currency=BTC&kind=option`, grouped strictly by **exact individual expiry date (zero multi-expiry pooling)**. Every individual expiry uses **one canonical median futures forward** (`forward`, Black-76 `r = 0`) consistently across OTM selection, `forward_equiv_usd = mark_price_coin * forward`, put-call parity `call_equiv_usd`, Black-76 IV inversion, and SABR/Heston calibration (`raw_underlying_price` preserved per row for audit transparency).

| Market Slice | Maturity | Strikes | Canonical Forward | Calibrated SABR Fit | Calibrated Heston Fit (5,000-Grid + 5-Start LM) |
|---|---:|---:|---:|---|---|
| **Cboe SPX (`2013-08-16`)** | 53.0d | 146 | 1,568.45 | β=0.5: α=7.1048, ρ=-0.7447, ν=1.5683 (**61.5 bps**, `0` BL arb flags) | v₀=0.0221, κ=25.0, θ=0.0476, σ_v=2.191, ρ=-0.7957 (**RMSE=$0.1347** / `0.86 bps F`, Feller=`-2.42`, iters=`40/40`) |
| Deribit BTC `29JAN27` | 35.7d | 76 | $49,482.23 | α=0.5669, ρ=-0.3882, ν=2.8201 (146.2 bps, 33.7 µs) | RMSE=$37.17 (7.5 bps F), Feller=-12.25, iters=50/50 |
| Deribit BTC `24SEP27` | 273.7d | 67 | $50,713.61 | α=0.5700, ρ=-0.4286, ν=0.9050 (61.5 bps, 31.0 µs) | RMSE=$47.71 (9.4 bps F), Feller=-10.24, iters=50/50 |
| Deribit BTC `26MAR27` | 91.7d | 66 | $49,767.42 | α=0.5681, ρ=-0.4092, ν=1.6608 (115.1 bps, 29.3 µs) | RMSE=$44.24 (8.9 bps F), Feller=-8.03, iters=50/50 |

---

## Numerical Precision, Direct Binary ULP & Hardening Verification

### Direct Binary ULP Audit (`Mode 4`, `1,219` Probes vs 50-Digit `mpmath`)

| Transcendental Kernel | Measured Max ULP (`dist/smile_arm64`) | Edge Cases Verified Directly on Binary |
|---|---:|---|
| `_exp_2d` (Deg-13 Estrin + split-k) | **`2 ULP`** | Underflow `-746/-750 → 0` (`True`), subnormals (`-740`), overflow `+710/+750 → +Inf` (`True`) |
| `_ln_2d` (Centered mantissa + Deg-19 Estrin) | **`2 ULP`** | Smallest subnormal `5e-324` (`0 ULP`), subnormals max (`0 ULP`), `ln(0) == -Inf` (`True`), `ln(-x) == NaN` (`True`) |
| `_sincos_2d` (3-part Cody-Waite `π/2` + Estrin) | **`2 / 2 ULP`** | Full Heston phase range `[-500, +500]` |
| `_atan2_2d` (12-term Estrin Chebyshev minimax) | **`2 ULP`** | All 4 quadrants + IEEE-754 signed-zero `atan2(-0.0, -1.0) == -π` (`True`) |
| `_norm_cdf_2d` (1-FMA Dekker + Cody I/II/III) | **`4 ULP`** | Deep tail accuracy across `[-12, +12]` |

### Independent Oracle & Cross-Binary Parity (Price-Relative & Forward-Relative)

- **Hagan SABR vs 50-Digit `mpmath` (Class A):** `< 1e-13` max abs error across exact ATM (`F == K`), near-ATM (`|F/K - 1| = 1e-10`, `|z| = 1.1e-4`, `|z| = 5e-3` with `ρ = +0.95`), `β ∈ {0, 0.5, 1}`, and equity/crypto wings (`max |ARM64 - Scalar-C| = 2.22e-16`, `max |ARM64 - NEON-C| = 0.00e+00`).
- **Heston Little Trap vs `QuantLib` (192-pt) & Multi-Panel `scipy.integrate.quad`:**
  - **Core 8 oracle regimes (SPX, BTC, 7d, 2Y, Feller-violated/satisfied):** max **price-relative** error **`4.74e-13`**, max **forward-relative** error **`1.31e-14`** (QuantLib vs SciPy baseline agreement: `1.46e-12` price-rel / `4.04e-16` fwd-rel).
  - **Fitted BTC extreme wings (`σ_v = 4.0`, `29JAN27 K=15k/120k`, `26MAR27 K=200k`, `24SEP27 K=220k`):** max **price-relative** error **`8.32e-09`**, max **forward-relative** error **`1.17e-10`**.
  - **730,000-valuation SPX parameter grid (`5,000 × 146`):** **`0` negative prices** (`min price = 3.028e-09`; extreme slow-decay tail model `3820`, `K=1790` returns **`0.000137265`** vs reference `0.000137381`, price-rel `8.43e-04` / fwd-rel `7.39e-11`; `max |RMSE_ARM64 - RMSE_ScalarC| = 3.44e-12`, `max |RMSE_ARM64 - RMSE_NEONC| = 1.23e-13`).
- **Breeden-Litzenberger Arbitrage Flagger:** Flags **`68/196`** negative-density strikes (`min f_Q(K) = -1.8017e-02` at `K = 5.0`) on the classic Hagan `T = 5y, ν = 1.10` wing stress test.
- **Mach-O Binary, Financial Domain & I/O Hardening:**
  - `dist/smile_arm64`: **`33,144 B` (`32.4 KiB`)** (`<= 65,536 B`), `4,684` instructions, **`1,486`** NEON `.2d`/`.16b` ops, `nm -u` empty, valid `codesign -vvv`, `mov x*,sp = 0`, `xzr/wzr = 0`, `x18 = 0`, `bad_sp = 0`, `.long = 0`.
  - Rejects negative/zero SABR implied volatility (`σ_B ≤ 0`, e.g. `F=K=100, T=5, α=0.2, β=1, ρ=-0.95, ν=3`), negative European call prices (`C < 0`), and all-zero calibration weights (`sum(w) ≤ 0`) with exact **`exit 4` (`EXIT_DOMAIN_ERR`)** across all 3 binaries.
  - Private immutable input snapshot (`SYS_open` → `SYS_fstat64` → `SYS_mmap(MAP_ANON)` → EINTR `SYS_read` loop → checked `SYS_close` failing closed on non-EINTR error), TOCTOU-free output writer (no `O_TRUNC`, post-open `(st_dev, st_ino)` alias check exiting `7` untouched, `SYS_ftruncate`, EINTR `SYS_write`, checked `SYS_close` exiting `5`), `256 MiB` output allocation cap (`exit 6`), and strict IEEE-754 `0x7FF` finiteness guards on inputs (`exit 4`, Modes 0–4) and outputs (`exit 8`, Modes 0–3).

### Shipped Binary SHA-256 Receipts

| Binary | Path | Size | SHA-256 (Apple M5 Max build) |
|---|---|---:|---|
| Raw ARM64+NEON (deterministic) | `dist/smile_arm64` | `33,144 B` | `c85ddb8acd344df23bba18ad2cb19f72f40881fec8988a8c75413fdcc4d6feca` |
| Matched NEON-C (host Clang) | `baselines/c/smile_c_simd` | `84,208 B` | `67141592fd8fe5bc18ece15ea2e1a6357c4252472c1781a835707c898dde8736` |
| Scalar-C (host Clang) | `baselines/c/smile_c` | `51,288 B` | `294d07caf8a61d582d1443a144f374e4e74867537f9680ed9ab15b08c5f8a757` |

---

## Scope, Limitations & Where We Lose

1. **Hagan (2002) Negative-Density Wing Pathology & Invalid Negative Volatilities:** Hagan's asymptotic expansion can yield negative risk-neutral densities (`∂²C/∂K² < 0`) or even negative implied volatilities (`σ_B ≤ 0`) under extreme `ν`, `ρ`, and `T`. Our engine strictly rejects any parameter set producing `σ_B ≤ 0` or `C < 0` (`exit 4`) and flags negative local densities (`68/196` strikes on our `T=5y, ν=1.10` stress test), noting that non-negative local density on a discrete grid is necessary but not sufficient for global arbitrage freedom. Repairing extreme wings requires PDE finite-difference SABR (Hagan et al. 2014) or SSVI.
2. **Single-Expiry Smiles vs. Arbitrage-Free Term-Structure Surfaces:** Each SPX and Deribit BTC expiry is calibrated independently (zero multi-expiry pooling). Independent per-expiry calibration does not enforce calendar-spread no-arbitrage (`∂(σ²T)/∂T ≥ 0`) across expiries.
3. **Weak Heston `(κ, θ, σ_v)` Identification, Feller Violations & Iteration Caps:** On single maturity slices, `(κ, θ)` is weakly identified: SPX 53d hits both its `κ = 25.0` box bound and its `40/40` LM iteration cap (`iters = 40/40`), and all three Deribit BTC slices hit the `σ_v = 4.0` box bound with negative Feller margins (`-12.25` to `-8.03`).
4. **Fixed 160-Point Quadrature Limits at Extreme Ultra-Short Regimes:** The fixed 2-panel Kahl-Jäckel rule (`u_max = 3,579`) achieves `4.74e-13` max price-relative error across all 8 core oracle regimes, `8.32e-09` max price-relative error (`1.17e-10` fwd-rel) across fitted `σ_v = 4.0` BTC deep wings, and zero negative prices across all 730,000 SPX grid valuations; however, ultra-short maturities (`T < 1 day`) or extreme slow-decay tails (`c_∞ < 0.005`, e.g. `m3820 K=1790` at `8.43e-04` price-rel on a `$0.000137` option) still benefit from per-model adaptive quadrature or COS methods.
5. **Where We Lose Against Matched Clang `-O3 -mcpu=native` NEON-C & Portability:** Once every algorithmic optimization is ported 1:1 into `baselines/c/smile_c_simd.c`, Clang `-O3 -mcpu=native` outperforms `dist/smile_arm64` on Mode 1 (`1.44 ms` vs `1.73 ms`, `0.83×`) because the C compiler aggressively inlines `sabr_hagan_iv_precomp_2d` across all 7 Jacobian evaluations without subroutine call/stack spill overhead, and matches us within 1–2% on Heston Modes 2 & 3 (`1.01×` / `0.99×`). Furthermore, `dist/smile_arm64` is strictly Apple Silicon macOS-only (direct XNU `svc #0x80` syscalls) and non-portable to x86_64 or Linux.

---

## Reproducible Offline Verification

```bash
bash scripts/verify.sh
```

`scripts/verify.sh` runs all 6 gates end-to-end offline: read-only SHA-256 manifest verification (with duplicate-key, metadata, and exact disk-set checks), clean rebuild of `dist/smile_arm64` and both `-Werror` C baselines, Mach-O/codesign/`nm -u`/`otool -tvj` binary hygiene, deterministic SHA-256 verification of `dist/smile_arm64` against `data/benchmark_results.json` (while checking C binaries portably across host Clang/M-series builds), full pytest parity + ULP + exit-code `1..8` hardening suite, and static lint / full-repo privacy / zero-workflow checks.

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (smile-silicon):** **No for general production (`1.01×`, statistical tie vs matched NEON-C / LLVM) — Rust / C with explicit NEON intrinsics is the pragmatic choice.** Virtual tie on 730k Heston grid (1.01×; +7% on Mode 0 SABR), while Clang wins 1.20× on SABR LM calibration by aggressively inlining the 7 Jacobian calls; Rust/C captures ~99% of the 554× win over QuantLib. Virtually all of the speedup over scalar C (`2.65×`) and high-level runtimes comes from algorithmic design and 128-bit NEON vectorization — both equally achievable in Rust (`std::arch::aarch64`) or C (`<arm_neon.h>`) with cross-platform portability and compile-time safety. Raw ARM64+NEON's distinct value here is the `33,144 B` zero-libc Mach-O footprint and direct instruction-level auditability.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`730k Heston 160-pt Grid (Mode 0: 1.07×; Mode 1 SABR LM: 0.83×)`) | **`32.81 ms`** (`1.00×`) | `33.17 ms` (**`1.01×`**) | `87.07 ms` (`2.65×`) | 18,170 ms (QuantLib*) (`553.8×` vs QuantLib 1.44.1 (extrap.)) |
| **Binary Footprint & Imports** | **`33,144 B`**, `1,486` `.2d`/`.16b` (`1,971` incl. `Q` ops), **`0` libc/libm imports** | `84,208 B` (`clang`/LLVM; same backend as `rustc`) | `51,288 B` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

---

## Complete 66/66 Apple M5 Max Census Receipt (Dec 25, 2026)

Audited on homogeneous **Apple M5 Max (`arm64`, Apple Clang 21.0.0)** under strict IEEE-754 FP64 (`clang -O3 -mcpu=native -Wall -Wextra -Werror -lm`, zero `-ffast-math`), rotating interleaved `ISB` + `CNTVCT_EL0` / `CNTFRQ_EL0` compute-only trials (`9` reps post-warmup on Mode 2 primary workload: `5,000 × 146 = 730,000` Heston 160-pt valuations):

| Field | Recorded Value |
| :--- | :--- |
| **`arm64_ms`** | **`32.81 ms`** (`32.809750 ms` median, `32.77 ms` min; Mode 0: `10.83 µs`, Mode 1: `1.73 ms`, Mode 3: `14.64 ms`) |
| **`fair_c_ms`** | **`33.17 ms`** (`33.172523 ms` median, `32.76 ms` min; Mode 0: `11.56 µs`, Mode 1: `1.44 ms`, Mode 3: `14.43 ms`) |
| **`live_ratio`** | **`1.011×`** (`1.01×` = `fair_c_ms / arm64_ms`; Mode 0: `1.07×`, Mode 1: `0.83×`, Mode 3: `0.99×`) |
| **`prior_ratio`** | `1.007×` (`1.01×` on Apple M4: `39.51 ms / 39.22 ms`, Dec 24, 2026) |
| **`handicap_fixed`** | Symmetric fixes: ARM64 replaced all 13 non-zeroing `eor.16b v,v,v` stalls with zero-latency `movi.2d #0` and converted 2-branch hot loops (`_heston_eval_strikes_4x` `lp4`, Mode 2 RMSE `_m2_err2` with post-index `ldr_q_post`, `_m2_plp`, SABR `j_loop`/`_eval_sabr_smile`) to 1-branch loops; C-SIMD added `restrict` across all 12 kernel/helper functions (`-mcpu=native` already active). |
| **`c_ffast_math_check`** | **PASS (zero `-ffast-math`)** — verified zero `-ffast-math`/`-Ofast`/`-funsafe-math-optimizations`/`#pragma clang fp`; strict IEEE-754 FP64 parity (`Mode 0` SABR IV max diff `0.00e+00` vs NEON-C / `2.22e-16` vs Scalar-C; `Mode 2` 5,000-model RMSE max diff `1.23e-13` vs NEON-C / `3.44e-12` vs Scalar-C; `0` negative prices across `730,000` valuations; `scripts/verify.sh` 6/6 gates PASS). |
| **`verdict`** | **STATISTICAL TIE (`1.011×` vs matched strict-IEEE-754 NEON-C on Apple M5 Max; `2.65×` vs Scalar-C; `554×` vs QuantLib 1.44.1 extrap.)** — Rust/C with NEON intrinsics recommended for production; raw ARM64+NEON delivers `33,144 B` zero-libc footprint (`22.25M` prices/sec). |

---

## License

MIT License — Copyright (c) 2026 Md Deluair Hossen.
