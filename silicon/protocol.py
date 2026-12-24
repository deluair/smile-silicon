"""Binary wire protocol and deterministic exit codes for smile-silicon.

Shared across `dist/smile_arm64`, `baselines/c/smile_c`, `baselines/c/smile_c_simd`,
and all Python test/benchmark harnesses.
"""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

MAGIC_IN = b"SMIL"
MAGIC_OUT = b"SMIO"
PROTOCOL_VERSION = 1
HEADER_BYTES = 64

# Operational modes
MODE_SABR_EVAL = 0       # Vectorized Hagan SABR + ATM limit + Black-76 + Breeden-Litzenberger arb diagnostic
MODE_SABR_CALIB = 1      # Levenberg-Marquardt SABR calibration (alpha, rho, nu | fixed beta) + BL diagnostic
MODE_HESTON_GRID = 2     # Albrecher Little Trap 160-pt Kahl-Jäckel GL + BS-CV batched grid / multi-strike
MODE_HESTON_CALIB = 3    # Damped Levenberg-Marquardt Heston calibration (v0, kappa, theta, sigma_v, rho)
MODE_ULP_PROBE = 4       # Direct binary ULP probe (exp_2d, ln_2d, sin_2d, cos_2d, atan2_2d, norm_cdf_2d)

# Safety limits
MAX_STRIKES = 65536
MAX_BATCH = 65536
MAX_ITER_LIMIT = 200
MAX_INPUT_BYTES = 64 * 1024 * 1024  # 64 MiB hard cap
MAX_OUTPUT_BYTES = 256 * 1024 * 1024  # 256 MiB hard allocation cap (EXIT_MMAP_FAIL)

# Deterministic exit codes (tested explicitly for exact code, never `!= 0`)
EXIT_OK = 0
EXIT_BAD_ARGS = 1
EXIT_IO_READ = 2
EXIT_BAD_HEADER = 3
EXIT_DOMAIN_ERR = 4
EXIT_IO_WRITE = 5
EXIT_MMAP_FAIL = 6
EXIT_ALIAS_ERR = 7
EXIT_NONFINITE_OUT = 8

# Input header (64 bytes, 16-byte aligned):
#   magic (4s), version (u32), mode (u32), flags (u32),
#   n_strikes (u64), n_batch (u64), max_iter (u64),
#   reserved0 (u64), reserved1 (u64), reserved2 (u64)
IN_HDR_FMT = "<4sIIIQQQQQQ"
assert struct.calcsize(IN_HDR_FMT) == HEADER_BYTES

# Output header (64 bytes, 16-byte aligned):
#   magic (4s), version (u32), mode (u32), status (u32),
#   n_strikes (u64), n_batch (u64), elapsed_ticks (u64),
#   cntfrq_hz (u64), n_aux0 (u64), n_aux1 (u64)
OUT_HDR_FMT = "<4sIIIQQQQQQ"
assert struct.calcsize(OUT_HDR_FMT) == HEADER_BYTES


def ticks_to_ns(ticks: int, cntfrq_hz: int) -> int:
    """Overflow-safe integer conversion from CNTVCT_EL0 ticks to nanoseconds."""
    if cntfrq_hz <= 0:
        raise ValueError(f"Invalid CNTFRQ_EL0: {cntfrq_hz}")
    q, r = divmod(ticks, cntfrq_hz)
    return q * 1_000_000_000 + (r * 1_000_000_000) // cntfrq_hz


def pack_sabr_eval_input(
    strikes: Any,
    *,
    forward: float,
    maturity: float,
    rate: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
    dk_fd: float = 1.0,
) -> bytes:
    """Pack Mode 0 (SABR Smile + Breeden-Litzenberger) binary input."""
    import numpy as np

    k = np.ascontiguousarray(strikes, dtype=np.float64)
    n = int(k.size)
    hdr = struct.pack(IN_HDR_FMT, MAGIC_IN, PROTOCOL_VERSION, MODE_SABR_EVAL, 0, n, 1, 0, 0, 0, 0)
    params = struct.pack("<8d", forward, maturity, rate, alpha, beta, rho, nu, dk_fd)
    return hdr + params + k.tobytes()


def pack_sabr_calib_input(
    batches: list[dict[str, Any]],
    *,
    max_iter: int = 40,
) -> bytes:
    """Pack Mode 1 (Batched SABR LM Calibration) binary input.

    All batches share `n_strikes` (each batch provides 8-double param header +
    3*n_strikes doubles: strikes, iv_mkt, weights).
    """
    if not batches:
        raise ValueError("batches must be non-empty")
    import numpy as np

    n = int(np.asarray(batches[0]["strikes"]).size)
    b = len(batches)
    hdr = struct.pack(
        IN_HDR_FMT, MAGIC_IN, PROTOCOL_VERSION, MODE_SABR_CALIB, 0, n, b, max_iter, 0, 0, 0
    )
    chunks = [hdr]
    for item in batches:
        k = np.ascontiguousarray(item["strikes"], dtype=np.float64)
        iv = np.ascontiguousarray(item["iv_mkt"], dtype=np.float64)
        w = np.ascontiguousarray(item.get("weights", np.ones(n, dtype=np.float64)), dtype=np.float64)
        if k.size != n or iv.size != n or w.size != n:
            raise ValueError("All SABR calibration batches must have matching strike counts")
        params = struct.pack(
            "<8d",
            float(item["forward"]),
            float(item["maturity"]),
            float(item["rate"]),
            float(item["beta"]),
            float(item["alpha0"]),
            float(item["rho0"]),
            float(item["nu0"]),
            float(item.get("dk_fd", 1.0)),
        )
        chunks.extend([params, k.tobytes(), iv.tobytes(), w.tobytes()])
    return b"".join(chunks)


def pack_heston_grid_input(
    *,
    forward: float,
    maturity: float,
    rate: float,
    strikes: np.ndarray,
    market_prices: np.ndarray,
    weights: np.ndarray,
    v0: np.ndarray,
    kappa: np.ndarray,
    theta: np.ndarray,
    sigma_v: np.ndarray,
    rho: np.ndarray,
    flags: int = 0,
) -> bytes:
    """Pack Mode 2 (Heston Little Trap 64-pt Quadrature Parameter-Grid / Multi-Strike) input.

    flags bit 0 = 1: summary-only output (4 doubles per param set);
    flags bit 0 = 0: summary (4*N_P) + full price matrix (N_P * N_K doubles).
    """
    import numpy as np

    k = np.ascontiguousarray(strikes, dtype=np.float64)
    cm = np.ascontiguousarray(market_prices, dtype=np.float64)
    w = np.ascontiguousarray(weights, dtype=np.float64)
    n_k = int(k.size)
    if cm.size != n_k or w.size != n_k:
        raise ValueError("strikes, market_prices, weights must have identical length")

    p_arrays = [np.ascontiguousarray(a, dtype=np.float64) for a in (v0, kappa, theta, sigma_v, rho)]
    n_p = int(p_arrays[0].size)
    if any(a.size != n_p for a in p_arrays):
        raise ValueError("All Heston parameter arrays must have identical length")

    hdr = struct.pack(
        IN_HDR_FMT, MAGIC_IN, PROTOCOL_VERSION, MODE_HESTON_GRID, flags, n_k, n_p, 0, 0, 0, 0
    )
    mkt = struct.pack("<8d", forward, maturity, rate, 0.0, 0.0, 0.0, 0.0, 0.0)
    return b"".join([hdr, mkt, k.tobytes(), cm.tobytes(), w.tobytes(), *(a.tobytes() for a in p_arrays)])


def pack_heston_calib_input(
    *,
    forward: float,
    maturity: float,
    rate: float,
    strikes: np.ndarray,
    market_prices: np.ndarray,
    weights: np.ndarray,
    starts: np.ndarray,
    max_iter: int = 40,
) -> bytes:
    """Pack Mode 3 (Heston Damped LM Calibration) input.

    `starts` has shape (N_starts, 5): columns [v0, kappa, theta, sigma_v, rho].
    """
    import numpy as np

    k = np.ascontiguousarray(strikes, dtype=np.float64)
    cm = np.ascontiguousarray(market_prices, dtype=np.float64)
    w = np.ascontiguousarray(weights, dtype=np.float64)
    st = np.ascontiguousarray(starts, dtype=np.float64)
    if st.ndim != 2 or st.shape[1] != 5:
        raise ValueError("starts must have shape (n_starts, 5)")
    n_k = int(k.size)
    n_s = int(st.shape[0])
    hdr = struct.pack(
        IN_HDR_FMT, MAGIC_IN, PROTOCOL_VERSION, MODE_HESTON_CALIB, 0, n_k, n_s, max_iter, 0, 0, 0
    )
    mkt = struct.pack("<8d", forward, maturity, rate, 0.0, 0.0, 0.0, 0.0, 0.0)
    return b"".join([hdr, mkt, k.tobytes(), cm.tobytes(), w.tobytes(), st.tobytes()])


def pack_ulp_probe_input(x: Any, y: Any) -> bytes:
    """Pack Mode 4 (Direct Binary ULP Probe) input."""
    import numpy as np

    xa = np.ascontiguousarray(x, dtype=np.float64)
    ya = np.ascontiguousarray(y, dtype=np.float64)
    if xa.size != ya.size:
        raise ValueError("x and y must have identical length")
    n = int(xa.size)
    hdr = struct.pack(IN_HDR_FMT, MAGIC_IN, PROTOCOL_VERSION, MODE_ULP_PROBE, 0, n, 1, 0, 0, 0, 0)
    return hdr + xa.tobytes() + ya.tobytes()


def unpack_output(raw: bytes) -> dict[str, Any]:
    """Unpack binary output from any of the 3 engines (`arm64`, `neon_c`, `scalar_c`)."""
    if len(raw) < HEADER_BYTES:
        raise ValueError(f"Output too short: {len(raw)} bytes")
    magic, version, mode, status, n_strikes, n_batch, elapsed_ticks, cntfrq_hz, n_aux0, n_aux1 = (
        struct.unpack_from(OUT_HDR_FMT, raw, 0)
    )
    if magic != MAGIC_OUT:
        raise ValueError(f"Bad output magic: {magic!r}")
    if version != PROTOCOL_VERSION:
        raise ValueError(f"Unsupported output version: {version}")
    import numpy as np

    payload = np.frombuffer(raw, dtype=np.float64, offset=HEADER_BYTES).copy()
    out: dict[str, Any] = {
        "mode": mode,
        "status": status,
        "n_strikes": n_strikes,
        "n_batch": n_batch,
        "elapsed_ticks": elapsed_ticks,
        "cntfrq_hz": cntfrq_hz,
        "elapsed_ns": ticks_to_ns(elapsed_ticks, cntfrq_hz),
        "n_aux0": n_aux0,
        "n_aux1": n_aux1,
    }
    if mode == MODE_SABR_EVAL:
        arr = payload.reshape(n_strikes, 4)
        out["sigma"] = arr[:, 0]
        out["call_price"] = arr[:, 1]
        out["bl_density"] = arr[:, 2]
        out["arb_flag"] = arr[:, 3]
    elif mode == MODE_SABR_CALIB:
        stride = 8 + 4 * n_strikes
        arr = payload.reshape(n_batch, stride)
        out["summary"] = arr[:, :8]
        out["smile"] = arr[:, 8:].reshape(n_batch, n_strikes, 4)
    elif mode == MODE_HESTON_GRID:
        s_len = n_batch * 4
        out["summary"] = payload[:s_len].reshape(n_batch, 4)
        if payload.size > s_len:
            out["prices"] = payload[s_len:].reshape(n_batch, n_strikes)
        else:
            out["prices"] = None
    elif mode == MODE_HESTON_CALIB:
        stride = 8 + n_strikes
        arr = payload.reshape(n_batch, stride)
        out["summary"] = arr[:, :8]
        out["prices"] = arr[:, 8:]
    elif mode == MODE_ULP_PROBE:
        arr = payload.reshape(n_strikes, 6)
        out["exp"] = arr[:, 0]
        out["ln"] = arr[:, 1]
        out["sin"] = arr[:, 2]
        out["cos"] = arr[:, 3]
        out["atan2"] = arr[:, 4]
        out["norm_cdf"] = arr[:, 5]
    else:
        raise ValueError(f"Unknown mode in output: {mode}")
    return out
