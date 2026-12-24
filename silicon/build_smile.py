#!/usr/bin/env python3
"""Raw Apple Silicon ARM64 + 128-bit NEON FP64 Mach-O emitter for smile-silicon.

Emits a standalone, ad-hoc signed macOS Apple Silicon executable (`dist/smile_arm64`,
<= 65,536 B) directly from pure-Python 32-bit AArch64 instruction words:
  - Zero C compiler, zero assembler, zero linker, zero libc/libm imports (`nm -u` empty)
  - Direct XNU BSD syscalls (`svc #0x80`), private immutable input copy (zero mutable
    mmap TOCTOU), TOCTOU-free output writer (open without O_TRUNC -> fstat64 alias check
    -> ftruncate -> EINTR write -> checked close)
  - Strict IEEE-754 finiteness guard (0x7FF mask rejecting BOTH NaN and +/-Inf) on BOTH
    inputs (exit 4) AND outputs (exit 8)
  - Hardware `ISB` + `CNTVCT_EL0` / `CNTFRQ_EL0` compute-only cycle timing
  - 4-wide (2x .2d interleaved) Estrin NEON FP64 transcendentals (`exp`, `ln`, `sincos`,
    `atan2`, Dekker-Cody `norm_cdf`) with hoisted v24..v31 loop constants
  - 4-node interleaved Albrecher et al. (2007) "Little Trap" 64-pt composite GL Heston CF
    + 4-strike 8-accumulator LDP-Q streaming contraction + Black-76 control variate
  - Hagan et al. (2002) SABR + smooth 4th-order Taylor ATM limit + Breeden-Litzenberger
    negative-density arbitrage flagger + vectorized NEON LM calibration
"""

from __future__ import annotations

import pathlib
import struct

from silicon.arm64 import Arm64Asm
from silicon.kernels import (
    HCTX_C_MKT,
    HCTX_DF,
    HCTX_F,
    HCTX_K_ARR,
    HCTX_K_LOG,
    HCTX_N_K,
    HCTX_S_SCALE,
    HCTX_SQRT_T,
    HCTX_T,
    HCTX_T_COS,
    HCTX_T_SIN,
    HCTX_W_ARR,
    WS_HLM_J,
    WS_HLM_MAXIT,
    WS_HLM_P0,
    WS_HLM_PM,
    WS_HLM_POUT,
    WS_HLM_PP,
    WS_HLM_SUM,
    WS_PHI_IM,
    WS_PHI_RE,
    emit_bs76_call_2d,
    emit_calib_heston_one,
    emit_calib_sabr_one,
    emit_check_all_finite,
    emit_eval_sabr_smile,
    emit_heston_eval_strikes_4x,
    emit_heston_stage_a_4node,
    emit_kernel_rodata,
    emit_sabr_iv_2d,
    emit_sabr_iv_precomp_2d,
    emit_solve_nxn,
)
from silicon.macho import emit_macho_arm64
from silicon.neon_math import (
    WS,
    emit_atan2_2d,
    emit_atan2_4d,
    emit_erfcx_88_4d,
    emit_exp_2d,
    emit_exp_4d,
    emit_ln_2d,
    emit_ln_4d,
    emit_math_rodata,
    emit_norm_cdf_2d,
    emit_norm_cdf_4d,
    emit_sincos_2d,
    emit_sincos_4d,
    vmov,
)
from silicon.protocol import (
    EXIT_BAD_ARGS,
    EXIT_BAD_HEADER,
    EXIT_DOMAIN_ERR,
    EXIT_MMAP_FAIL,
    EXIT_NONFINITE_OUT,
    HEADER_BYTES,
    MAGIC_IN,
    MAGIC_OUT,
    MAX_BATCH,
    MAX_ITER_LIMIT,
    MAX_OUTPUT_BYTES,
    MAX_STRIKES,
    PROTOCOL_VERSION,
)
from silicon.quadrature_constants import QUAD_N
from silicon.runtime_helpers import (
    emit_exit,
    emit_mmap_anon,
    emit_read_private_input_subroutine,
    emit_write_file_subroutine,
)

WS_SIZE = 0x4000  # 16 KiB scratch arena

# Scalar workspace offsets [WS + 0x000..0x0A0]
WS_IN_BUF = 0x000
WS_IN_SIZE = 0x008
WS_MODE = 0x010
WS_FLAGS = 0x018
WS_N_STRIKES = 0x020
WS_N_BATCH = 0x028
WS_MAX_ITER = 0x030
WS_OUT_PATH = 0x038
WS_OUT_BUF = 0x040
WS_OUT_BYTES = 0x048
WS_CNTFRQ = 0x050
WS_T0 = 0x058
WS_T1 = 0x060
WS_N_AUX0 = 0x068
WS_N_AUX1 = 0x070
WS_IN_DEV = 0x078
WS_IN_INO = 0x080
WS_OUT_DOUBLES = 0x088
WS_IN_DOUBLES = 0x090
WS_HESTON_TMPP = 0x098


def _emit_check_gt0(asm: Arm64Asm, dreg: int, fail_lbl: str) -> None:
    asm.fcmp_d_zero(dreg)
    asm.b_cond("le", fail_lbl)


def _emit_check_ge0(asm: Arm64Asm, dreg: int, fail_lbl: str) -> None:
    asm.fcmp_d_zero(dreg)
    asm.b_cond("lt", fail_lbl)


def _emit_check_unit_open(asm: Arm64Asm, dreg: int, one_reg: int, fail_lbl: str) -> None:
    """Verify -1.0 < dreg < 1.0."""
    asm.fabs_d(15, dreg)
    asm.fcmp_d(15, one_reg)
    asm.b_cond("ge", fail_lbl)


def _emit_check_unit_closed(asm: Arm64Asm, dreg: int, one_reg: int, fail_lbl: str) -> None:
    """Verify 0.0 <= dreg <= 1.0."""
    asm.fcmp_d_zero(dreg)
    asm.b_cond("lt", fail_lbl)
    asm.fcmp_d(dreg, one_reg)
    asm.b_cond("gt", fail_lbl)


def _emit_alloc_pretouched(
    asm: Arm64Asm, size_reg: int, dst_reg: int, tag: str, *, check_cap: bool = True
) -> None:
    """Enforce MAX_OUTPUT_BYTES cap (EXIT_MMAP_FAIL), allocate MAP_ANON, and pre-touch pages outside timer."""
    if check_cap:
        asm.mov_imm64(14, MAX_OUTPUT_BYTES)
        asm.cmp(size_reg, 14)
        cap_ok = f"_capok_{tag}"
        asm.b_cond("ls", cap_ok)
        emit_exit(asm, EXIT_MMAP_FAIL)
        asm.label(cap_ok)
    asm.mov(14, size_reg)  # save size before emit_mmap_anon clobbers x0-x5
    emit_mmap_anon(asm, size_reg, dst_reg, EXIT_MMAP_FAIL)
    # Pre-touch one byte per 4 KiB page so page faults happen outside CNTVCT_EL0 timing
    asm.movz(9, 0)
    asm.movz(10, 0)
    pt_lp = f"_pt_{tag}"
    pt_dn = f"_ptdn_{tag}"
    asm.label(pt_lp)
    asm.cmp(10, 14)
    asm.b_cond("hs", pt_dn)
    asm.add(11, dst_reg, 10)
    asm.str(9, 11, 0)
    asm.add_imm(10, 10, 1, shift12=True)
    asm.b(pt_lp)
    asm.label(pt_dn)


def _emit_heston_stage0_precompute(asm: Arm64Asm, tag: str) -> None:
    """Compute df=exp(-r*T), k_log[m]=ln(F/K[m]), s_scale[m]=df*sqrt(F*K[m]),
    and 160-node T_cos/T_sin trig tables via _sincos_4d (4 nodes per step!).
    Reads HCTX_{F,T,K_ARR,K_LOG,S_SCALE,T_COS,T_SIN,N_K}; expects d2 = r on entry.
    Writes HCTX_DF and HCTX_SQRT_T. Clobbers x9..x15, x19..x27, v0..v23.
    """
    # Compute df = exp(-r*T) and sqrt(T)
    asm.ldr_d(0, WS, HCTX_T)
    asm.fsqrt_d(1, 0)
    asm.str_d(1, WS, HCTX_SQRT_T)
    asm.fmul_d(0, 0, 2)            # r * T
    asm.fneg_d(0, 0)
    asm.dup_2d_elem0(0, 0)
    asm.bl("_exp_2d")
    asm.str_d(0, WS, HCTX_DF)      # df = exp(-r*T)

    asm.ldr(19, WS, HCTX_N_K)      # n_k
    asm.ldr(20, WS, HCTX_K_ARR)
    asm.ldr(21, WS, HCTX_K_LOG)
    asm.ldr(22, WS, HCTX_S_SCALE)
    asm.ldr(23, WS, HCTX_T_COS)
    asm.ldr(24, WS, HCTX_T_SIN)

    # Hoist F, df in v24, v25
    asm.add_imm(9, WS, HCTX_F)
    asm.ld1r_2d(24, 9)             # v24 = F
    asm.add_imm(9, WS, HCTX_DF)
    asm.ld1r_2d(25, 9)             # v25 = df

    asm.movz(25, 0)                # m = 0 (x25 is preserved across all math calls!)
    lp_m = f"_hs0_{tag}_m"
    dn_m = f"_hs0_{tag}_mdn"
    asm.label(lp_m)
    asm.cmp(25, 19)
    asm.b_cond("hs", dn_m)

    # k_log[m] = ln(F / K[m]), s_scale[m] = df * sqrt(F * K[m])
    asm.ldr_d_reg_lsl3(1, 20, 25)  # K[m]
    asm.fmul_d(2, 24, 1)           # F * K[m]
    asm.fsqrt_d(2, 2)
    asm.fmul_d(2, 25, 2)           # df * sqrt(F * K[m])
    asm.str_d_reg_lsl3(2, 22, 25)  # s_scale[m]

    asm.fdiv_d(0, 24, 1)           # F / K[m]
    asm.dup_2d_elem0(0, 0)
    asm.bl("_ln_2d")               # d0 = k_log[m]
    asm.str_d_reg_lsl3(0, 21, 25)
    asm.dup_2d_elem0(26, 0)        # v26 = k_log[m] (preserved across _sincos_4d!)

    # Compute 160 trig values (40 iters x 4 nodes via _sincos_4d + LDP/STP Q!)
    asm.adr(26, "c_quad_u")        # x26 = QUAD_U ptr
    asm.lsl_imm(10, 25, 10)        # m * 1024
    asm.add(10, 10, 25, shift_lsl=8)  # m * 1280
    asm.add(27, 23, 10)            # x27 = T_cos + m*1280
    asm.add(14, 24, 10)            # ts_row_ptr
    asm.str(14, WS, 0x0A0)
    asm.movz(12, 0)                # byte offset 0..1280
    asm.str(12, WS, 0x0A8)

    lp_j = f"_hs0_{tag}_j"
    dn_j = f"_hs0_{tag}_jdn"
    asm.label(lp_j)
    asm.ldr(12, WS, 0x0A8)
    asm.cmp_imm(12, QUAD_N * 8)
    asm.b_cond("hs", dn_j)
    asm.add(10, 26, 12)
    asm.ldp_q(0, 1, 10, 0)         # u0, u1 (4 nodes!)
    asm.fmul_2d(0, 0, 26)          # u0 * k_log[m]
    asm.fmul_2d(1, 1, 26)          # u1 * k_log[m]
    asm.bl("_sincos_4d")           # v0=s0, v1=c0, v2=s1, v3=c1
    asm.ldr(12, WS, 0x0A8)
    asm.add(10, 27, 12)
    asm.stp_q(1, 3, 10, 0)         # store c0, c1 -> T_cos[m, j..j+3]
    asm.ldr(14, WS, 0x0A0)
    asm.add(10, 14, 12)
    asm.stp_q(0, 2, 10, 0)         # store s0, s1 -> T_sin[m, j..j+3]
    asm.add_imm(12, 12, 32)
    asm.str(12, WS, 0x0A8)
    asm.b(lp_j)
    asm.label(dn_j)

    asm.add_imm(25, 25, 1)
    asm.b(lp_m)
    asm.label(dn_m)


def build_smile_binary(out_path: pathlib.Path) -> dict:
    asm = Arm64Asm()

    # ================================================================
    # _start(x0=argc, x1=argv)
    # ================================================================
    asm.label("_start")
    asm.cmp_imm(0, 3)
    asm.b_cond("eq", "_args_ok")
    emit_exit(asm, EXIT_BAD_ARGS)

    asm.label("_args_ok")
    asm.ldr(19, 1, 8)              # x19 = argv[1] (in_path)
    asm.ldr(20, 1, 16)             # x20 = argv[2] (out_path)

    # Allocate 16 KiB workspace arena -> WS (x28)
    asm.movz(0, WS_SIZE)
    emit_mmap_anon(asm, 0, WS, EXIT_MMAP_FAIL)
    asm.str(20, WS, WS_OUT_PATH)

    # Private immutable input copy (zero mutable mmap TOCTOU!)
    asm.mov(0, 19)
    asm.mov(1, 20)
    asm.movz(2, HEADER_BYTES)
    asm.add_imm(3, WS, WS_IN_DEV)
    asm.bl("_read_private_input")  # x0 = buf, x1 = size
    asm.str(0, WS, WS_IN_BUF)
    asm.str(1, WS, WS_IN_SIZE)
    asm.mov(19, 0)                 # x19 = in_buf
    asm.mov(20, 1)                 # x20 = in_size

    # Validate 64-byte SMIL input header
    magic_in_u32 = struct.unpack("<I", MAGIC_IN)[0]
    asm.ldr_w(9, 19, 0)
    asm.mov_imm64(10, magic_in_u32)
    asm.cmp(9, 10)
    asm.b_cond("ne", "_fail_header")

    asm.ldr_w(9, 19, 4)            # version
    asm.cmp_imm(9, PROTOCOL_VERSION)
    asm.b_cond("ne", "_fail_header")

    asm.ldr_w(9, 19, 8)            # mode
    asm.cmp_imm(9, 4)
    asm.b_cond("hi", "_fail_header")
    asm.str(9, WS, WS_MODE)

    asm.ldr_w(10, 19, 12)          # flags
    asm.str(10, WS, WS_FLAGS)

    asm.ldr(11, 19, 16)            # n_strikes
    asm.cbz(11, "_fail_header")
    asm.mov_imm64(12, MAX_STRIKES)
    asm.cmp(11, 12)
    asm.b_cond("hi", "_fail_header")
    asm.str(11, WS, WS_N_STRIKES)

    asm.ldr(11, 19, 24)            # n_batch
    asm.cbz(11, "_fail_header")
    asm.mov_imm64(12, MAX_BATCH)
    asm.cmp(11, 12)
    asm.b_cond("hi", "_fail_header")
    asm.str(11, WS, WS_N_BATCH)

    asm.ldr(11, 19, 32)            # max_iter
    asm.mov_imm64(12, MAX_ITER_LIMIT)
    asm.cmp(11, 12)
    asm.b_cond("hi", "_fail_header")
    asm.str(11, WS, WS_MAX_ITER)

    # Check (in_size - 64) % 8 == 0
    asm.sub_imm(10, 20, HEADER_BYTES)
    asm.and_reg(11, 10, 10)
    asm.ubfx(11, 10, 0, 3)
    asm.cbnz(11, "_fail_header")
    asm.lsr_imm(10, 10, 3)         # in_doubles
    asm.str(10, WS, WS_IN_DOUBLES)

    # Record live CNTFRQ_EL0 and zero aux counters
    asm.mrs_cntfrq(9)
    asm.str(9, WS, WS_CNTFRQ)
    asm.movz(9, 0)
    asm.str(9, WS, WS_N_AUX0)
    asm.str(9, WS, WS_N_AUX1)

    # Dispatch by mode (0..4)
    asm.ldr(9, WS, WS_MODE)
    asm.cmp_imm(9, 0)
    asm.b_cond("eq", "_mode0")
    asm.cmp_imm(9, 1)
    asm.b_cond("eq", "_mode1")
    asm.cmp_imm(9, 2)
    asm.b_cond("eq", "_mode2")
    asm.cmp_imm(9, 3)
    asm.b_cond("eq", "_mode3")
    asm.b("_mode4")

    # ================================================================
    # MODE 0: SABR Smile Evaluation + Breeden-Litzenberger Arb Flagger
    # ================================================================
    asm.label("_mode0")
    asm.ldr(21, WS, WS_N_STRIKES)
    asm.add_imm(9, 21, 8)
    asm.ldr(10, WS, WS_IN_DOUBLES)
    asm.cmp(9, 10)
    asm.b_cond("ne", "_fail_header")

    asm.add_imm(22, 19, HEADER_BYTES)  # in_f64
    asm.mov(0, 22)
    asm.mov(1, 9)
    asm.bl("_check_all_finite")
    asm.cbz(0, "_fail_domain")

    # Domain checks: F>0, T>0, alpha>0, 0<=beta<=1, -1<rho<1, nu>=0, dk_fd>0, all K>0
    asm.adr(9, "c_kconst")
    asm.ldr_d(14, 9, 32)           # 1.0
    asm.ldr_d(0, 22, 0)            # F
    _emit_check_gt0(asm, 0, "_fail_domain")
    asm.ldr_d(0, 22, 8)            # T
    _emit_check_gt0(asm, 0, "_fail_domain")
    asm.ldr_d(0, 22, 24)           # alpha
    _emit_check_gt0(asm, 0, "_fail_domain")
    asm.ldr_d(0, 22, 32)           # beta
    _emit_check_unit_closed(asm, 0, 14, "_fail_domain")
    asm.ldr_d(0, 22, 40)           # rho
    _emit_check_unit_open(asm, 0, 14, "_fail_domain")
    asm.ldr_d(0, 22, 48)           # nu
    _emit_check_ge0(asm, 0, "_fail_domain")
    asm.ldr_d(0, 22, 56)           # dk_fd
    _emit_check_gt0(asm, 0, "_fail_domain")

    asm.add_imm(23, 22, 64)        # K_arr
    asm.movz(10, 0)
    asm.label("_m0_kchk")
    asm.cmp(10, 21)
    asm.b_cond("hs", "_m0_kchk_dn")
    asm.ldr_d_reg_lsl3(0, 23, 10)
    _emit_check_gt0(asm, 0, "_fail_domain")
    asm.add_imm(10, 10, 1)
    asm.b("_m0_kchk")
    asm.label("_m0_kchk_dn")

    # Allocate output: 64 + 4*n*8 (capped & pre-touched outside timer!)
    asm.lsl_imm(9, 21, 2)          # out_doubles = 4*n
    asm.str(9, WS, WS_OUT_DOUBLES)
    asm.lsl_imm(10, 9, 3)
    asm.add_imm(10, 10, HEADER_BYTES)
    asm.str(10, WS, WS_OUT_BYTES)
    _emit_alloc_pretouched(asm, 10, 24, "m0_out")
    asm.str(24, WS, WS_OUT_BUF)

    asm.isb()
    asm.mrs_cntvct(9)
    asm.str(9, WS, WS_T0)

    asm.mov(0, 23)                 # K_arr
    asm.mov(1, 21)                 # n
    asm.mov(2, 22)                 # params8
    asm.add_imm(3, 24, HEADER_BYTES)
    asm.bl("_eval_sabr_smile")
    asm.str(0, WS, WS_N_AUX0)

    asm.isb()
    asm.mrs_cntvct(9)
    asm.str(9, WS, WS_T1)
    asm.b("_finalize_checked")

    # ================================================================
    # MODE 1: Batched SABR Levenberg-Marquardt Calibration
    # ================================================================
    asm.label("_mode1")
    asm.ldr(21, WS, WS_N_STRIKES)
    asm.ldr(22, WS, WS_N_BATCH)
    asm.ldr(23, WS, WS_MAX_ITER)
    asm.cbz(23, "_fail_header")

    # per_b = 8 + 3*n; need = n_batch * per_b
    asm.add(9, 21, 21, shift_lsl=1)  # 3*n
    asm.add_imm(24, 9, 8)            # x24 = per_b doubles
    asm.mul(9, 22, 24)
    asm.ldr(10, WS, WS_IN_DOUBLES)
    asm.cmp(9, 10)
    asm.b_cond("ne", "_fail_header")

    asm.add_imm(25, 19, HEADER_BYTES)  # in_f64
    asm.mov(0, 25)
    asm.mov(1, 9)
    asm.bl("_check_all_finite")
    asm.cbz(0, "_fail_domain")

    # Validate each batch's domain
    asm.adr(9, "c_kconst")
    asm.ldr_d(14, 9, 32)           # 1.0
    asm.movz(10, 0)                # b = 0
    asm.label("_m1_bchk")
    asm.cmp(10, 22)
    asm.b_cond("hs", "_m1_bchk_dn")
    asm.mul(11, 10, 24)
    asm.add(11, 25, 11, shift_lsl=3)  # p
    asm.ldr_d(0, 11, 0)            # F
    _emit_check_gt0(asm, 0, "_fail_domain")
    asm.ldr_d(0, 11, 8)            # T
    _emit_check_gt0(asm, 0, "_fail_domain")
    asm.ldr_d(0, 11, 24)           # beta
    _emit_check_unit_closed(asm, 0, 14, "_fail_domain")
    asm.ldr_d(0, 11, 32)           # alpha0
    _emit_check_gt0(asm, 0, "_fail_domain")
    asm.ldr_d(0, 11, 40)           # rho0
    _emit_check_unit_open(asm, 0, 14, "_fail_domain")
    asm.ldr_d(0, 11, 48)           # nu0
    _emit_check_ge0(asm, 0, "_fail_domain")
    asm.ldr_d(0, 11, 56)           # dk_fd
    _emit_check_gt0(asm, 0, "_fail_domain")

    asm.add_imm(12, 11, 64)        # K
    asm.add(13, 12, 21, shift_lsl=3)  # iv
    asm.add(14, 13, 21, shift_lsl=3)  # w
    asm.adr(9, "c_kconst")
    asm.ldr_d(13, 9, 0)            # sum_w = 0.0
    asm.movz(15, 0)
    asm.label("_m1_ichk")
    asm.cmp(15, 21)
    asm.b_cond("hs", "_m1_ichk_dn")
    asm.ldr_d_reg_lsl3(0, 12, 15)
    _emit_check_gt0(asm, 0, "_fail_domain")
    asm.ldr_d_reg_lsl3(0, 13, 15)
    _emit_check_gt0(asm, 0, "_fail_domain")
    asm.ldr_d_reg_lsl3(0, 14, 15)
    _emit_check_ge0(asm, 0, "_fail_domain")
    asm.fadd_d(13, 13, 0)
    asm.add_imm(15, 15, 1)
    asm.b("_m1_ichk")
    asm.label("_m1_ichk_dn")
    _emit_check_gt0(asm, 13, "_fail_domain")  # reject all-zero calibration weights!

    asm.add_imm(10, 10, 1)
    asm.b("_m1_bchk")
    asm.label("_m1_bchk_dn")

    # Allocate output: 64 + n_batch * (8 + 4*n) * 8
    asm.lsl_imm(9, 21, 2)
    asm.add_imm(26, 9, 8)          # x26 = out_per_b doubles
    asm.mul(9, 22, 26)
    asm.str(9, WS, WS_OUT_DOUBLES)
    asm.lsl_imm(10, 9, 3)
    asm.add_imm(10, 10, HEADER_BYTES)
    asm.str(10, WS, WS_OUT_BYTES)
    _emit_alloc_pretouched(asm, 10, 27, "m1_out")
    asm.str(27, WS, WS_OUT_BUF)

    asm.isb()
    asm.mrs_cntvct(9)
    asm.str(9, WS, WS_T0)

    asm.movz(19, 0)                # b = 0
    asm.movz(20, 0)                # total n_arb
    asm.label("_m1_lp")
    asm.cmp(19, 22)
    asm.b_cond("hs", "_m1_dn")
    asm.mul(9, 19, 24)
    asm.add(0, 25, 9, shift_lsl=3) # batch_in
    asm.mov(1, 21)                 # n
    asm.mov(2, 23)                 # max_iter
    asm.mul(10, 19, 26)
    asm.add_imm(11, 27, HEADER_BYTES)
    asm.add(3, 11, 10, shift_lsl=3)  # batch_out
    asm.bl("_calib_sabr_one")
    asm.add(20, 20, 0)
    asm.add_imm(19, 19, 1)
    asm.b("_m1_lp")
    asm.label("_m1_dn")
    asm.str(20, WS, WS_N_AUX0)

    asm.isb()
    asm.mrs_cntvct(9)
    asm.str(9, WS, WS_T1)
    asm.b("_finalize_checked")

    # ================================================================
    # MODE 2: Heston Little Trap 64-pt Parameter-Grid / Multi-Strike
    # ================================================================
    asm.label("_mode2")
    asm.ldr(21, WS, WS_N_STRIKES)  # n_k
    asm.ldr(22, WS, WS_N_BATCH)    # n_p
    # need = 8 + 3*n_k + 5*n_p
    asm.add(9, 21, 21, shift_lsl=1)   # 3*n_k
    asm.add(10, 22, 22, shift_lsl=2)  # 5*n_p
    asm.add(9, 9, 10)
    asm.add_imm(9, 9, 8)
    asm.ldr(10, WS, WS_IN_DOUBLES)
    asm.cmp(9, 10)
    asm.b_cond("ne", "_fail_header")

    asm.add_imm(23, 19, HEADER_BYTES)  # in_f64
    asm.mov(0, 23)
    asm.mov(1, 9)
    asm.bl("_check_all_finite")
    asm.cbz(0, "_fail_domain")

    # Validate F>0, T>0, K>0, w>=0, and all 5*n_p Heston params
    asm.adr(9, "c_kconst")
    asm.ldr_d(14, 9, 32)           # 1.0
    asm.ldr_d(0, 23, 0)            # F
    _emit_check_gt0(asm, 0, "_fail_domain")
    asm.str_d(0, WS, HCTX_F)
    asm.ldr_d(0, 23, 8)            # T
    _emit_check_gt0(asm, 0, "_fail_domain")
    asm.str_d(0, WS, HCTX_T)
    asm.str(21, WS, HCTX_N_K)

    asm.add_imm(11, 23, 64)        # K_arr
    asm.add(12, 11, 21, shift_lsl=3)  # C_mkt
    asm.add(13, 12, 21, shift_lsl=3)  # w_arr
    asm.str(11, WS, HCTX_K_ARR)
    asm.str(12, WS, HCTX_C_MKT)
    asm.str(13, WS, HCTX_W_ARR)

    asm.adr(9, "c_kconst")
    asm.ldr_d(13, 9, 0)            # sum_w = 0.0
    asm.movz(10, 0)
    asm.label("_m2_kchk")
    asm.cmp(10, 21)
    asm.b_cond("hs", "_m2_kchk_dn")
    asm.ldr_d_reg_lsl3(0, 11, 10)
    _emit_check_gt0(asm, 0, "_fail_domain")
    asm.ldr_d_reg_lsl3(0, 13, 10)
    _emit_check_ge0(asm, 0, "_fail_domain")
    asm.fadd_d(13, 13, 0)
    asm.add_imm(10, 10, 1)
    asm.b("_m2_kchk")
    asm.label("_m2_kchk_dn")
    _emit_check_gt0(asm, 13, "_fail_domain")  # reject all-zero weights!

    # Pointers to SoA param arrays: v0, ka, th, sv, rh
    asm.add(15, 13, 21, shift_lsl=3)  # v0_a
    asm.mov(19, 15)                   # x19 = v0_a
    asm.movz(10, 0)
    asm.label("_m2_pchk")
    asm.cmp(10, 22)
    asm.b_cond("hs", "_m2_pchk_dn")
    asm.add(11, 19, 10, shift_lsl=3)  # &v0[p]
    asm.ldr_d(0, 11, 0)
    _emit_check_gt0(asm, 0, "_fail_domain")
    asm.add(11, 11, 22, shift_lsl=3)  # &ka[p]
    asm.ldr_d(0, 11, 0)
    _emit_check_gt0(asm, 0, "_fail_domain")
    asm.add(11, 11, 22, shift_lsl=3)  # &th[p]
    asm.ldr_d(0, 11, 0)
    _emit_check_gt0(asm, 0, "_fail_domain")
    asm.add(11, 11, 22, shift_lsl=3)  # &sv[p]
    asm.ldr_d(0, 11, 0)
    _emit_check_gt0(asm, 0, "_fail_domain")
    asm.add(11, 11, 22, shift_lsl=3)  # &rh[p]
    asm.ldr_d(0, 11, 0)
    _emit_check_unit_open(asm, 0, 14, "_fail_domain")
    asm.add_imm(10, 10, 1)
    asm.b("_m2_pchk")
    asm.label("_m2_pchk_dn")

    # Allocate output buffer: 4*n_p + (summary_only ? 0 : n_p * n_k) doubles (capped & pre-touched!)
    asm.lsl_imm(9, 22, 2)             # 4 * n_p
    asm.ldr(10, WS, WS_FLAGS)
    asm.tbnz(10, 0, "_m2_sumonly")
    asm.mul(11, 22, 21)
    asm.add(9, 9, 11)
    asm.label("_m2_sumonly")
    asm.str(9, WS, WS_OUT_DOUBLES)
    asm.lsl_imm(10, 9, 3)
    asm.add_imm(10, 10, HEADER_BYTES)
    asm.str(10, WS, WS_OUT_BYTES)
    _emit_alloc_pretouched(asm, 10, 24, "m2_out")
    asm.str(24, WS, WS_OUT_BUF)

    # Allocate scratch arena for k_log (n_k), s_scale (n_k), tmp_p (n_k), T_cos (160*n_k), T_sin (160*n_k)
    asm.movz(9, 3 + 2 * QUAD_N)
    asm.mul(9, 9, 21)
    asm.lsl_imm(9, 9, 3)
    asm.add_imm(9, 9, 256)
    _emit_alloc_pretouched(asm, 9, 25, "m2_scr")
    # Layout in scratch (16-byte aligned!)
    asm.add_imm(9, 21, 1)
    asm.lsr_imm(9, 9, 1)
    asm.lsl_imm(9, 9, 4)              # n_k_aligned_bytes = ceil(n_k/2)*16
    asm.str(25, WS, HCTX_K_LOG)
    asm.add(10, 25, 9)
    asm.str(10, WS, HCTX_S_SCALE)
    asm.add(10, 10, 9)
    asm.str(10, WS, WS_HESTON_TMPP)
    asm.add(10, 10, 9)
    asm.str(10, WS, HCTX_T_COS)
    asm.lsl_imm(11, 21, 10)           # n_k * 1024
    asm.add(11, 11, 21, shift_lsl=8)  # n_k * 1280
    asm.add(10, 10, 11)
    asm.str(10, WS, HCTX_T_SIN)

    # Save v0_a ptr (x19) and r (at [x23+16]) before timed region!
    asm.str(19, WS, 0x0B0)            # v0_a ptr
    asm.ldr_d(2, 23, 16)              # r
    asm.str_d(2, WS, 0x0B8)

    # --- START TIMED COMPUTE (Mode 2) ---
    asm.isb()
    asm.mrs_cntvct(9)
    asm.str(9, WS, WS_T0)

    asm.ldr_d(2, WS, 0x0B8)           # r
    _emit_heston_stage0_precompute(asm, "m2")

    # Compute inv_sw = 1.0 / sum(w_arr)
    asm.ldr(21, WS, HCTX_N_K)
    asm.ldr(11, WS, HCTX_W_ARR)
    asm.adr(9, "c_kconst")
    asm.ldr_d(0, 9, 0)                # sum_w
    asm.movz(10, 0)
    asm.label("_m2_swlp")
    asm.cmp(10, 21)
    asm.b_cond("hs", "_m2_swdn")
    asm.ldr_d_reg_lsl3(1, 11, 10)
    asm.fadd_d(0, 0, 1)
    asm.add_imm(10, 10, 1)
    asm.b("_m2_swlp")
    asm.label("_m2_swdn")
    asm.ldr_d(1, 9, 32)               # 1.0
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_m2_swpos")
    asm.fmov_d(0, 1)
    asm.label("_m2_swpos")
    asm.fdiv_d(0, 1, 0)
    asm.str_d(0, WS, 0x0C0)           # inv_sw

    # Loop over all n_p Heston parameter sets (x19 = p, x20 = n_p, x21 = n_k, x22 = v0_a, x23 = feller_ok_cnt)
    asm.movz(19, 0)
    asm.ldr(20, WS, WS_N_BATCH)
    asm.ldr(21, WS, HCTX_N_K)
    asm.ldr(22, WS, 0x0B0)            # v0_a
    asm.movz(23, 0)                   # feller_ok count

    asm.label("_m2_plp")
    asm.cmp(19, 20)
    asm.b_cond("hs", "_m2_pdn")

    # Load (T, v0[p], ka[p], th[p], sv[p], rh[p]) -> d0..d5
    asm.ldr_d(0, WS, HCTX_T)
    asm.add(9, 22, 19, shift_lsl=3)
    asm.ldr_d(1, 9, 0)                # v0
    asm.add(9, 9, 20, shift_lsl=3)
    asm.ldr_d(2, 9, 0)                # ka
    asm.add(9, 9, 20, shift_lsl=3)
    asm.ldr_d(3, 9, 0)                # th
    asm.add(9, 9, 20, shift_lsl=3)
    asm.ldr_d(4, 9, 0)                # sv
    asm.add(9, 9, 20, shift_lsl=3)
    asm.ldr_d(5, 9, 0)                # rh

    # Save feller = 2*ka*th - sv^2 at WS + 0x0C8
    asm.adr(10, "c_kconst")
    asm.ldr_d(6, 10, 48)              # 2.0
    asm.fmul_d(6, 6, 2)
    asm.fmul_d(6, 6, 3)
    asm.fmsub_d(6, 4, 4, 6)
    asm.str_d(6, WS, 0x0C8)

    # Stage A (4-node interleaved Little Trap 64-pt CF)
    asm.add_imm(0, WS, WS_PHI_RE)
    asm.add_imm(1, WS, WS_PHI_IM)
    asm.bl("_heston_stage_a_4node")   # returns d0 = v_bar

    # Choose price destination (tmp_p if summary_only, else out_buf + 64 + 4*n_p*8 + p*n_k*8)
    asm.ldr(10, WS, WS_FLAGS)
    asm.tbnz(10, 0, "_m2_dst_tmp")
    asm.ldr(11, WS, WS_OUT_BUF)
    asm.add_imm(11, 11, HEADER_BYTES)
    asm.add(11, 11, 20, shift_lsl=5)  # + 4*n_p*8
    asm.mul(12, 19, 21)
    asm.add(24, 11, 12, shift_lsl=3)  # x24 = dst
    asm.b("_m2_dst_ok")
    asm.label("_m2_dst_tmp")
    asm.ldr(24, WS, WS_HESTON_TMPP)
    asm.label("_m2_dst_ok")

    # Stage B (4-strike 8-accumulator LDP-Q contraction + 4-wide BS-CV!)
    asm.add_imm(0, WS, WS_PHI_RE)
    asm.add_imm(1, WS, WS_PHI_IM)
    asm.mov(2, 24)
    asm.bl("_heston_eval_strikes_4x")

    # Vectorized RMSE + max_err across n_k strikes (2 strikes/iter in NEON!)
    asm.ldr(11, WS, HCTX_C_MKT)
    asm.ldr(12, WS, HCTX_W_ARR)
    asm.eor_v16b(0, 0, 0)             # wsse_vec
    asm.eor_v16b(1, 1, 1)             # maxe_vec
    asm.movz(10, 0)
    asm.label("_m2_err2")
    asm.add_imm(13, 10, 1)
    asm.cmp(13, 21)
    asm.b_cond("hs", "_m2_err1")
    asm.add(14, 24, 10, shift_lsl=3)
    asm.ldr_q(2, 14, 0)
    asm.add(14, 11, 10, shift_lsl=3)
    asm.ldr_q(3, 14, 0)
    asm.add(14, 12, 10, shift_lsl=3)
    asm.ldr_q(4, 14, 0)
    asm.fsub_2d(2, 2, 3)
    asm.fabs_2d(2, 2)
    asm.fmax_2d(1, 1, 2)
    asm.fmul_2d(2, 2, 2)
    asm.fmla_2d(0, 4, 2)
    asm.add_imm(10, 10, 2)
    asm.b("_m2_err2")

    asm.label("_m2_err1")
    asm.faddp_d(0, 0)                 # wsse
    asm.dup_d_elem1(5, 1)
    asm.fmax_d(1, 1, 5)               # max_e
    asm.cmp(10, 21)
    asm.b_cond("hs", "_m2_errdn")
    asm.ldr_d_reg_lsl3(2, 24, 10)
    asm.ldr_d_reg_lsl3(3, 11, 10)
    asm.ldr_d_reg_lsl3(4, 12, 10)
    asm.fsub_d(2, 2, 3)
    asm.fabs_d(2, 2)
    asm.fmax_d(1, 1, 2)
    asm.fmul_d(2, 2, 2)
    asm.fmadd_d(0, 4, 2, 0)
    asm.label("_m2_errdn")

    asm.ldr_d(2, WS, 0x0C0)           # inv_sw
    asm.fmul_d(0, 0, 2)
    asm.fsqrt_d(0, 0)                 # rmse
    asm.ldr_d(3, WS, 0x0C8)           # feller
    asm.adr(9, "c_kconst")
    asm.ldr_d(4, 9, 0)                # 0.0
    asm.ldr_d(5, 9, 32)               # 1.0
    asm.fcmp_d_zero(3)
    asm.b_cond("le", "_m2_fno")
    asm.fmov_d(4, 5)                  # fok = 1.0
    asm.add_imm(23, 23, 1)
    asm.label("_m2_fno")

    # Store summary[4*p .. 4*p+3]
    asm.ldr(11, WS, WS_OUT_BUF)
    asm.add_imm(11, 11, HEADER_BYTES)
    asm.add(11, 11, 19, shift_lsl=5)  # + p*32
    asm.str_d(0, 11, 0)
    asm.str_d(1, 11, 8)
    asm.str_d(3, 11, 16)
    asm.str_d(4, 11, 24)

    asm.add_imm(19, 19, 1)
    asm.b("_m2_plp")
    asm.label("_m2_pdn")
    asm.str(23, WS, WS_N_AUX0)

    asm.isb()
    asm.mrs_cntvct(9)
    asm.str(9, WS, WS_T1)
    asm.b("_finalize_checked")

    # ================================================================
    # MODE 3: Heston Damped Levenberg-Marquardt Calibration
    # ================================================================
    asm.label("_mode3")
    asm.ldr(21, WS, WS_N_STRIKES)     # n_k
    asm.ldr(22, WS, WS_N_BATCH)       # n_s (starts)
    asm.ldr(23, WS, WS_MAX_ITER)
    asm.cbz(23, "_fail_header")
    asm.str(23, WS, WS_HLM_MAXIT)

    asm.add(9, 21, 21, shift_lsl=1)   # 3*n_k
    asm.add(10, 22, 22, shift_lsl=2)  # 5*n_s
    asm.add(9, 9, 10)
    asm.add_imm(9, 9, 8)
    asm.ldr(10, WS, WS_IN_DOUBLES)
    asm.cmp(9, 10)
    asm.b_cond("ne", "_fail_header")

    asm.add_imm(23, 19, HEADER_BYTES)
    asm.mov(0, 23)
    asm.mov(1, 9)
    asm.bl("_check_all_finite")
    asm.cbz(0, "_fail_domain")

    asm.adr(9, "c_kconst")
    asm.ldr_d(14, 9, 32)              # 1.0
    asm.ldr_d(0, 23, 0)
    _emit_check_gt0(asm, 0, "_fail_domain")
    asm.str_d(0, WS, HCTX_F)
    asm.ldr_d(0, 23, 8)
    _emit_check_gt0(asm, 0, "_fail_domain")
    asm.str_d(0, WS, HCTX_T)
    asm.str(21, WS, HCTX_N_K)

    asm.add_imm(11, 23, 64)           # K_arr
    asm.add(12, 11, 21, shift_lsl=3)  # C_mkt
    asm.add(13, 12, 21, shift_lsl=3)  # w_arr
    asm.add(15, 13, 21, shift_lsl=3)  # starts[n_s * 5]
    asm.str(11, WS, HCTX_K_ARR)
    asm.str(12, WS, HCTX_C_MKT)
    asm.str(13, WS, HCTX_W_ARR)
    asm.str(15, WS, 0x0B0)            # starts_ptr

    asm.adr(9, "c_kconst")
    asm.ldr_d(13, 9, 0)               # sum_w = 0.0
    asm.movz(10, 0)
    asm.label("_m3_kchk")
    asm.cmp(10, 21)
    asm.b_cond("hs", "_m3_kchk_dn")
    asm.ldr_d_reg_lsl3(0, 11, 10)
    _emit_check_gt0(asm, 0, "_fail_domain")
    asm.ldr_d_reg_lsl3(0, 13, 10)
    _emit_check_ge0(asm, 0, "_fail_domain")
    asm.fadd_d(13, 13, 0)
    asm.add_imm(10, 10, 1)
    asm.b("_m3_kchk")
    asm.label("_m3_kchk_dn")
    _emit_check_gt0(asm, 13, "_fail_domain")  # reject all-zero calibration weights!

    asm.movz(10, 0)
    asm.label("_m3_schk")
    asm.cmp(10, 22)
    asm.b_cond("hs", "_m3_schk_dn")
    asm.add(11, 10, 10, shift_lsl=2)  # 5*s
    asm.add(11, 15, 11, shift_lsl=3)  # &starts[5*s]
    asm.ldr_d(0, 11, 0)
    _emit_check_gt0(asm, 0, "_fail_domain")
    asm.ldr_d(0, 11, 8)
    _emit_check_gt0(asm, 0, "_fail_domain")
    asm.ldr_d(0, 11, 16)
    _emit_check_gt0(asm, 0, "_fail_domain")
    asm.ldr_d(0, 11, 24)
    _emit_check_gt0(asm, 0, "_fail_domain")
    asm.ldr_d(0, 11, 32)
    _emit_check_unit_open(asm, 0, 14, "_fail_domain")
    asm.add_imm(10, 10, 1)
    asm.b("_m3_schk")
    asm.label("_m3_schk_dn")

    # Output: n_s * (8 + n_k) doubles (capped & pre-touched!)
    asm.add_imm(26, 21, 8)            # out_per_s
    asm.mul(9, 22, 26)
    asm.str(9, WS, WS_OUT_DOUBLES)
    asm.lsl_imm(10, 9, 3)
    asm.add_imm(10, 10, HEADER_BYTES)
    asm.str(10, WS, WS_OUT_BYTES)
    _emit_alloc_pretouched(asm, 10, 24, "m3_out")
    asm.str(24, WS, WS_OUT_BUF)

    # Scratch: k_log, s_scale, p0, pp, pm (5*n_k), J (5*n_k), T_cos (160*n_k), T_sin (160*n_k)
    asm.movz(9, 10 + 2 * QUAD_N)
    asm.mul(9, 9, 21)
    asm.lsl_imm(9, 9, 3)
    asm.add_imm(9, 9, 256)
    _emit_alloc_pretouched(asm, 9, 25, "m3_scr")

    asm.add_imm(9, 21, 1)
    asm.lsr_imm(9, 9, 1)
    asm.lsl_imm(9, 9, 4)              # aligned n_k bytes
    asm.str(25, WS, HCTX_K_LOG)
    asm.add(10, 25, 9)
    asm.str(10, WS, HCTX_S_SCALE)
    asm.add(10, 10, 9)
    asm.str(10, WS, WS_HLM_P0)
    asm.add(10, 10, 9)
    asm.str(10, WS, WS_HLM_PP)
    asm.add(10, 10, 9)
    asm.str(10, WS, WS_HLM_PM)
    asm.add(10, 10, 9)
    asm.str(10, WS, WS_HLM_J)
    asm.add(11, 9, 9, shift_lsl=2)    # 5 * aligned_nk_bytes
    asm.add(10, 10, 11)
    asm.str(10, WS, HCTX_T_COS)
    asm.lsl_imm(11, 21, 10)           # n_k * 1024
    asm.add(11, 11, 21, shift_lsl=8)  # n_k * 1280
    asm.add(10, 10, 11)
    asm.str(10, WS, HCTX_T_SIN)

    asm.ldr_d(2, 23, 16)              # r
    asm.str_d(2, WS, 0x0B8)

    # --- START TIMED COMPUTE (Mode 3) ---
    asm.isb()
    asm.mrs_cntvct(9)
    asm.str(9, WS, WS_T0)

    asm.ldr_d(2, WS, 0x0B8)
    _emit_heston_stage0_precompute(asm, "m3")

    asm.movz(19, 0)                   # s = 0
    asm.ldr(20, WS, WS_N_BATCH)       # n_s
    asm.ldr(21, WS, HCTX_N_K)
    asm.add_imm(26, 21, 8)            # out_per_s
    asm.label("_m3_slp")
    asm.cmp(19, 20)
    asm.b_cond("hs", "_m3_sdn")
    asm.ldr(9, WS, WS_OUT_BUF)
    asm.add_imm(9, 9, HEADER_BYTES)
    asm.mul(10, 19, 26)
    asm.add(9, 9, 10, shift_lsl=3)    # out_s
    asm.str(9, WS, WS_HLM_SUM)
    asm.add_imm(10, 9, 64)
    asm.str(10, WS, WS_HLM_POUT)

    asm.ldr(11, WS, 0x0B0)            # starts_ptr
    asm.add(12, 19, 19, shift_lsl=2)  # 5*s
    asm.add(0, 11, 12, shift_lsl=3)   # &starts[5*s]
    asm.bl("_calib_heston_one")

    asm.add_imm(19, 19, 1)
    asm.b("_m3_slp")
    asm.label("_m3_sdn")

    asm.isb()
    asm.mrs_cntvct(9)
    asm.str(9, WS, WS_T1)
    asm.b("_finalize_checked")

    # ================================================================
    # MODE 4: Direct Binary ULP Probe (exp, ln, sin, cos, atan2, norm_cdf)
    # ================================================================
    asm.label("_mode4")
    asm.ldr(21, WS, WS_N_STRIKES)     # n
    asm.lsl_imm(9, 21, 1)             # 2*n doubles (x[n], y[n])
    asm.ldr(10, WS, WS_IN_DOUBLES)
    asm.cmp(9, 10)
    asm.b_cond("ne", "_fail_header")

    asm.add_imm(22, 19, HEADER_BYTES)  # xa
    asm.mov(0, 22)
    asm.mov(1, 9)
    asm.bl("_check_all_finite")
    asm.cbz(0, "_fail_domain")

    asm.add(23, 22, 21, shift_lsl=3)   # ya
    # Output: 6 * n doubles (capped & pre-touched!)
    asm.add(9, 21, 21, shift_lsl=1)    # 3*n
    asm.lsl_imm(9, 9, 1)               # 6*n
    asm.str(9, WS, WS_OUT_DOUBLES)
    asm.lsl_imm(10, 9, 3)
    asm.add_imm(10, 10, HEADER_BYTES)
    asm.str(10, WS, WS_OUT_BYTES)
    _emit_alloc_pretouched(asm, 10, 24, "m4_out")
    asm.str(24, WS, WS_OUT_BUF)

    asm.isb()
    asm.mrs_cntvct(9)
    asm.str(9, WS, WS_T0)

    asm.add_imm(25, 24, HEADER_BYTES)  # out_f64
    asm.movz(26, 0)                    # i = 0
    asm.label("_m4_lp")
    asm.cmp(26, 21)
    asm.b_cond("hs", "_m4_dn")
    asm.add_imm(9, 26, 1)
    asm.cmp(9, 21)
    asm.b_cond("hs", "_m4_tl")
    asm.add(9, 22, 26, shift_lsl=3)
    asm.ldr_q(24, 9, 0)                # v24 = x pair (preserved!)
    asm.add(9, 23, 26, shift_lsl=3)
    asm.ldr_q(25, 9, 0)                # v25 = y pair (preserved!)
    asm.b("_m4_go")
    asm.label("_m4_tl")
    asm.add(9, 22, 26, shift_lsl=3)
    asm.ld1r_2d(24, 9)
    asm.add(9, 23, 26, shift_lsl=3)
    asm.ld1r_2d(25, 9)

    asm.label("_m4_go")
    vmov(asm, 0, 24)
    asm.bl("_exp_2d")
    vmov(asm, 26, 0)                   # v26 = exp

    vmov(asm, 0, 24)
    asm.bl("_ln_2d")
    vmov(asm, 27, 0)                   # v27 = ln

    vmov(asm, 0, 24)
    asm.bl("_sincos_2d")
    vmov(asm, 28, 0)                   # v28 = sin
    vmov(asm, 29, 1)                   # v29 = cos

    vmov(asm, 0, 25)                   # y
    vmov(asm, 1, 24)                   # x
    asm.bl("_atan2_2d")
    vmov(asm, 30, 0)                   # v30 = atan2

    vmov(asm, 0, 24)
    asm.bl("_norm_cdf_2d")
    vmov(asm, 31, 0)                   # v31 = norm_cdf

    # Store lane 0 at out + i * 48
    asm.add(9, 26, 26, shift_lsl=1)    # 3*i
    asm.lsl_imm(9, 9, 4)               # 48*i
    asm.add(10, 25, 9)
    asm.str_d(26, 10, 0)
    asm.str_d(27, 10, 8)
    asm.str_d(28, 10, 16)
    asm.str_d(29, 10, 24)
    asm.str_d(30, 10, 32)
    asm.str_d(31, 10, 40)

    asm.add_imm(9, 26, 1)
    asm.cmp(9, 21)
    asm.b_cond("hs", "_m4_next")
    for idx, vreg in enumerate((26, 27, 28, 29, 30, 31)):
        asm.dup_d_elem1(0, vreg)
        asm.str_d(0, 10, 48 + 8 * idx)

    asm.label("_m4_next")
    asm.add_imm(26, 26, 2)
    asm.b("_m4_lp")

    asm.label("_m4_dn")
    asm.isb()
    asm.mrs_cntvct(9)
    asm.str(9, WS, WS_T1)
    # Mode 4 intentionally probes ln(0)=-Inf and ln(-x)=qNaN -> skip output finiteness trap!
    asm.b("_write_out_hdr")

    # ================================================================
    # Strict Output Finiteness Check (Modes 0..3) + Header + Safe Write
    # ================================================================
    asm.label("_finalize_checked")
    asm.ldr(0, WS, WS_OUT_BUF)
    asm.add_imm(0, 0, HEADER_BYTES)
    asm.ldr(1, WS, WS_OUT_DOUBLES)
    asm.bl("_check_all_finite")
    asm.cbnz(0, "_write_out_hdr")
    emit_exit(asm, EXIT_NONFINITE_OUT)

    asm.label("_write_out_hdr")
    asm.ldr(19, WS, WS_OUT_BUF)
    magic_out_u32 = struct.unpack("<I", MAGIC_OUT)[0]
    asm.mov_imm64(9, magic_out_u32)
    asm.str_w(9, 19, 0)
    asm.movz(9, PROTOCOL_VERSION)
    asm.str_w(9, 19, 4)
    asm.ldr(9, WS, WS_MODE)
    asm.str_w(9, 19, 8)
    asm.movz(9, 0)
    asm.str_w(9, 19, 12)              # status = 0
    asm.ldr(9, WS, WS_N_STRIKES)
    asm.str(9, 19, 16)
    asm.ldr(9, WS, WS_N_BATCH)
    asm.str(9, 19, 24)
    asm.ldr(9, WS, WS_T0)
    asm.ldr(10, WS, WS_T1)
    asm.sub(10, 10, 9)                # elapsed_ticks
    asm.str(10, 19, 32)
    asm.ldr(9, WS, WS_CNTFRQ)
    asm.str(9, 19, 40)
    asm.ldr(9, WS, WS_N_AUX0)
    asm.str(9, 19, 48)
    asm.ldr(9, WS, WS_N_AUX1)
    asm.str(9, 19, 56)

    asm.ldr(0, WS, WS_OUT_PATH)
    asm.ldr(1, WS, WS_OUT_BUF)
    asm.ldr(2, WS, WS_OUT_BYTES)
    asm.ldr(3, WS, WS_IN_DEV)
    asm.ldr(4, WS, WS_IN_INO)
    asm.bl("_write_file")
    emit_exit(asm, 0)

    # Error exit pads
    asm.label("_fail_header")
    emit_exit(asm, EXIT_BAD_HEADER)
    asm.label("_fail_domain")
    emit_exit(asm, EXIT_DOMAIN_ERR)

    # ================================================================
    # Subroutines & Rodata
    # ================================================================
    emit_read_private_input_subroutine(asm)
    emit_write_file_subroutine(asm)
    emit_check_all_finite(asm)
    emit_exp_2d(asm)
    emit_exp_4d(asm)
    emit_ln_2d(asm)
    emit_ln_4d(asm)
    emit_sincos_2d(asm)
    emit_sincos_4d(asm)
    emit_atan2_2d(asm)
    emit_atan2_4d(asm)
    emit_norm_cdf_2d(asm)
    emit_norm_cdf_4d(asm)
    emit_erfcx_88_4d(asm)
    emit_bs76_call_2d(asm)
    emit_sabr_iv_2d(asm)
    emit_sabr_iv_precomp_2d(asm)
    emit_eval_sabr_smile(asm)
    emit_solve_nxn(asm)
    emit_calib_sabr_one(asm)
    emit_heston_stage_a_4node(asm)
    emit_heston_eval_strikes_4x(asm)
    emit_calib_heston_one(asm)

    emit_math_rodata(asm)
    emit_kernel_rodata(asm)

    machine_bytes, code_len = asm.assemble()
    info = emit_macho_arm64(machine_bytes, code_len, out_path, identifier="smile_arm64")
    return info


def main() -> None:
    root = pathlib.Path(__file__).resolve().parent.parent
    out = root / "dist" / "smile_arm64"
    info = build_smile_binary(out)
    print(
        f"Emitted {info['binary']}: {info['total_bytes']:,} B "
        f"(code={info['code_bytes']:,} B, {info['instruction_count']:,} insns, "
        f"rodata={info['rodata_bytes']:,} B, sha256={info['sha256'][:16]}...)"
    )


if __name__ == "__main__":
    main()
