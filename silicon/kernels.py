"""Domain computational kernels in raw AArch64+NEON machine code for smile-silicon.

Kernels:
  - `_check_all_finite`: strict IEEE-754 0x7FF exponent check (rejects NaN & +/-Inf)
  - `_bs76_call_2d`: Black-76 call price using _ln_2d + ONE _norm_cdf_4d(d1, d2)
  - `_sabr_iv_2d`: Hagan et al. (2002) SABR + smooth 4th-order Taylor ATM limit (|z| < 1e-4)
  - `_eval_sabr_smile`: Mode 0 vectorized SABR + Black-76 + Breeden-Litzenberger arb flagger
  - `_solve_nxn`: shared Gaussian elimination with partial pivoting (3x3 SABR & 5x5 Heston)
  - `_calib_sabr_one`: Mode 1 vectorized NEON Levenberg-Marquardt SABR calibration
  - `_heston_stage_a_4node`: 4-node (2x .2d) interleaved Albrecher Little Trap 64-pt CF
  - `_heston_eval_strikes_4x`: 4-strike 8-accumulator LDP-Q streaming contraction + BS-CV
  - `_calib_heston_one`: Mode 3 damped LM Heston calibration
"""

from __future__ import annotations

import struct

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.neon_math import WS, vmov
from silicon.quadrature_constants import QUAD_N

# Workspace offsets [WS + off] (16 KiB arena, completely disjoint from WS_MATH 0x100..0x1BF)
# Vector scratch slots for kernels using LDP/STP Q MUST stay <= 1008 (0x3F0)!
WS_K_BASE = 0x1C0
WS_K = [WS_K_BASE + 16 * i for i in range(36)]  # 0..35 in 0x1C0..0x3FF

WS_SOLVE_MAT = 0x400  # up to 5x6 doubles = 240B (0x400..0x4EF)
WS_SOLVE_X = 0x500    # 5 doubles = 40B (0x500..0x527)

# Heston context struct in workspace [WS + 0x540..0x59F] (12 x 8B)
HCTX_F = 0x540
HCTX_T = 0x548
HCTX_DF = 0x550
HCTX_K_ARR = 0x558
HCTX_K_LOG = 0x560
HCTX_S_SCALE = 0x568
HCTX_T_COS = 0x570
HCTX_T_SIN = 0x578
HCTX_N_K = 0x580
HCTX_C_MKT = 0x588
HCTX_W_ARR = 0x590
HCTX_SQRT_T = 0x598

# Heston LM & SABR scratch [WS + 0x5C0..0x7FF] (all <= 0xFFF for 12-bit add_imm!)
WS_HLM_TH = 0x5C0    # 5 doubles (40B)
WS_HLM_CAND = 0x5F0  # 5 doubles (40B)
WS_HLM_TMP = 0x620   # 5 doubles (40B)
WS_HLM_H = 0x660     # 5x5 doubles = 200B (0x660..0x727)
WS_HLM_G = 0x730     # 5 doubles = 40B (0x730..0x757)
WS_HLM_P0 = 0x760    # ptr
WS_HLM_PP = 0x768    # ptr
WS_HLM_PM = 0x770    # ptr
WS_HLM_J = 0x778     # ptr
WS_HLM_SUM = 0x780   # ptr
WS_HLM_POUT = 0x788  # ptr
WS_HLM_MAXIT = 0x790 # u64
WS_HLM_SSE = 0x798   # f64
WS_HLM_LAM = 0x7A0   # f64
WS_HLM_IT = 0x7A8    # u64
WS_SABR_PBUF = 0x7B0 # 8 doubles (64B: 0x7B0..0x7EF)
WS_HLM_TP = 0x7F0    # f64
WS_HLM_TM = 0x7F8    # f64

# 160-node Heston CF arrays in L1 workspace (16-byte aligned, 1280B each; base <= 0xFFF!)
WS_PHI_RE = 0x800  # 0x800..0xCFF
WS_PHI_IM = 0xD00  # 0xD00..0x11FF


def emit_kernel_rodata(asm: Arm64Asm) -> None:
    """Emit shared FP64 / FP64x2 constants for SABR, Heston, and LM calibration."""
    # General scalar/vector constants table `c_kconst` (16-byte stride):
    # [0]=0.0, [16]=0.5, [32]=1.0, [48]=2.0, [64]=0.25, [80]=1/24, [96]=1/1920,
    # [112]=1e-4, [128]=3.0, [144]=5.0, [160]=1/6, [176]=0.125, [192]=1e-14, [208]=-1e-14,
    # [224]=sign_bit (u64), [240]=1e-12, [256]=1e-6, [272]=1e-2, [288]=-0.9995, [304]=0.9995,
    # [320]=1e-7, [336]=100.0, [352]=-0.999, [368]=0.999, [384]=10.0, [400]=1e-3,
    # [416]=1e12, [432]=3.0, [448]=5.0, [464]=1e-10, [480]=1e-20, [496]=1e-8,
    # [512]=1e-16, [528]=1e-30
    vals = (
        0.0, 0.5, 1.0, 2.0, 0.25, 1.0 / 24.0, 1.0 / 1920.0,
        1e-4, 3.0, 5.0, 1.0 / 6.0, 0.125, 1e-14, -1e-14,
    )
    tbl = bytearray()
    for v in vals:
        tbl.extend(struct.pack("<dd", v, v))
    tbl.extend(struct.pack("<QQ", 0x8000000000000000, 0x8000000000000000))  # [224]
    more = (
        1e-12, 1e-6, 1e-2, -0.9995, 0.9995,
        1e-7, 100.0, -0.999, 0.999, 10.0, 1e-3,
        1e12, 3.0, 5.0, 1e-10, 1e-20, 1e-8,
        1e-16, 1e-30,
    )
    for v in more:
        tbl.extend(struct.pack("<dd", v, v))
    asm.add_rodata("c_kconst", bytes(tbl), align=16)

    # Cancellation-free SABR log1p table `c_sabr_log1p` (16-byte stride):
    # [0]=0.15, [16]=1/3, [32]=1/5, [48]=1/7, [64]=1/9, [80]=1/11
    sabr_l1p = bytearray()
    for v in (0.15, 1.0 / 3.0, 1.0 / 5.0, 1.0 / 7.0, 1.0 / 9.0, 1.0 / 11.0):
        sabr_l1p.extend(struct.pack("<dd", v, v))
    asm.add_rodata("c_sabr_log1p", bytes(sabr_l1p), align=16)

    # Heston LM bounds & step sizes (5 doubles each, 8-byte aligned)
    asm.add_rodata("c_hlm_lo", struct.pack("<5d", 1e-4, 0.05, 1e-4, 0.02, -0.995), align=8)
    asm.add_rodata("c_hlm_hi", struct.pack("<5d", 4.0, 25.0, 4.0, 4.0, 0.995), align=8)
    asm.add_rodata("c_hlm_eps", struct.pack("<5d", 1e-5, 1e-4, 1e-5, 1e-4, 1e-4), align=8)


def emit_check_finite_bound_2d(
    asm: Arm64Asm, vreg: int, *, strict_pos: bool, fail_lbl: str, tag: str
) -> None:
    """Jump to `fail_lbl` if either lane of `vreg` is FINITE and violates >0 (or >=0).

    Non-finite values (+Inf, -Inf, NaN) pass through untouched so the post-compute
    `_check_all_finite` guard catches them with exact EXIT_NONFINITE_OUT (8).
    Clobbers: x9, x10, d15.
    """
    pass_cond = "hi" if strict_pos else "pl"
    for lane in (0, 1):
        dreg = vreg if lane == 0 else 15
        if lane == 1:
            asm.dup_d_elem1(15, vreg)
        ok_lbl = f"_chkfb_{tag}_{lane}"
        asm.fcmp_d_zero(dreg)
        asm.b_cond(pass_cond, ok_lbl)
        asm.fmov_x_d(9, dreg)
        asm.mov_imm64(10, 0x7FF0000000000000)
        asm.and_reg(9, 9, 10)
        asm.cmp(9, 10)
        asm.b_cond("eq", ok_lbl)
        asm.b(fail_lbl)
        asm.label(ok_lbl)


def emit_check_all_finite(asm: Arm64Asm, fn_label: str = "_check_all_finite") -> None:
    """Check `n` FP64 values at `x0` are all strictly finite (rejects NaN and +/-Inf).

    Input:  x0 = ptr, x1 = count
    Output: x0 = 1 if all finite, 0 if any NaN or +/-Inf.
    Preserves x19-x28, FP, LR.
    """
    asm.label(fn_label)
    asm.mov_imm64(9, 0x7FF0000000000000)
    loop_lbl = f"{fn_label}_loop"
    fail_lbl = f"{fn_label}_fail"
    ok_lbl = f"{fn_label}_ok"
    asm.label(loop_lbl)
    asm.cbz(1, ok_lbl)
    asm.ldr(10, 0, 0)
    asm.and_reg(10, 10, 9)
    asm.cmp(10, 9)
    asm.b_cond("eq", fail_lbl)
    asm.add_imm(0, 0, 8)
    asm.sub_imm(1, 1, 1)
    asm.b(loop_lbl)
    asm.label(fail_lbl)
    asm.movz(0, 0)
    asm.ret()
    asm.label(ok_lbl)
    asm.movz(0, 1)
    asm.ret()


def emit_bs76_call_2d(asm: Arm64Asm, fn_label: str = "_bs76_call_2d") -> None:
    """Vectorized 2-wide Black-76 call price using single-exp Jäckel/BS identity + _erfcx_88_4d!

    F*Phi(d1) - K*Phi(d2) = base + 0.5*F*exp(-0.5*d1^2)*(s1*erfcx(|d1|/sqrt2) + s2*erfcx(|d2|/sqrt2))
    where base = (d1>0 ? F : 0) - (d2>0 ? K : 0), s1 = (d1<0 ? +1 : -1), s2 = (d2<0 ? -1 : +1).
    Input:  v0=F, v1=K, v2=sqrtT, v3=df, v4=sigma
    Output: v0=call_price
    Preserves x19-x28, v24-v31.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 128)
    # [0]=F, [16]=K, [32]=df, [48]=s, [64]=d1, [80]=d2, [96]=E1
    asm.stp_q(0, 1, SP, 0)
    asm.fmul_2d(5, 4, 2)           # s = sigma * sqrtT
    asm.stp_q(3, 5, SP, 32)
    asm.fdiv_2d(0, 0, 1)           # F / K
    asm.bl("_ln_2d")               # v0 = ln(F/K)

    asm.ldr_q(5, SP, 48)           # s
    asm.adr(9, "c_erfcx88")
    asm.ldp_q(16, 17, 9, 32)       # -0.5, +0.5
    asm.fmul_2d(7, 5, 5)           # s^2
    asm.fmla_2d(0, 17, 7)          # ln(F/K) + 0.5*s^2
    asm.fdiv_2d(0, 0, 5)           # d1
    asm.fsub_2d(1, 0, 5)           # d2 = d1 - s
    asm.stp_q(0, 1, SP, 64)

    # E1 = exp(-0.5 * d1^2) (ONLY ONE exp_2d!)
    asm.fmul_2d(0, 0, 0)
    asm.fmul_2d(0, 0, 16)
    asm.bl("_exp_2d")
    asm.str_q(0, SP, 96)           # E1

    # erfcx(|d1|/sqrt2) and erfcx(|d2|/sqrt2) simultaneously via zero-spill _erfcx_88_4d!
    asm.adr(9, "c_erfcx88")
    asm.ldr_q(18, 9, 16)           # INV_SQRT_2
    asm.ldp_q(0, 1, SP, 64)        # d1, d2
    asm.fabs_2d(0, 0)
    asm.fabs_2d(1, 1)
    asm.fmul_2d(0, 0, 18)
    asm.fmul_2d(1, 1, 18)
    asm.bl("_erfcx_88_4d")         # v0 = ex1, v1 = ex2

    # Branchless reconstruction
    asm.adr(9, "c_erfcx88")
    asm.ldp_q(16, 17, 9, 48)       # 0.5, 0.0
    asm.ldp_q(2, 3, SP, 0)         # F, K
    asm.ldp_q(4, 5, SP, 64)        # d1, d2
    asm.ldr_q(6, SP, 96)           # E1
    asm.ldr_q(7, SP, 32)           # df

    asm.fcmgt_2d_zero(8, 4)        # d1 > 0
    asm.fcmgt_2d_zero(9, 5)        # d2 > 0
    asm.bsl_v16b(8, 2, 17)         # d1>0 ? F : 0
    asm.bsl_v16b(9, 3, 17)         # d2>0 ? K : 0
    asm.fsub_2d(8, 8, 9)           # base

    asm.fcmlt_2d_zero(10, 4)       # d1 < 0
    asm.fcmlt_2d_zero(11, 5)       # d2 < 0
    asm.fneg_2d(12, 0)             # -ex1
    asm.fneg_2d(13, 1)             # -ex2
    asm.bsl_v16b(10, 0, 12)        # s1 * ex1
    asm.bsl_v16b(11, 13, 1)        # s2 * ex2
    asm.fadd_2d(10, 10, 11)        # s1*ex1 + s2*ex2
    asm.fmul_2d(6, 6, 16)          # 0.5 * E1
    asm.fmul_2d(6, 6, 2)           # 0.5 * F * E1
    asm.fmla_2d(8, 6, 10)          # base + 0.5*F*E1*(s1*ex1 + s2*ex2)
    asm.fmul_2d(0, 7, 8)           # * df

    asm.add_imm(SP, SP, 128)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_sabr_iv_precomp_2d(asm: Arm64Asm, fn_label: str = "_sabr_iv_precomp_2d") -> None:
    """Fast 2-wide Hagan SABR IV taking precomputed (y=ln(F/K), fk_pow=(FK)^{(1-b)/2}, a_den).

    Uses cancellation-free exact-at-zero rationalized log1p for |w| < 0.15 (< 1e-15 near ATM).
    ZERO ln(F/K), ZERO ln(F*K), ZERO exp calls — ONLY ONE _ln_2d!
    Input:  v0=y, v1=fk_pow, v2=a_den, v3=T, v4=alpha, v5=beta, v6=rho, v7=nu
    Output: v0=sigma_sabr
    Preserves x19-x28, v24-v31.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 160)
    # [0]=y, [16]=fk_pow, [32]=a_den, [48]=T, [64]=alpha, [80]=beta, [96]=rho, [112]=nu, [128]=z, [144]=sq
    asm.stp_q(0, 1, SP, 0)
    asm.stp_q(2, 3, SP, 32)
    asm.stp_q(4, 5, SP, 64)
    asm.stp_q(6, 7, SP, 96)

    # z = (nu / alpha) * fk_pow * y
    asm.fdiv_2d(8, 7, 4)
    asm.fmul_2d(8, 8, 1)
    asm.fmul_2d(8, 8, 0)           # z
    asm.str_q(8, SP, 128)

    # sq = sqrt(1 - 2*rho*z + z^2); arg = (sq + z - rho) / (1 - rho)
    asm.adr(9, "c_kconst")
    asm.ldp_q(16, 17, 9, 32)       # 1.0, 2.0
    asm.fmul_2d(2, 17, 6)          # 2*rho
    vmov(asm, 3, 16)
    asm.fmls_2d(3, 2, 8)
    asm.fmla_2d(3, 8, 8)
    asm.fsqrt_2d(3, 3)             # sq
    asm.str_q(3, SP, 144)
    asm.fadd_2d(3, 3, 8)
    asm.fsub_2d(3, 3, 6)
    asm.fsub_2d(4, 16, 6)
    asm.fdiv_2d(0, 3, 4)
    asm.bl("_ln_2d")               # v0 = x(z)

    # Cancellation-free exact-at-zero z/x(z):
    # wz = (2*(1-rho) + z*(1 + (z - 2*rho)/(sq + 1))) / ((1-rho)*(sq + 1)), w = z*wz
    asm.adr(9, "c_kconst")
    asm.ldp_q(17, 18, 9, 32)       # 1.0, 2.0
    asm.ldr_q(1, SP, 128)          # z
    asm.ldr_q(5, SP, 96)           # rho
    asm.ldr_q(6, SP, 144)          # sq

    asm.fsub_2d(4, 17, 5)          # 1 - rho
    asm.fadd_2d(7, 6, 17)          # sq + 1
    asm.fmul_2d(8, 18, 5)          # 2*rho
    asm.fsub_2d(8, 1, 8)           # z - 2*rho
    asm.fdiv_2d(8, 8, 7)           # (z - 2*rho)/(sq + 1)
    asm.fadd_2d(8, 8, 17)          # 1 + (z - 2*rho)/(sq + 1)
    asm.fmul_2d(10, 18, 4)         # 2*(1 - rho)
    asm.fmla_2d(10, 1, 8)          # 2*(1-rho) + z*(...)
    asm.fmul_2d(11, 4, 7)          # (1 - rho)*(sq + 1)
    asm.fdiv_2d(8, 10, 11)         # v8 = wz
    asm.fmul_2d(10, 1, 8)          # v10 = w = z * wz

    asm.adr(10, "c_sabr_log1p")
    asm.ldr_q(19, 10, 0)           # 0.15
    asm.fabs_2d(2, 10)             # |w|
    asm.fcmgt_2d(15, 19, 2)        # m_small = (|w| < 0.15)

    # Regular branch: zx_reg = z / (m_small ? 1.0 : x(z))
    vmov(asm, 3, 15)
    asm.bsl_v16b(3, 17, 0)
    asm.fdiv_2d(3, 1, 3)           # zx_reg

    # Small-|w| branch: s = w/(2+w), poly = 1 + s2*(1/3 + s2*(1/5 + s2*(1/7 + s2*(1/9 + s2/11))))
    # zx_small = (2 + w) / (2 * wz * poly)
    asm.fadd_2d(11, 18, 10)        # 2 + w
    asm.fdiv_2d(12, 10, 11)        # s
    asm.fmul_2d(12, 12, 12)        # s2
    asm.ldp_q(20, 21, 10, 16)      # 1/3, 1/5
    asm.ldp_q(22, 23, 10, 48)      # 1/7, 1/9
    asm.ldr_q(13, 10, 80)          # 1/11
    asm.fmla_2d(23, 12, 13)        # 1/9 + s2/11
    asm.fmla_2d(22, 12, 23)        # 1/7 + s2*(...)
    asm.fmla_2d(21, 12, 22)        # 1/5 + s2*(...)
    asm.fmla_2d(20, 12, 21)        # 1/3 + s2*(...)
    vmov(asm, 13, 17)              # 1.0
    asm.fmla_2d(13, 12, 20)        # poly
    asm.fmul_2d(13, 13, 8)         # wz * poly
    asm.fmul_2d(13, 13, 18)        # 2 * wz * poly
    asm.fdiv_2d(10, 11, 13)        # zx_small
    asm.bsl_v16b(15, 10, 3)        # z_over_x

    asm.ldr_q(10, SP, 16)          # fk_pow
    asm.ldp_q(21, 2, SP, 32)       # a_den, T
    asm.ldp_q(3, 6, SP, 64)        # alpha, beta
    asm.ldr_q(7, SP, 112)          # nu
    asm.fmul_2d(4, 5, 5)           # r2 = rho^2
    asm.ldr_q(19, 9, 128)          # 3.0
    asm.fsub_2d(11, 17, 6)         # omb
    asm.fmul_2d(12, 11, 11)        # omb2
    asm.ldr_q(18, 9, 80)           # 1/24

    asm.fdiv_2d(14, 3, 10)         # alpha / fk_pow
    asm.fmul_2d(22, 14, 14)
    asm.fmul_2d(22, 22, 12)
    asm.fmul_2d(22, 22, 18)        # c1

    asm.ldr_q(16, 9, 64)           # 0.25
    asm.fmul_2d(23, 16, 5)
    asm.fmul_2d(23, 23, 6)
    asm.fmul_2d(23, 23, 7)
    asm.fmul_2d(23, 23, 14)        # c2

    asm.ldr_q(16, 9, 48)           # 2.0
    asm.fmls_2d(16, 19, 4)
    asm.fmul_2d(16, 16, 18)
    asm.fmul_2d(13, 7, 7)
    asm.fmul_2d(16, 16, 13)        # c3

    asm.fadd_2d(22, 22, 23)
    asm.fadd_2d(22, 22, 16)
    vmov(asm, 0, 17)
    asm.fmla_2d(0, 2, 22)
    asm.fdiv_2d(14, 14, 21)
    asm.fmul_2d(14, 14, 15)
    asm.fmul_2d(0, 14, 0)

    asm.add_imm(SP, SP, 160)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_sabr_iv_2d(asm: Arm64Asm, fn_label: str = "_sabr_iv_2d") -> None:
    """Vectorized 2-wide Hagan et al. (2002) SABR IV + exact-at-zero cancellation-free log1p.

    Input:  v0=F, v1=K, v2=T, v3=alpha, v4=beta, v5=rho, v6=nu
    Output: v0=sigma_sabr
    Preserves x19-x28, v24-v31. Zero 0/0 cancellation at F==K or anywhere near ATM!
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 176)
    # [0]=F, [16]=K, [32]=T, [48]=alpha, [64]=beta, [80]=rho, [96]=nu,
    # [112]=y, [128]=fk_pow, [144]=z, [160]=sq
    asm.stp_q(0, 1, SP, 0)
    asm.stp_q(2, 3, SP, 32)
    asm.stp_q(4, 5, SP, 64)
    asm.str_q(6, SP, 96)

    # Simultaneously compute y = ln(F/K) and ln(F*K) via ONE _ln_4d call!
    asm.fdiv_2d(7, 0, 1)           # F / K
    asm.fmul_2d(1, 0, 1)           # F * K
    vmov(asm, 0, 7)
    asm.bl("_ln_4d")               # v0 = y = ln(F/K), v1 = ln(F*K)
    asm.str_q(0, SP, 112)          # save y

    asm.adr(9, "c_kconst")
    asm.ldp_q(16, 17, 9, 16)       # 0.5, 1.0
    asm.ldr_q(4, SP, 64)           # beta
    asm.fsub_2d(5, 17, 4)          # omb = 1 - beta
    asm.fmul_2d(0, 16, 5)          # 0.5 * omb
    asm.fmul_2d(0, 0, 1)           # 0.5 * omb * ln(F*K)
    asm.bl("_exp_2d")              # v0 = fk_pow = (F*K)^{(1-beta)/2}
    asm.str_q(0, SP, 128)          # save fk_pow

    # z = (nu / alpha) * fk_pow * y
    asm.ldr_q(3, SP, 48)           # alpha
    asm.ldr_q(6, SP, 96)           # nu
    asm.ldr_q(7, SP, 112)          # y
    asm.fdiv_2d(1, 6, 3)
    asm.fmul_2d(1, 1, 0)
    asm.fmul_2d(1, 1, 7)           # v1 = z
    asm.str_q(1, SP, 144)          # save z

    # sq = sqrt(1 - 2*rho*z + z^2); arg = (sq + z - rho) / (1 - rho)
    asm.adr(9, "c_kconst")
    asm.ldp_q(16, 17, 9, 32)       # 1.0, 2.0
    asm.ldr_q(5, SP, 80)           # rho
    asm.fmul_2d(2, 17, 5)          # 2*rho
    vmov(asm, 3, 16)               # 1.0
    asm.fmls_2d(3, 2, 1)           # 1 - 2*rho*z
    asm.fmla_2d(3, 1, 1)           # 1 - 2*rho*z + z^2
    asm.fsqrt_2d(3, 3)             # sq
    asm.str_q(3, SP, 160)
    asm.fadd_2d(3, 3, 1)           # sq + z
    asm.fsub_2d(3, 3, 5)           # sq + z - rho
    asm.fsub_2d(4, 16, 5)          # 1 - rho
    asm.fdiv_2d(0, 3, 4)           # arg
    asm.bl("_ln_2d")               # v0 = x(z)

    # Cancellation-free exact-at-zero z/x(z) for |w| < 0.15
    asm.adr(9, "c_kconst")
    asm.ldp_q(17, 18, 9, 32)       # 1.0, 2.0
    asm.ldr_q(1, SP, 144)          # z
    asm.ldr_q(5, SP, 80)           # rho
    asm.ldr_q(6, SP, 160)          # sq

    asm.fsub_2d(4, 17, 5)          # 1 - rho
    asm.fadd_2d(7, 6, 17)          # sq + 1
    asm.fmul_2d(8, 18, 5)          # 2*rho
    asm.fsub_2d(8, 1, 8)           # z - 2*rho
    asm.fdiv_2d(8, 8, 7)
    asm.fadd_2d(8, 8, 17)
    asm.fmul_2d(10, 18, 4)
    asm.fmla_2d(10, 1, 8)
    asm.fmul_2d(11, 4, 7)
    asm.fdiv_2d(8, 10, 11)         # wz
    asm.fmul_2d(10, 1, 8)          # w = z * wz

    asm.adr(10, "c_sabr_log1p")
    asm.ldr_q(19, 10, 0)           # 0.15
    asm.fabs_2d(2, 10)
    asm.fcmgt_2d(15, 19, 2)        # m_small = (|w| < 0.15)

    vmov(asm, 3, 15)
    asm.bsl_v16b(3, 17, 0)
    asm.fdiv_2d(3, 1, 3)           # zx_reg

    asm.fadd_2d(11, 18, 10)        # 2 + w
    asm.fdiv_2d(12, 10, 11)        # s
    asm.fmul_2d(12, 12, 12)        # s2
    asm.ldp_q(20, 21, 10, 16)      # 1/3, 1/5
    asm.ldp_q(22, 23, 10, 48)      # 1/7, 1/9
    asm.ldr_q(13, 10, 80)          # 1/11
    asm.fmla_2d(23, 12, 13)
    asm.fmla_2d(22, 12, 23)
    asm.fmla_2d(21, 12, 22)
    asm.fmla_2d(20, 12, 21)
    vmov(asm, 13, 17)
    asm.fmla_2d(13, 12, 20)
    asm.fmul_2d(13, 13, 8)
    asm.fmul_2d(13, 13, 18)
    asm.fdiv_2d(10, 11, 13)        # zx_small
    asm.bsl_v16b(15, 10, 3)        # v15 = z_over_x

    # Assemble full Hagan formula
    asm.ldp_q(2, 3, SP, 32)        # T, alpha
    asm.ldr_q(6, SP, 64)           # beta
    asm.ldr_q(7, SP, 96)           # nu
    asm.ldp_q(8, 10, SP, 112)      # y, fk_pow
    asm.fmul_2d(4, 5, 5)           # r2 = rho^2
    asm.ldr_q(19, 9, 128)          # 3.0

    asm.fsub_2d(11, 17, 6)         # omb = 1 - beta
    asm.fmul_2d(12, 11, 11)        # omb2
    asm.fmul_2d(13, 8, 8)          # y2
    asm.ldp_q(18, 20, 9, 80)       # 1/24, 1/1920
    # a_den = 1 + (omb2/24)*y2 + (omb2^2/1920)*y2^2
    asm.fmul_2d(14, 12, 18)        # omb2/24
    vmov(asm, 21, 17)              # 1.0
    asm.fmla_2d(21, 14, 13)
    asm.fmul_2d(14, 12, 12)        # omb4
    asm.fmul_2d(14, 14, 20)        # omb4/1920
    asm.fmul_2d(13, 13, 13)        # y4
    asm.fmla_2d(21, 14, 13)        # v21 = a_den

    # c1 = (omb2 * alpha^2) / (24 * fk_pow^2) = (omb2/24) * (alpha / fk_pow)^2
    asm.fdiv_2d(14, 3, 10)         # alpha / fk_pow
    asm.fmul_2d(22, 14, 14)        # (alpha / fk_pow)^2
    asm.fmul_2d(22, 22, 12)
    asm.fmul_2d(22, 22, 18)        # c1

    # c2 = 0.25 * rho * beta * nu * (alpha / fk_pow)
    asm.ldr_q(16, 9, 64)           # 0.25
    asm.fmul_2d(23, 16, 5)         # 0.25*rho
    asm.fmul_2d(23, 23, 6)         # *beta
    asm.fmul_2d(23, 23, 7)         # *nu
    asm.fmul_2d(23, 23, 14)        # c2

    # c3 = ((2 - 3*r2) / 24) * nu^2
    asm.ldr_q(16, 9, 48)           # 2.0
    asm.fmls_2d(16, 19, 4)         # 2 - 3*r2
    asm.fmul_2d(16, 16, 18)        # / 24
    asm.fmul_2d(13, 7, 7)          # nu^2
    asm.fmul_2d(16, 16, 13)        # c3

    asm.fadd_2d(22, 22, 23)
    asm.fadd_2d(22, 22, 16)        # c1 + c2 + c3
    vmov(asm, 0, 17)               # 1.0
    asm.fmla_2d(0, 2, 22)          # corr = 1 + T*(c1+c2+c3)

    # result = (alpha / (fk_pow * a_den)) * z_over_x * corr = (alpha/fk_pow) / a_den * z_over_x * corr
    asm.fdiv_2d(14, 14, 21)
    asm.fmul_2d(14, 14, 15)
    asm.fmul_2d(0, 14, 0)

    asm.add_imm(SP, SP, 176)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_eval_sabr_smile(asm: Arm64Asm, fn_label: str = "_eval_sabr_smile") -> None:
    """Mode 0 kernel: evaluate SABR IV + Black-76 call + Breeden-Litzenberger density/arb flag.

    Input:  x0 = K_ptr, x1 = n, x2 = params_ptr ([F, T, r, alpha, beta, rho, nu, dk_fd]), x3 = out4_ptr
    Output: x0 = n_arb (count of strikes with negative risk-neutral density < -1e-14)
    Preserves x19-x28, FP, LR.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.sub_imm(SP, SP, 144)
    # Stack [0..143]: [0]=F, [16]=T, [32]=sqrtT, [48]=df, [64]=erT, [80]=alpha, [96]=beta,
    # [112]=rho, [128]=nu  (and dk_fd in v24, 0.25 in v25, 2.0 in v26, -1e-14 in v27!)

    asm.mov(19, 0)     # K_ptr
    asm.mov(20, 1)     # n
    asm.mov(21, 3)     # out4_ptr
    asm.movz(22, 0)    # i = 0
    asm.movz(23, 0)    # n_arb = 0
    asm.mov(24, 2)     # params_ptr

    # Load and broadcast parameters
    asm.ld1r_2d(0, 24)             # F
    asm.add_imm(9, 24, 8)
    asm.ld1r_2d(1, 9)              # T
    asm.fsqrt_2d(2, 1)             # sqrtT
    asm.stp_q(0, 1, SP, 0)
    asm.str_q(2, SP, 32)

    asm.add_imm(9, 24, 16)
    asm.ld1r_2d(3, 9)              # r
    asm.fmul_2d(0, 3, 1)           # r*T
    asm.fneg_2d(1, 0)              # -r*T
    asm.bl("_exp_4d")              # v0 = exp(r*T) = erT, v1 = exp(-r*T) = df
    asm.stp_q(1, 0, SP, 48)        # [48]=df, [64]=erT

    for idx, off in ((0, 24), (1, 32), (2, 40), (3, 48)):
        asm.add_imm(9, 24, off)
        asm.ld1r_2d(idx, 9)
    asm.stp_q(0, 1, SP, 80)        # alpha, beta
    asm.stp_q(2, 3, SP, 112)       # rho, nu

    asm.add_imm(9, 24, 56)
    asm.ld1r_2d(24, 9)             # v24 = dk_fd (preserved across calls!)
    asm.adr(9, "c_kconst")
    asm.ldr_q(25, 9, 64)           # v25 = 0.25
    asm.ldr_q(26, 9, 48)           # v26 = 2.0
    asm.ldr_q(27, 9, 208)          # v27 = -1e-14

    loop_lbl = f"{fn_label}_loop"
    done_lbl = f"{fn_label}_done"
    tail_load = f"{fn_label}_tail_load"
    have_k = f"{fn_label}_have_k"
    store_one = f"{fn_label}_store_one"

    asm.cbz(20, done_lbl)
    asm.label(loop_lbl)

    # Load pair of strikes (or duplicate last strike if odd tail)
    asm.add_imm(9, 22, 1)
    asm.cmp(9, 20)
    asm.b_cond("hs", tail_load)
    asm.add(9, 19, 22, shift_lsl=3)
    asm.ldr_q(28, 9, 0)            # v28 = K pair
    asm.b(have_k)
    asm.label(tail_load)
    asm.add(9, 19, 22, shift_lsl=3)
    asm.ld1r_2d(28, 9)             # v28 = K_last duplicated

    asm.label(have_k)
    # h = min(dk_fd, 0.25 * K) -> v29
    asm.fmul_2d(29, 25, 28)
    asm.fmin_2d(29, 29, 24)

    # 1. Center K: sig0 -> v30, c0 -> v31 (reject finite sig <= 0 or call < 0!)
    asm.ldp_q(0, 2, SP, 0)         # F, T
    vmov(asm, 1, 28)               # K
    asm.ldp_q(3, 4, SP, 80)        # alpha, beta
    asm.ldp_q(5, 6, SP, 112)       # rho, nu
    asm.bl("_sabr_iv_2d")
    emit_check_finite_bound_2d(asm, 0, strict_pos=True, fail_lbl="_fail_domain", tag="sabr_s0")
    vmov(asm, 30, 0)               # v30 = sig0 (preserved!)
    vmov(asm, 4, 0)
    asm.ldr_q(0, SP, 0)            # F
    vmov(asm, 1, 28)               # K
    asm.ldp_q(2, 3, SP, 32)        # sqrtT, df
    asm.bl("_bs76_call_2d")
    emit_check_finite_bound_2d(asm, 0, strict_pos=False, fail_lbl="_fail_domain", tag="sabr_c0")
    vmov(asm, 31, 0)               # v31 = c0 (preserved!)

    # 2. K - h: sigm -> cm -> WS_K[0]
    asm.ldp_q(0, 2, SP, 0)
    asm.fsub_2d(1, 28, 29)         # K - h
    asm.ldp_q(3, 4, SP, 80)
    asm.ldp_q(5, 6, SP, 112)
    asm.bl("_sabr_iv_2d")
    emit_check_finite_bound_2d(asm, 0, strict_pos=True, fail_lbl="_fail_domain", tag="sabr_sm")
    vmov(asm, 4, 0)
    asm.ldr_q(0, SP, 0)
    asm.fsub_2d(1, 28, 29)
    asm.ldp_q(2, 3, SP, 32)
    asm.bl("_bs76_call_2d")
    emit_check_finite_bound_2d(asm, 0, strict_pos=False, fail_lbl="_fail_domain", tag="sabr_cm")
    asm.str_q(0, WS, WS_K[0])      # save cm

    # 3. K + h: sigp -> cp -> v0
    asm.ldp_q(0, 2, SP, 0)
    asm.fadd_2d(1, 28, 29)         # K + h
    asm.ldp_q(3, 4, SP, 80)
    asm.ldp_q(5, 6, SP, 112)
    asm.bl("_sabr_iv_2d")
    emit_check_finite_bound_2d(asm, 0, strict_pos=True, fail_lbl="_fail_domain", tag="sabr_sp")
    vmov(asm, 4, 0)
    asm.ldr_q(0, SP, 0)
    asm.fadd_2d(1, 28, 29)
    asm.ldp_q(2, 3, SP, 32)
    asm.bl("_bs76_call_2d")        # v0 = cp
    emit_check_finite_bound_2d(asm, 0, strict_pos=False, fail_lbl="_fail_domain", tag="sabr_cp")

    # bl_dens = erT * (cp + cm - 2*c0) / (h*h)
    asm.ldr_q(1, WS, WS_K[0])      # cm
    asm.ldr_q(2, SP, 64)           # erT
    asm.fadd_2d(0, 0, 1)           # cp + cm
    asm.fmls_2d(0, 26, 31)         # - 2*c0
    asm.fmul_2d(0, 0, 2)           # * erT
    asm.fmul_2d(3, 29, 29)         # h^2
    asm.fdiv_2d(4, 0, 3)           # v4 = bl_dens

    # Store lane 0 to out4[4*i .. 4*i+3]
    asm.adr(9, "c_kconst")
    asm.ldr_d(6, 9, 0)             # 0.0
    asm.ldr_d(7, 9, 32)            # 1.0
    asm.add(10, 21, 22, shift_lsl=5)  # out4 + i*32
    asm.str_d(30, 10, 0)           # sig0[0]
    asm.str_d(31, 10, 8)           # c0[0]
    asm.str_d(4, 10, 16)           # bl_dens[0]
    asm.fcmp_d(4, 27)              # bl_dens[0] < -1e-14?
    fl0_no = f"{fn_label}_fl0_no"
    fl0_done = f"{fn_label}_fl0_done"
    asm.b_cond("ge", fl0_no)
    asm.str_d(7, 10, 24)
    asm.add_imm(23, 23, 1)
    asm.b(fl0_done)
    asm.label(fl0_no)
    asm.str_d(6, 10, 24)
    asm.label(fl0_done)

    # Check if lane 1 exists (i + 1 < n)
    asm.add_imm(9, 22, 1)
    asm.cmp(9, 20)
    asm.b_cond("hs", store_one)
    asm.dup_d_elem1(0, 30)
    asm.dup_d_elem1(1, 31)
    asm.dup_d_elem1(2, 4)
    asm.str_d(0, 10, 32)           # sig0[1]
    asm.str_d(1, 10, 40)           # c0[1]
    asm.str_d(2, 10, 48)           # bl_dens[1]
    asm.fcmp_d(2, 27)
    fl1_no = f"{fn_label}_fl1_no"
    fl1_done = f"{fn_label}_fl1_done"
    asm.b_cond("ge", fl1_no)
    asm.str_d(7, 10, 56)
    asm.add_imm(23, 23, 1)
    asm.b(fl1_done)
    asm.label(fl1_no)
    asm.str_d(6, 10, 56)
    asm.label(fl1_done)

    asm.label(store_one)
    asm.add_imm(22, 22, 2)
    asm.cmp(22, 20)
    asm.b_cond("lo", loop_lbl)

    asm.label(done_lbl)
    asm.mov(0, 23)
    asm.add_imm(SP, SP, 144)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_solve_nxn(asm: Arm64Asm, fn_label: str = "_solve_nxn") -> None:
    """Gaussian elimination with partial pivoting on augmented [N x (N+1)] FP64 matrix.

    Input:  x0 = M_ptr (N rows of (N+1) doubles), x1 = x_out_ptr (N doubles), x2 = N (3 or 5)
    Output: x0 = 1 if solved, 0 if singular (|pivot| < 1e-30).
    Preserves x19-x28, FP, LR.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)

    asm.mov(19, 0)         # M
    asm.mov(20, 1)         # x_out
    asm.mov(21, 2)         # N
    asm.add_imm(22, 2, 1)  # stride = N + 1 (doubles per row)
    asm.adr(9, "c_kconst")
    asm.ldr_d(15, 9, 528)  # 1e-30

    # Forward elimination: col = 0 .. N-1 (x23)
    asm.movz(23, 0)
    col_loop = f"{fn_label}_col"
    col_done = f"{fn_label}_col_done"
    asm.label(col_loop)
    asm.cmp(23, 21)
    asm.b_cond("hs", col_done)

    # Find pivot row piv (x24) in [col .. N-1]
    asm.mov(24, 23)
    asm.mul(9, 23, 22)
    asm.add(9, 9, 23)
    asm.ldr_d_reg_lsl3(0, 19, 9)
    asm.fabs_d(0, 0)       # d0 = best

    asm.add_imm(10, 23, 1) # r = col + 1
    piv_loop = f"{fn_label}_piv"
    piv_done = f"{fn_label}_piv_done"
    piv_next = f"{fn_label}_piv_next"
    asm.label(piv_loop)
    asm.cmp(10, 21)
    asm.b_cond("hs", piv_done)
    asm.mul(9, 10, 22)
    asm.add(9, 9, 23)
    asm.ldr_d_reg_lsl3(1, 19, 9)
    asm.fabs_d(1, 1)
    asm.fcmp_d(1, 0)
    asm.b_cond("le", piv_next)
    asm.fmov_d(0, 1)
    asm.mov(24, 10)
    asm.label(piv_next)
    asm.add_imm(10, 10, 1)
    asm.b(piv_loop)
    asm.label(piv_done)

    # Check singularity: best < 1e-30 -> fail
    not_sing = f"{fn_label}_ns"
    asm.fcmp_d(0, 15)
    asm.b_cond("ge", not_sing)
    asm.movz(0, 0)
    asm.b(f"{fn_label}_ret")
    asm.label(not_sing)

    # Swap rows col and piv if piv != col
    no_swap = f"{fn_label}_noswap"
    asm.cmp(24, 23)
    asm.b_cond("eq", no_swap)
    asm.mov(10, 23)        # j = col
    sw_loop = f"{fn_label}_sw"
    asm.label(sw_loop)
    asm.cmp(10, 22)
    asm.b_cond("hs", no_swap)
    asm.mul(11, 23, 22)
    asm.add(11, 11, 10)
    asm.mul(12, 24, 22)
    asm.add(12, 12, 10)
    asm.ldr_d_reg_lsl3(1, 19, 11)
    asm.ldr_d_reg_lsl3(2, 19, 12)
    asm.str_d_reg_lsl3(2, 19, 11)
    asm.str_d_reg_lsl3(1, 19, 12)
    asm.add_imm(10, 10, 1)
    asm.b(sw_loop)
    asm.label(no_swap)

    # inv = 1.0 / M[col][col]
    asm.adr(9, "c_kconst")
    asm.ldr_d(3, 9, 32)    # 1.0
    asm.mul(11, 23, 22)
    asm.add(11, 11, 23)
    asm.ldr_d_reg_lsl3(4, 19, 11)
    asm.fdiv_d(3, 3, 4)    # d3 = inv

    # Eliminate rows r = col + 1 .. N - 1
    asm.add_imm(10, 23, 1)
    el_r = f"{fn_label}_elr"
    el_r_done = f"{fn_label}_elr_done"
    asm.label(el_r)
    asm.cmp(10, 21)
    asm.b_cond("hs", el_r_done)
    asm.mul(12, 10, 22)
    asm.add(13, 12, 23)
    asm.ldr_d_reg_lsl3(4, 19, 13)
    asm.fmul_d(4, 4, 3)    # d4 = f = M[r][col] * inv

    asm.add_imm(14, 23, 1) # j = col + 1
    el_j = f"{fn_label}_elj"
    el_j_done = f"{fn_label}_elj_done"
    asm.label(el_j)
    asm.cmp(14, 22)
    asm.b_cond("hs", el_j_done)
    asm.mul(11, 23, 22)
    asm.add(11, 11, 14)    # [col][j]
    asm.add(13, 12, 14)    # [r][j]
    asm.ldr_d_reg_lsl3(5, 19, 11)
    asm.ldr_d_reg_lsl3(6, 19, 13)
    asm.fmsub_d(6, 4, 5, 6)  # M[r][j] -= f * M[col][j]
    asm.str_d_reg_lsl3(6, 19, 13)
    asm.add_imm(14, 14, 1)
    asm.b(el_j)
    asm.label(el_j_done)

    asm.add_imm(10, 10, 1)
    asm.b(el_r)
    asm.label(el_r_done)

    asm.add_imm(23, 23, 1)
    asm.b(col_loop)
    asm.label(col_done)

    # Back substitution: i = N-1 down to 0
    asm.mov(23, 21)
    bs_loop = f"{fn_label}_bs"
    bs_done = f"{fn_label}_bs_done"
    asm.label(bs_loop)
    asm.cbz(23, bs_done)
    asm.sub_imm(23, 23, 1)
    asm.mul(11, 23, 22)
    asm.add(12, 11, 21)    # [i][N] = rhs
    asm.ldr_d_reg_lsl3(0, 19, 12)  # d0 = s

    asm.add_imm(14, 23, 1) # j = i + 1
    bs_j = f"{fn_label}_bsj"
    bs_j_done = f"{fn_label}_bsj_done"
    asm.label(bs_j)
    asm.cmp(14, 21)
    asm.b_cond("hs", bs_j_done)
    asm.add(12, 11, 14)
    asm.ldr_d_reg_lsl3(1, 19, 12)
    asm.ldr_d_reg_lsl3(2, 20, 14)
    asm.fmsub_d(0, 1, 2, 0)  # s -= M[i][j] * x[j]
    asm.add_imm(14, 14, 1)
    asm.b(bs_j)
    asm.label(bs_j_done)

    asm.add(12, 11, 23)
    asm.ldr_d_reg_lsl3(1, 19, 12)
    asm.fdiv_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 20, 23)
    asm.b(bs_loop)
    asm.label(bs_done)

    asm.movz(0, 1)
    asm.label(f"{fn_label}_ret")
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_clamp_d(asm: Arm64Asm, dst: int, lo_reg: int, hi_reg: int) -> None:
    asm.fmax_d(dst, dst, lo_reg)
    asm.fmin_d(dst, dst, hi_reg)


def emit_calib_sabr_one(asm: Arm64Asm, fn_label: str = "_calib_sabr_one") -> None:
    """Mode 1 kernel: vectorized NEON Levenberg-Marquardt SABR calibration for one smile.

    Input:  x0 = batch_in_ptr ([8d params: F,T,r,beta,alpha0,rho0,nu0,dk_fd] + K[n] + iv[n] + w[n]),
            x1 = n, x2 = max_iter, x3 = out_ptr ([8d summary] + smile[4*n])
    Preserves x19-x28, FP, LR.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)
    asm.sub_imm(SP, SP, 352)
    # Stack layout:
    # [0]=F(2d), [16]=T(2d), [32]=beta(2d), [48]=alpha(d), [56]=rho(d), [64]=nu(d),
    # [72]=sse(d), [80]=lam(d), [88]=it_done(u64), [96]=da(d), [104]=rp(d), [112]=rm(d),
    # [120]=np(d), [128]=nm(d), [136]=inv_da(d), [144]=inv_dr(d), [152]=inv_dn(d),
    # [160..303]=H/g 9 vectors (h00,h01,h02,h11,h12,h22,g0,g1,g2 = 144B),
    # [304..351]=params_buf (64B? wait: put params_buf for _eval_sabr_smile at WS_K[40..43]!)

    asm.mov(19, 0)           # in_ptr
    asm.mov(20, 1)           # n
    asm.mov(21, 2)           # max_iter
    asm.mov(22, 3)           # out_ptr
    asm.add_imm(23, 19, 64)  # K_ptr
    asm.add(24, 23, 20, shift_lsl=3)  # iv_ptr
    asm.add(25, 24, 20, shift_lsl=3)  # w_ptr

    # Load F, T, beta as 2D vectors; alpha, rho, nu as scalars
    asm.ld1r_2d(0, 19)
    asm.add_imm(9, 19, 8)
    asm.ld1r_2d(1, 9)
    asm.add_imm(9, 19, 24)
    asm.ld1r_2d(2, 9)
    asm.stp_q(0, 1, SP, 0)
    asm.str_q(2, SP, 32)

    asm.ldr_d(0, 19, 32)     # alpha0
    asm.ldr_d(1, 19, 40)     # rho0
    asm.ldr_d(2, 19, 48)     # nu0
    asm.str_d(0, SP, 48)
    asm.str_d(1, SP, 56)
    asm.str_d(2, SP, 64)

    asm.adr(9, "c_kconst")
    asm.ldr_d(3, 9, 400)     # lam = 1e-3
    asm.str_d(3, SP, 80)
    asm.movz(9, 0)
    asm.str(9, SP, 88)       # it_done = 0

    # Helper inline SSE evaluator for (alpha, rho, nu) -> d0
    def _emit_sabr_sse(tag: str, a_off: int, r_off: int, n_off: int) -> None:
        asm.adr(9, "c_kconst")
        asm.ldr_q(24, 9, 0)  # v24 = sse_acc = 0.0
        asm.movz(26, 0)      # i = 0
        lp = f"{fn_label}_sse_{tag}_lp"
        dn = f"{fn_label}_sse_{tag}_dn"
        tl = f"{fn_label}_sse_{tag}_tl"
        hk = f"{fn_label}_sse_{tag}_hk"
        asm.cbz(20, dn)
        asm.label(lp)
        asm.add_imm(9, 26, 1)
        asm.cmp(9, 20)
        asm.b_cond("hs", tl)
        asm.add(9, 23, 26, shift_lsl=3)
        asm.ldr_q(1, 9, 0)
        asm.add(9, 24, 26, shift_lsl=3)
        asm.ldr_q(25, 9, 0)
        asm.add(9, 25, 26, shift_lsl=3)
        asm.ldr_q(26, 9, 0)
        asm.b(hk)
        asm.label(tl)
        asm.add(9, 23, 26, shift_lsl=3)
        asm.ld1r_2d(1, 9)
        asm.add(9, 24, 26, shift_lsl=3)
        asm.ld1r_2d(25, 9)
        asm.add(9, 25, 26, shift_lsl=3)
        asm.ldr_d(26, 9, 0)  # lane 1 zero!
        asm.label(hk)
        asm.ldp_q(0, 2, SP, 0)    # F, T
        asm.ldr_q(4, SP, 32)      # beta
        asm.add_imm(9, SP, a_off)
        asm.ld1r_2d(3, 9)
        asm.add_imm(9, SP, r_off)
        asm.ld1r_2d(5, 9)
        asm.add_imm(9, SP, n_off)
        asm.ld1r_2d(6, 9)
        asm.bl("_sabr_iv_2d")
        asm.fsub_2d(0, 0, 25)     # diff
        asm.fmul_2d(0, 0, 0)      # diff^2
        asm.fmla_2d(24, 26, 0)    # sse += w * diff^2
        asm.add_imm(26, 26, 2)
        asm.cmp(26, 20)
        asm.b_cond("lo", lp)
        asm.label(dn)
        asm.faddp_d(0, 24)

    _emit_sabr_sse("init", 48, 56, 64)
    asm.str_d(0, SP, 72)     # initial sse

    # Main LM loop
    lm_loop = f"{fn_label}_lm"
    lm_done = f"{fn_label}_lm_done"
    asm.label(lm_loop)
    asm.ldr(9, SP, 88)
    asm.cmp(9, 21)
    asm.b_cond("hs", lm_done)
    asm.add_imm(9, 9, 1)
    asm.str(9, SP, 88)

    # Compute finite-difference step sizes & perturbed params
    asm.adr(9, "c_kconst")
    asm.ldr_d(10, 9, 256)    # 1e-6
    asm.ldr_d(11, 9, 272)    # 1e-2
    asm.ldr_d(12, 9, 48)     # 2.0
    asm.ldr_d(13, 9, 32)     # 1.0
    asm.ldr_d(0, SP, 48)     # alpha
    asm.ldr_d(1, SP, 56)     # rho
    asm.ldr_d(2, SP, 64)     # nu

    asm.fmax_d(3, 0, 11)
    asm.fmul_d(3, 3, 10)     # da
    asm.str_d(3, SP, 96)
    asm.fmul_d(4, 12, 3)
    asm.fdiv_d(4, 13, 4)
    asm.str_d(4, SP, 136)    # inv_da = 1/(2*da)

    asm.ldr_d(14, 9, 288)    # -0.9995
    asm.ldr_d(15, 9, 304)    # +0.9995
    asm.fadd_d(4, 1, 10)
    _emit_clamp_d(asm, 4, 14, 15)  # rp
    asm.fsub_d(5, 1, 10)
    _emit_clamp_d(asm, 5, 14, 15)  # rm
    asm.str_d(4, SP, 104)
    asm.str_d(5, SP, 112)
    asm.fsub_d(6, 4, 5)
    asm.fdiv_d(6, 13, 6)
    asm.str_d(6, SP, 144)    # inv_dr

    asm.fmax_d(3, 2, 11)
    asm.fmul_d(3, 3, 10)     # dn
    asm.fadd_d(4, 2, 3)      # np
    asm.fsub_d(5, 2, 3)
    asm.ldr_d(14, 9, 320)    # 1e-7
    asm.fmax_d(5, 5, 14)     # nm
    asm.str_d(4, SP, 120)
    asm.str_d(5, SP, 128)
    asm.fsub_d(6, 4, 5)
    asm.fdiv_d(6, 13, 6)
    asm.str_d(6, SP, 152)    # inv_dn

    # Zero 9 accumulators in SP[160..303]
    asm.movi_2d_zero(0)
    for k in range(9):
        asm.str_q(0, SP, 160 + 16 * k)

    # Vectorized Jacobian accumulation across all N strikes (2 strikes per iter!)
    asm.movz(26, 0)
    j_loop = f"{fn_label}_jlp"
    j_done = f"{fn_label}_jdn"
    j_tl = f"{fn_label}_jtl"
    j_hk = f"{fn_label}_jhk"
    asm.cbz(20, j_done)
    asm.label(j_loop)
    asm.add_imm(9, 26, 1)
    asm.cmp(9, 20)
    asm.b_cond("hs", j_tl)
    asm.add(9, 23, 26, shift_lsl=3)
    asm.ldr_q(24, 9, 0)      # v24 = K
    asm.add(9, 24, 26, shift_lsl=3)
    asm.ldr_q(25, 9, 0)      # v25 = iv_mkt
    asm.add(9, 25, 26, shift_lsl=3)
    asm.ldr_q(26, 9, 0)      # v26 = w
    asm.b(j_hk)
    asm.label(j_tl)
    asm.add(9, 23, 26, shift_lsl=3)
    asm.ld1r_2d(24, 9)
    asm.add(9, 24, 26, shift_lsl=3)
    asm.ld1r_2d(25, 9)
    asm.add(9, 25, 26, shift_lsl=3)
    asm.ldr_d(26, 9, 0)      # lane 1 = 0
    asm.label(j_hk)

    # Precompute y = ln(F/K), fk_pow = (F*K)^{(1-beta)/2}, a_den ONCE per strike pair -> WS_K[30..32]!
    # Eliminates 6 redundant ln(F/K), 6 ln(F*K), and 6 exp calls per strike pair!
    asm.ldr_q(0, SP, 0)      # F
    asm.fdiv_2d(2, 0, 24)    # F / K
    asm.fmul_2d(1, 0, 24)    # F * K
    vmov(asm, 0, 2)
    asm.bl("_ln_4d")         # v0 = y, v1 = ln(F*K)
    asm.str_q(0, WS, WS_K[0])  # save y
    asm.adr(9, "c_kconst")
    asm.ldp_q(16, 17, 9, 16) # 0.5, 1.0
    asm.ldr_q(4, SP, 32)     # beta
    asm.fsub_2d(5, 17, 4)    # omb
    asm.fmul_2d(6, 5, 5)     # omb2
    asm.fmul_2d(7, 0, 0)     # y2
    asm.ldp_q(18, 19, 9, 80) # 1/24, 1/1920
    asm.fmul_2d(8, 6, 18)
    vmov(asm, 10, 17)
    asm.fmla_2d(10, 8, 7)
    asm.fmul_2d(8, 6, 6)
    asm.fmul_2d(8, 8, 19)
    asm.fmul_2d(7, 7, 7)
    asm.fmla_2d(10, 8, 7)
    asm.str_q(10, WS, WS_K[2])  # save a_den
    asm.fmul_2d(0, 16, 5)
    asm.fmul_2d(0, 0, 1)
    asm.bl("_exp_2d")
    asm.str_q(0, WS, WS_K[1])   # save fk_pow

    def _call_sabr_cur(a_reg_val: int | None = None, r_off: int = 56, n_off: int = 64) -> None:
        if a_reg_val is None:
            asm.add_imm(9, SP, 48)
            asm.ld1r_2d(4, 9)
        else:
            vmov(asm, 4, a_reg_val)
        asm.ldp_q(0, 1, WS, WS_K[0])  # y, fk_pow
        asm.ldr_q(2, WS, WS_K[2])     # a_den
        asm.ldr_q(3, SP, 16)          # T
        asm.ldr_q(5, SP, 32)          # beta
        asm.add_imm(9, SP, r_off)
        asm.ld1r_2d(6, 9)
        asm.add_imm(9, SP, n_off)
        asm.ld1r_2d(7, 9)
        asm.bl("_sabr_iv_precomp_2d")

    # res -> v27
    _call_sabr_cur()
    asm.fsub_2d(27, 0, 25)   # v27 = res

    # j0 (alpha +/- da) -> v28
    asm.add_imm(9, SP, 48)
    asm.ld1r_2d(7, 9)
    asm.add_imm(9, SP, 96)
    asm.ld1r_2d(8, 9)
    asm.fadd_2d(3, 7, 8)
    _call_sabr_cur(a_reg_val=3)
    vmov(asm, 28, 0)
    asm.add_imm(9, SP, 48)
    asm.ld1r_2d(7, 9)
    asm.add_imm(9, SP, 96)
    asm.ld1r_2d(8, 9)
    asm.fsub_2d(3, 7, 8)
    _call_sabr_cur(a_reg_val=3)
    asm.fsub_2d(28, 28, 0)
    asm.add_imm(9, SP, 136)
    asm.ld1r_2d(8, 9)
    asm.fmul_2d(28, 28, 8)   # v28 = j0

    # j1 (rho rp/rm) -> v29
    _call_sabr_cur(r_off=104)
    vmov(asm, 29, 0)
    _call_sabr_cur(r_off=112)
    asm.fsub_2d(29, 29, 0)
    asm.add_imm(9, SP, 144)
    asm.ld1r_2d(8, 9)
    asm.fmul_2d(29, 29, 8)   # v29 = j1

    # j2 (nu np/nm) -> v30
    _call_sabr_cur(n_off=120)
    vmov(asm, 30, 0)
    _call_sabr_cur(n_off=128)
    asm.fsub_2d(30, 30, 0)
    asm.add_imm(9, SP, 152)
    asm.ld1r_2d(8, 9)
    asm.fmul_2d(30, 30, 8)   # v30 = j2

    # Accumulate H (h00, h01, h02, h11, h12, h22) and g (g0, g1, g2)
    asm.fmul_2d(0, 26, 28)   # wj0
    asm.fmul_2d(1, 26, 29)   # wj1
    asm.fmul_2d(2, 26, 30)   # wj2
    asm.ldp_q(3, 4, SP, 160)
    asm.ldp_q(5, 6, SP, 192)
    asm.ldp_q(7, 8, SP, 224)
    asm.fmla_2d(3, 0, 28)    # h00
    asm.fmla_2d(4, 0, 29)    # h01
    asm.fmla_2d(5, 0, 30)    # h02
    asm.fmla_2d(6, 1, 29)    # h11
    asm.fmla_2d(7, 1, 30)    # h12
    asm.fmla_2d(8, 2, 30)    # h22
    asm.stp_q(3, 4, SP, 160)
    asm.stp_q(5, 6, SP, 192)
    asm.stp_q(7, 8, SP, 224)

    asm.ldp_q(3, 4, SP, 256)
    asm.ldr_q(5, SP, 288)
    asm.fmla_2d(3, 0, 27)    # g0
    asm.fmla_2d(4, 1, 27)    # g1
    asm.fmla_2d(5, 2, 27)    # g2
    asm.stp_q(3, 4, SP, 256)
    asm.str_q(5, SP, 288)

    asm.add_imm(26, 26, 2)
    asm.cmp(26, 20)
    asm.b_cond("lo", j_loop)
    asm.label(j_done)

    # Horizontal reduce 9 vectors and build 3x4 augmented matrix at [WS + WS_SOLVE_MAT]
    asm.ldp_q(0, 1, SP, 160)  # h00, h01
    asm.ldp_q(2, 3, SP, 192)  # h02, h11
    asm.ldp_q(4, 5, SP, 224)  # h12, h22
    asm.ldp_q(6, 7, SP, 256)  # g0, g1
    asm.ldr_q(8, SP, 288)     # g2
    for r in range(9):
        asm.faddp_d(r, r)

    asm.adr(9, "c_kconst")
    asm.ldr_d(10, 9, 240)     # 1e-12
    asm.ldr_d(11, SP, 80)     # lam

    # Damped diagonals: h00 += lam * max(h00, 1e-12), etc.
    asm.fmax_d(12, 0, 10)
    asm.fmadd_d(0, 11, 12, 0)
    asm.fmax_d(12, 3, 10)
    asm.fmadd_d(3, 11, 12, 3)
    asm.fmax_d(12, 5, 10)
    asm.fmadd_d(5, 11, 12, 5)
    asm.fneg_d(6, 6)
    asm.fneg_d(7, 7)
    asm.fneg_d(8, 8)

    asm.add_imm(9, WS, WS_SOLVE_MAT)
    # Row 0: h00, h01, h02, -g0
    asm.str_d(0, 9, 0)
    asm.str_d(1, 9, 8)
    asm.str_d(2, 9, 16)
    asm.str_d(6, 9, 24)
    # Row 1: h01, h11, h12, -g1
    asm.str_d(1, 9, 32)
    asm.str_d(3, 9, 40)
    asm.str_d(4, 9, 48)
    asm.str_d(7, 9, 56)
    # Row 2: h02, h12, h22, -g2
    asm.str_d(2, 9, 64)
    asm.str_d(4, 9, 72)
    asm.str_d(5, 9, 80)
    asm.str_d(8, 9, 88)

    asm.mov(0, 9)
    asm.add_imm(1, WS, WS_SOLVE_X)
    asm.movz(2, 3)
    asm.bl("_solve_nxn")
    solve_ok = f"{fn_label}_sol_ok"
    asm.cbnz(0, solve_ok)
    # Singular: lam = min(lam * 10, 1e12)
    asm.adr(9, "c_kconst")
    asm.ldr_d(0, SP, 80)
    asm.ldr_d(1, 9, 384)     # 10.0
    asm.ldr_d(2, 9, 416)     # 1e12
    asm.fmul_d(0, 0, 1)
    asm.fmin_d(0, 0, 2)
    asm.str_d(0, SP, 80)
    asm.b(lm_loop)

    asm.label(solve_ok)
    # Candidate params in SP[304, 312, 320]
    asm.adr(9, "c_kconst")
    asm.add_imm(10, WS, WS_SOLVE_X)
    asm.ldr_d(0, SP, 48)
    asm.ldr_d(1, 10, 0)
    asm.fadd_d(0, 0, 1)
    asm.ldr_d(12, 9, 256)    # 1e-6
    asm.ldr_d(13, 9, 336)    # 100.0
    _emit_clamp_d(asm, 0, 12, 13)
    asm.str_d(0, SP, 304)    # na

    asm.ldr_d(0, SP, 56)
    asm.ldr_d(1, 10, 8)
    asm.fadd_d(0, 0, 1)
    asm.ldr_d(12, 9, 352)    # -0.999
    asm.ldr_d(13, 9, 368)    # 0.999
    _emit_clamp_d(asm, 0, 12, 13)
    asm.str_d(0, SP, 312)    # nr

    asm.ldr_d(0, SP, 64)
    asm.ldr_d(1, 10, 16)
    asm.fadd_d(0, 0, 1)
    asm.ldr_d(12, 9, 256)    # 1e-6
    asm.ldr_d(13, 9, 384)    # 10.0
    _emit_clamp_d(asm, 0, 12, 13)
    asm.str_d(0, SP, 320)    # nn

    _emit_sabr_sse("cand", 304, 312, 320)  # d0 = new_sse
    asm.ldr_d(1, SP, 72)     # old sse
    reject_lbl = f"{fn_label}_rej"
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", reject_lbl)

    # Accept step! Check relative step and dsse
    asm.fsub_d(14, 1, 0)     # dsse
    asm.str_d(0, SP, 72)     # sse = new_sse
    asm.adr(9, "c_kconst")
    asm.ldr_d(10, 9, 112)    # 1e-4

    asm.ldr_d(2, SP, 48)     # old alpha
    asm.ldr_d(3, SP, 304)    # na
    asm.fsub_d(4, 3, 2)
    asm.fabs_d(4, 4)
    asm.fmax_d(5, 2, 10)
    asm.fdiv_d(4, 4, 5)      # rel_a
    asm.str_d(3, SP, 48)

    asm.ldr_d(2, SP, 56)     # old rho
    asm.ldr_d(3, SP, 312)    # nr
    asm.fsub_d(5, 3, 2)
    asm.fabs_d(5, 5)         # rel_r
    asm.fmax_d(4, 4, 5)
    asm.str_d(3, SP, 56)

    asm.ldr_d(2, SP, 64)     # old nu
    asm.ldr_d(3, SP, 320)    # nn
    asm.fsub_d(5, 3, 2)
    asm.fabs_d(5, 5)
    asm.fmax_d(6, 2, 10)
    asm.fdiv_d(5, 5, 6)
    asm.fmax_d(4, 4, 5)      # rel_step
    asm.str_d(3, SP, 64)

    # lam = max(lam / 3.0, 1e-12)
    asm.ldr_d(0, SP, 80)
    asm.ldr_d(1, 9, 432)     # 3.0
    asm.ldr_d(2, 9, 240)     # 1e-12
    asm.fdiv_d(0, 0, 1)
    asm.fmax_d(0, 0, 2)
    asm.str_d(0, SP, 80)

    asm.ldr_d(1, 9, 496)     # 1e-8
    asm.fcmp_d(4, 1)
    asm.b_cond("lt", lm_done)
    asm.ldr_d(1, 9, 192)     # 1e-14
    asm.ldr_d(2, SP, 72)     # new sse
    asm.fmul_d(1, 1, 2)      # 1e-14 * sse
    asm.fcmp_d(14, 1)
    asm.b_cond("lt", lm_done)
    asm.b(lm_loop)

    asm.label(reject_lbl)
    asm.adr(9, "c_kconst")
    asm.ldr_d(0, SP, 80)
    asm.ldr_d(1, 9, 448)     # 5.0
    asm.ldr_d(2, 9, 416)     # 1e12
    asm.fmul_d(0, 0, 1)
    asm.fmin_d(0, 0, 2)
    asm.str_d(0, SP, 80)
    asm.b(lm_loop)

    asm.label(lm_done)
    # Build 8-double params struct at [WS + WS_SABR_PBUF] for _eval_sabr_smile:
    # [F, T, r, alpha_fit, beta, rho_fit, nu_fit, dk_fd]
    asm.add_imm(9, WS, WS_SABR_PBUF)
    asm.ldr_d(0, 19, 0)      # F
    asm.ldr_d(1, 19, 8)      # T
    asm.ldr_d(2, 19, 16)     # r
    asm.ldr_d(3, SP, 48)     # alpha_fit
    asm.ldr_d(4, 19, 24)     # beta
    asm.ldr_d(5, SP, 56)     # rho_fit
    asm.ldr_d(6, SP, 64)     # nu_fit
    asm.ldr_d(7, 19, 56)     # dk_fd
    asm.str_d(0, 9, 0)
    asm.str_d(1, 9, 8)
    asm.str_d(2, 9, 16)
    asm.str_d(3, 9, 24)
    asm.str_d(4, 9, 32)
    asm.str_d(5, 9, 40)
    asm.str_d(6, 9, 48)
    asm.str_d(7, 9, 56)

    asm.mov(0, 23)           # K_ptr
    asm.mov(1, 20)           # n
    asm.mov(2, 9)            # params_ptr
    asm.add_imm(3, 22, 64)   # out_smile4
    asm.bl("_eval_sabr_smile")  # x0 = n_arb
    asm.mov(11, 0)           # save n_arb

    # Compute final weighted RMSE & max_abs_err
    asm.adr(9, "c_kconst")
    asm.ldr_d(0, 9, 0)       # sum_w = 0
    asm.ldr_d(1, 9, 0)       # w_sse = 0
    asm.ldr_d(2, 9, 0)       # max_err = 0
    asm.movz(10, 0)
    asm.add_imm(12, 22, 64)  # out_smile4
    fin_lp = f"{fn_label}_fin_lp"
    fin_dn = f"{fn_label}_fin_dn"
    asm.label(fin_lp)
    asm.cmp(10, 20)
    asm.b_cond("hs", fin_dn)
    asm.add(13, 12, 10, shift_lsl=5)
    asm.ldr_d(3, 13, 0)      # sig_fit
    asm.ldr_d_reg_lsl3(4, 24, 10)  # iv_mkt
    asm.ldr_d_reg_lsl3(5, 25, 10)  # w
    asm.fsub_d(3, 3, 4)
    asm.fabs_d(3, 3)
    asm.fmax_d(2, 2, 3)
    asm.fmul_d(3, 3, 3)
    asm.fmadd_d(1, 5, 3, 1)
    asm.fadd_d(0, 0, 5)
    asm.add_imm(10, 10, 1)
    asm.b(fin_lp)
    asm.label(fin_dn)

    asm.ldr_d(6, 9, 32)      # 1.0
    asm.fcmp_d_zero(0)
    sw_ok = f"{fn_label}_swok"
    asm.b_cond("gt", sw_ok)
    asm.fmov_d(0, 6)
    asm.label(sw_ok)
    asm.fdiv_d(1, 1, 0)
    asm.fsqrt_d(1, 1)        # rmse

    # Write summary8: [alpha, rho, nu, rmse, max_err, iters, n_arb, 0.0]
    asm.ldr_d(3, SP, 48)
    asm.ldr_d(4, SP, 56)
    asm.ldr_d(5, SP, 64)
    asm.ldr(10, SP, 88)
    asm.ucvtf_d_x(6, 10)     # iters
    asm.ucvtf_d_x(7, 11)     # n_arb
    asm.ldr_d(8, 9, 0)       # status 0.0
    asm.str_d(3, 22, 0)
    asm.str_d(4, 22, 8)
    asm.str_d(5, 22, 16)
    asm.str_d(1, 22, 24)
    asm.str_d(2, 22, 32)
    asm.str_d(6, 22, 40)
    asm.str_d(7, 22, 48)
    asm.str_d(8, 22, 56)

    asm.mov(0, 11)           # return n_arb
    asm.add_imm(SP, SP, 352)
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_heston_stage_a_4node(asm: Arm64Asm, fn_label: str = "_heston_stage_a_4node") -> None:
    """4-node (2x .2d) interleaved Albrecher et al. (2007) 'Little Trap' 64-pt CF engine!

    Processes 4 quadrature nodes simultaneously in flight across all 16 iterations (j=0,4..60),
    hoisting all 8 Heston parameter vectors in v24..v31 (ZERO spills across _exp_4d/_sincos_4d/
    _ln_4d/_atan2_4d calls!) and streaming 256-bit pairs via LDP/STP Q.

    Input:  d0=T, d1=v0, d2=kappa, d3=theta, d4=sigma_v, d5=rho,
            x0=phi_re_ptr (512B), x1=phi_im_ptr (512B)
    Output: d0=v_bar (expected average variance for BS control variate)
    Preserves x19-x28, FP, LR.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.sub_imm(SP, SP, 64)  # [0..63] saves T, v0, kappa, theta, sigma_v, rho, v_bar

    asm.mov(19, 0)           # phi_re_ptr
    asm.mov(20, 1)           # phi_im_ptr
    asm.stp_d(0, 1, SP, 0)   # T, v0
    asm.stp_d(2, 3, SP, 16)  # kappa, theta
    asm.stp_d(4, 5, SP, 32)  # sigma_v, rho

    # Compute v_bar = theta + (v0 - theta) * (1 - exp(-kappa*T)) / (kappa*T)
    asm.fmul_d(6, 2, 0)      # kt = kappa * T
    asm.adr(9, "c_kconst")
    asm.ldr_d(7, 9, 256)     # 1e-6
    asm.fcmp_d(6, 7)
    kt_reg = f"{fn_label}_kt_reg"
    kt_done = f"{fn_label}_kt_dn"
    asm.b_cond("ge", kt_reg)
    # Taylor: 1 - 0.5*kt + kt^2/6
    asm.ldr_d(8, 9, 32)      # 1.0
    asm.ldr_d(10, 9, 16)     # 0.5
    asm.ldr_d(11, 9, 160)    # 1/6
    asm.fmsub_d(8, 10, 6, 8)
    asm.fmul_d(12, 6, 6)
    asm.fmadd_d(8, 11, 12, 8)
    asm.b(kt_done)
    asm.label(kt_reg)
    asm.fneg_d(0, 6)
    asm.dup_2d_elem0(0, 0)
    asm.str_d(6, SP, 48)
    asm.bl("_exp_2d")        # d0 = exp(-kt)
    asm.ldr_d(6, SP, 48)
    asm.adr(9, "c_kconst")
    asm.ldr_d(8, 9, 32)      # 1.0
    asm.fsub_d(8, 8, 0)
    asm.fdiv_d(8, 8, 6)      # (1 - exp(-kt)) / kt
    asm.label(kt_done)

    asm.ldp_d(0, 1, SP, 0)   # T, v0
    asm.ldp_d(2, 3, SP, 16)  # kappa, theta
    asm.ldp_d(4, 5, SP, 32)  # sigma_v, rho
    asm.fsub_d(7, 1, 3)      # v0 - theta
    asm.fmadd_d(7, 7, 8, 3)  # v_bar
    asm.adr(9, "c_kconst")
    asm.ldr_d(10, 9, 240)    # 1e-12
    asm.fmax_d(7, 7, 10)
    asm.str_d(7, SP, 48)     # save v_bar

    # Hoist all 8 constant parameter vectors in v24..v31 (preserved across ALL math calls!)
    # v24 = vbr = kappa - 0.5*rho*sigma_v
    # v25 = vT
    # v26 = vv0
    # v27 = vsv2 = sigma_v^2
    # v28 = vinv_sv2 = 1 / sigma_v^2
    # v29 = va_sv2 = kappa * theta / sigma_v^2
    # v30 = vnrs = -rho * sigma_v
    # v31 = vnhvt = -0.5 * v_bar * T
    asm.ldr_d(10, 9, 16)     # 0.5
    asm.ldr_d(11, 9, 32)     # 1.0
    asm.fmul_d(12, 5, 4)     # rho * sigma_v
    asm.fneg_d(13, 12)       # -rho * sigma_v
    asm.fmsub_d(14, 10, 12, 2)  # br = kappa - 0.5*rho*sigma_v
    asm.fmul_d(15, 4, 4)     # sv2
    asm.fdiv_d(16, 11, 15)   # inv_sv2
    asm.fmul_d(17, 2, 3)     # kappa * theta
    asm.fmul_d(17, 17, 16)   # a_sv2
    asm.fmul_d(18, 10, 7)    # 0.5 * v_bar
    asm.fmul_d(18, 18, 0)    # 0.5 * v_bar * T
    asm.fneg_d(18, 18)       # -0.5 * v_bar * T

    asm.dup_2d_elem0(24, 14)
    asm.dup_2d_elem0(25, 0)
    asm.dup_2d_elem0(26, 1)
    asm.dup_2d_elem0(27, 15)
    asm.dup_2d_elem0(28, 16)
    asm.dup_2d_elem0(29, 17)
    asm.dup_2d_elem0(30, 13)
    asm.dup_2d_elem0(31, 18)

    # Set up table pointers in callee-saved x21..x23
    asm.adr(21, "c_quad_u")
    asm.adr(22, "c_quad_u2p")
    asm.adr(23, "c_quad_w")
    asm.movz(24, QUAD_N // 4)      # 40 iterations x 4 nodes = 160 nodes!

    lp = f"{fn_label}_lp"
    asm.label(lp)
    # Load 4 nodes u0, u1 and u2p0, u2p1 via 256-bit LDP Q!
    asm.ldp_q_post(0, 1, 21, 32)   # u0, u1
    asm.ldp_q_post(2, 3, 22, 32)   # u2p0, u2p1
    asm.stp_q(2, 3, WS, WS_K[0])   # save u2p0, u2p1 for BS control variate at end

    # bi = vnrs * u (v4, v5)
    asm.fmul_2d(4, 30, 0)          # bi0
    asm.fmul_2d(5, 30, 1)          # bi1
    asm.stp_q(4, 5, WS, WS_K[2])   # save bi0, bi1

    # qr = br^2 + sv2*u2p - bi^2; qi = 2*br*bi
    asm.fmul_2d(6, 24, 24)         # br^2
    asm.fadd_2d(7, 24, 24)         # 2*br
    vmov(asm, 8, 6)
    vmov(asm, 9, 6)
    asm.fmla_2d(8, 27, 2)          # br^2 + sv2*u2p0
    asm.fmla_2d(9, 27, 3)          # br^2 + sv2*u2p1
    asm.fmls_2d(8, 4, 4)           # qr0
    asm.fmls_2d(9, 5, 5)           # qr1
    asm.fmul_2d(10, 7, 4)          # qi0
    asm.fmul_2d(11, 7, 5)          # qi1

    # Branchless full-precision complex principal sqrt(qr + i*qi) for BOTH pairs (4 nodes)!
    asm.fmul_2d(12, 8, 8)
    asm.fmul_2d(13, 9, 9)
    asm.fmla_2d(12, 10, 10)
    asm.fmla_2d(13, 11, 11)
    asm.fsqrt_2d(12, 12)           # rq0
    asm.fsqrt_2d(13, 13)           # rq1

    asm.adr(9, "c_kconst")
    asm.ldp_q(16, 17, 9, 0)        # 0.0, 0.5
    asm.ldp_q(18, 19, 9, 32)       # 1.0, 2.0
    asm.ldr_q(20, 9, 224)          # sign_bit

    # Branch qr >= 0: dr_p = sqrt(max(0, 0.5*(rq + qr))), di_p = qi / (2 * safe(dr_p))
    asm.fadd_2d(0, 12, 8)
    asm.fadd_2d(1, 13, 9)
    asm.fmul_2d(0, 0, 17)
    asm.fmul_2d(1, 1, 17)
    asm.fmax_2d(0, 0, 16)
    asm.fmax_2d(1, 1, 16)
    asm.fsqrt_2d(0, 0)             # dr_p0
    asm.fsqrt_2d(1, 1)             # dr_p1

    asm.fcmeq_2d_zero(2, 0)
    asm.fcmeq_2d_zero(3, 1)
    asm.bsl_v16b(2, 18, 0)
    asm.bsl_v16b(3, 18, 1)
    asm.fmul_2d(2, 2, 19)
    asm.fmul_2d(3, 3, 19)
    asm.fdiv_2d(2, 10, 2)          # di_p0
    asm.fdiv_2d(3, 11, 3)          # di_p1

    # Branch qr < 0: ad = sqrt(max(0, 0.5*(rq - qr))), di_n = copysign(ad, qi), dr_n = |qi| / (2*safe(ad))
    asm.fsub_2d(4, 12, 8)
    asm.fsub_2d(5, 13, 9)
    asm.fmul_2d(4, 4, 17)
    asm.fmul_2d(5, 5, 17)
    asm.fmax_2d(4, 4, 16)
    asm.fmax_2d(5, 5, 16)
    asm.fsqrt_2d(4, 4)             # ad0
    asm.fsqrt_2d(5, 5)             # ad1

    asm.and_v16b(6, 10, 20)        # sign(qi0)
    asm.and_v16b(7, 11, 20)        # sign(qi1)
    asm.orr_v16b(6, 4, 6)          # di_n0
    asm.orr_v16b(7, 5, 7)          # di_n1

    asm.fcmeq_2d_zero(14, 4)
    asm.fcmeq_2d_zero(15, 5)
    asm.bsl_v16b(14, 18, 4)
    asm.bsl_v16b(15, 18, 5)
    asm.fmul_2d(14, 14, 19)
    asm.fmul_2d(15, 15, 19)
    asm.fabs_2d(10, 10)
    asm.fabs_2d(11, 11)
    asm.fdiv_2d(10, 10, 14)        # dr_n0
    asm.fdiv_2d(11, 11, 15)        # dr_n1

    # Select dr, di via m_pos = (qr >= 0)
    asm.fcmge_2d(12, 8, 16)        # m_pos0
    asm.fcmge_2d(13, 9, 16)        # m_pos1
    vmov(asm, 14, 12)
    vmov(asm, 15, 13)
    asm.bsl_v16b(12, 0, 10)        # dr0
    asm.bsl_v16b(13, 1, 11)        # dr1
    asm.bsl_v16b(14, 2, 6)         # di0
    asm.bsl_v16b(15, 3, 7)         # di1
    asm.stp_q(12, 13, WS, WS_K[4]) # save dr0, dr1
    asm.stp_q(14, 15, WS, WS_K[6]) # save di0, di1

    # bmd = b - d, bpd = b + d, g = bmd / bpd (all 4 nodes!)
    asm.ldp_q(4, 5, WS, WS_K[2])   # bi0, bi1
    asm.fsub_2d(0, 24, 12)         # bmd_r0
    asm.fsub_2d(1, 24, 13)         # bmd_r1
    asm.fsub_2d(2, 4, 14)          # bmd_i0
    asm.fsub_2d(3, 5, 15)          # bmd_i1
    asm.stp_q(0, 1, WS, WS_K[8])   # save bmd_r0, bmd_r1
    asm.stp_q(2, 3, WS, WS_K[10])  # save bmd_i0, bmd_i1

    asm.fadd_2d(6, 24, 12)         # bpd_r0
    asm.fadd_2d(7, 24, 13)         # bpd_r1
    asm.fadd_2d(8, 4, 14)          # bpd_i0
    asm.fadd_2d(9, 5, 15)          # bpd_i1

    asm.fmul_2d(10, 6, 6)
    asm.fmul_2d(11, 7, 7)
    asm.fmla_2d(10, 8, 8)          # bpd_n2_0
    asm.fmla_2d(11, 9, 9)          # bpd_n2_1

    asm.fmul_2d(12, 0, 6)
    asm.fmul_2d(13, 1, 7)
    asm.fmla_2d(12, 2, 8)
    asm.fmla_2d(13, 3, 9)
    asm.fdiv_2d(12, 12, 10)        # gr0
    asm.fdiv_2d(13, 13, 11)        # gr1

    asm.fmul_2d(14, 2, 6)
    asm.fmul_2d(15, 3, 7)
    asm.fmls_2d(14, 0, 8)
    asm.fmls_2d(15, 1, 9)
    asm.fdiv_2d(14, 14, 10)        # gi0
    asm.fdiv_2d(15, 15, 11)        # gi1
    asm.stp_q(12, 13, WS, WS_K[12]) # gr0, gr1
    asm.stp_q(14, 15, WS, WS_K[14]) # gi0, gi1

    # E = exp(-d * T) via ONE _exp_4d(-dr*T) + ONE _sincos_4d(-di*T)!
    asm.ldp_q(0, 1, WS, WS_K[4])   # dr0, dr1
    asm.fneg_2d(2, 25)             # -T
    asm.fmul_2d(0, 0, 2)           # -dr0*T
    asm.fmul_2d(1, 1, 2)           # -dr1*T
    asm.bl("_exp_4d")              # v0=ed0, v1=ed1
    asm.stp_q(0, 1, WS, WS_K[4])   # reuse slot 4,5 for ed0, ed1

    asm.ldp_q(0, 1, WS, WS_K[6])   # di0, di1
    asm.fneg_2d(2, 25)             # -T
    asm.fmul_2d(0, 0, 2)           # -di0*T
    asm.fmul_2d(1, 1, 2)           # -di1*T
    asm.bl("_sincos_4d")           # v0=es0, v1=ec0, v2=es1, v3=ec1

    asm.ldp_q(4, 5, WS, WS_K[4])   # ed0, ed1
    asm.fmul_2d(6, 4, 1)           # er0 = ed0 * ec0
    asm.fmul_2d(7, 5, 3)           # er1 = ed1 * ec1
    asm.fmul_2d(8, 4, 0)           # ei0 = ed0 * es0
    asm.fmul_2d(9, 5, 2)           # ei1 = ed1 * es1
    asm.stp_q(6, 7, WS, WS_K[4])   # er0, er1
    asm.stp_q(8, 9, WS, WS_K[6])   # ei0, ei1

    # gE = g * E; num = 1 - gE; den = 1 - g; w = num / den
    asm.ldp_q(10, 11, WS, WS_K[12]) # gr0, gr1
    asm.ldp_q(12, 13, WS, WS_K[14]) # gi0, gi1
    asm.adr(9, "c_kconst")
    asm.ldr_q(18, 9, 32)           # 1.0

    asm.fmul_2d(0, 10, 6)
    asm.fmul_2d(1, 11, 7)
    asm.fmls_2d(0, 12, 8)          # gEr0
    asm.fmls_2d(1, 13, 9)          # gEr1
    asm.fmul_2d(2, 10, 8)
    asm.fmul_2d(3, 11, 9)
    asm.fmla_2d(2, 12, 6)          # gEi0
    asm.fmla_2d(3, 13, 7)          # gEi1

    asm.fsub_2d(0, 18, 0)          # num_r0 = 1 - gEr0
    asm.fsub_2d(1, 18, 1)          # num_r1
    asm.fneg_2d(2, 2)              # num_i0 = -gEi0
    asm.fneg_2d(3, 3)              # num_i1
    asm.stp_q(0, 1, WS, WS_K[16])  # save num_r0, num_r1
    asm.stp_q(2, 3, WS, WS_K[18])  # save num_i0, num_i1

    asm.fsub_2d(4, 18, 10)         # den_r0 = 1 - gr0
    asm.fsub_2d(5, 18, 11)         # den_r1
    asm.fneg_2d(6, 12)             # den_i0 = -gi0
    asm.fneg_2d(7, 13)             # den_i1

    asm.fmul_2d(8, 4, 4)
    asm.fmul_2d(9, 5, 5)
    asm.fmla_2d(8, 6, 6)           # den_n2_0
    asm.fmla_2d(9, 7, 7)           # den_n2_1

    asm.fmul_2d(10, 0, 4)
    asm.fmul_2d(11, 1, 5)
    asm.fmla_2d(10, 2, 6)
    asm.fmla_2d(11, 3, 7)
    asm.fdiv_2d(10, 10, 8)         # wr0
    asm.fdiv_2d(11, 11, 9)         # wr1

    asm.fmul_2d(12, 2, 4)
    asm.fmul_2d(13, 3, 5)
    asm.fmls_2d(12, 0, 6)
    asm.fmls_2d(13, 1, 7)
    asm.fdiv_2d(12, 12, 8)         # wi0
    asm.fdiv_2d(13, 13, 9)         # wi1
    asm.stp_q(10, 11, WS, WS_K[20]) # wr0, wr1
    asm.stp_q(12, 13, WS, WS_K[22]) # wi0, wi1

    # ln(w) = 0.5*ln(wr^2+wi^2) + i*atan2(wi, wr) via ONE _ln_4d + ONE _atan2_4d!
    asm.fmul_2d(0, 10, 10)
    asm.fmul_2d(1, 11, 11)
    asm.fmla_2d(0, 12, 12)
    asm.fmla_2d(1, 13, 13)
    asm.bl("_ln_4d")               # v0=ln(|w0|^2), v1=ln(|w1|^2)
    asm.adr(9, "c_kconst")
    asm.ldr_q(17, 9, 16)           # 0.5
    asm.fmul_2d(0, 0, 17)          # lnw_r0
    asm.fmul_2d(1, 1, 17)          # lnw_r1
    asm.stp_q(0, 1, WS, WS_K[24])  # save lnw_r0, lnw_r1

    asm.ldp_q(4, 5, WS, WS_K[20])  # wr0, wr1
    asm.ldp_q(6, 7, WS, WS_K[22])  # wi0, wi1
    vmov(asm, 0, 6)                # y0 = wi0
    vmov(asm, 1, 4)                # x0 = wr0
    vmov(asm, 2, 7)                # y1 = wi1
    vmov(asm, 3, 5)                # x1 = wr1
    asm.bl("_atan2_4d")            # v0=lnw_i0, v1=lnw_i1
    asm.stp_q(0, 1, WS, WS_K[26])  # save lnw_i0, lnw_i1

    # Compute D = inv_sv2 * bmd * (1 - E) / num, C = a_sv2 * (bmd*T - 2*lnw), Z = C + D*v0
    asm.adr(9, "c_kconst")
    asm.ldp_q(18, 19, 9, 32)       # 1.0, 2.0
    asm.ldp_q(0, 1, WS, WS_K[4])   # er0, er1
    asm.ldp_q(2, 3, WS, WS_K[6])   # ei0, ei1
    asm.fsub_2d(0, 18, 0)          # oer0 = 1 - er0
    asm.fsub_2d(1, 18, 1)          # oer1
    asm.fneg_2d(2, 2)              # oei0 = -ei0
    asm.fneg_2d(3, 3)              # oei1

    asm.ldp_q(4, 5, WS, WS_K[16])  # num_r0, num_r1
    asm.ldp_q(6, 7, WS, WS_K[18])  # num_i0, num_i1
    asm.fmul_2d(8, 4, 4)
    asm.fmul_2d(9, 5, 5)
    asm.fmla_2d(8, 6, 6)           # num_n2_0
    asm.fmla_2d(9, 7, 7)           # num_n2_1

    asm.fmul_2d(10, 0, 4)
    asm.fmul_2d(11, 1, 5)
    asm.fmla_2d(10, 2, 6)
    asm.fmla_2d(11, 3, 7)
    asm.fdiv_2d(10, 10, 8)         # q1_r0
    asm.fdiv_2d(11, 11, 9)         # q1_r1

    asm.fmul_2d(12, 2, 4)
    asm.fmul_2d(13, 3, 5)
    asm.fmls_2d(12, 0, 6)
    asm.fmls_2d(13, 1, 7)
    asm.fdiv_2d(12, 12, 8)         # q1_i0
    asm.fdiv_2d(13, 13, 9)         # q1_i1

    asm.ldp_q(0, 1, WS, WS_K[8])   # bmd_r0, bmd_r1
    asm.ldp_q(2, 3, WS, WS_K[10])  # bmd_i0, bmd_i1

    # D = inv_sv2 * (bmd * q1)
    asm.fmul_2d(4, 0, 10)
    asm.fmul_2d(5, 1, 11)
    asm.fmls_2d(4, 2, 12)
    asm.fmls_2d(5, 3, 13)
    asm.fmul_2d(4, 4, 28)          # Dr0
    asm.fmul_2d(5, 5, 28)          # Dr1

    asm.fmul_2d(6, 0, 12)
    asm.fmul_2d(7, 1, 13)
    asm.fmla_2d(6, 2, 10)
    asm.fmla_2d(7, 3, 11)
    asm.fmul_2d(6, 6, 28)          # Di0
    asm.fmul_2d(7, 7, 28)          # Di1

    # C = a_sv2 * (bmd*T - 2*lnw)
    asm.ldp_q(8, 9, WS, WS_K[24])   # lnw_r0, lnw_r1
    asm.ldp_q(10, 11, WS, WS_K[26]) # lnw_i0, lnw_i1
    asm.fmul_2d(0, 0, 25)
    asm.fmul_2d(1, 1, 25)
    asm.fmul_2d(2, 2, 25)
    asm.fmul_2d(3, 3, 25)
    asm.fmls_2d(0, 19, 8)
    asm.fmls_2d(1, 19, 9)
    asm.fmls_2d(2, 19, 10)
    asm.fmls_2d(3, 19, 11)
    asm.fmul_2d(0, 0, 29)          # Cr0
    asm.fmul_2d(1, 1, 29)          # Cr1
    asm.fmul_2d(2, 2, 29)          # Ci0
    asm.fmul_2d(3, 3, 29)          # Ci1

    # Z = C + D * v0
    asm.fmla_2d(0, 4, 26)          # zr0
    asm.fmla_2d(1, 5, 26)          # zr1
    asm.fmla_2d(2, 6, 26)          # zi0
    asm.fmla_2d(3, 7, 26)          # zi1
    asm.stp_q(2, 3, WS, WS_K[16])  # save zi0, zi1

    # exp(zr) via _exp_4d, sincos(zi) via _sincos_4d, phi_bs = exp(-0.5*v_bar*T*u2p) via _exp_4d!
    asm.bl("_exp_4d")              # v0=ez0, v1=ez1
    asm.stp_q(0, 1, WS, WS_K[18])  # save ez0, ez1

    asm.ldp_q(0, 1, WS, WS_K[0])   # u2p0, u2p1
    asm.fmul_2d(0, 0, 31)
    asm.fmul_2d(1, 1, 31)
    asm.bl("_exp_4d")              # v0=pbs0, v1=pbs1
    asm.stp_q(0, 1, WS, WS_K[20])  # save pbs0, pbs1

    asm.ldp_q(0, 1, WS, WS_K[16])  # zi0, zi1
    asm.bl("_sincos_4d")           # v0=zs0, v1=zc0, v2=zs1, v3=zc1

    asm.ldp_q(4, 5, WS, WS_K[18])  # ez0, ez1
    asm.ldp_q(6, 7, WS, WS_K[20])  # pbs0, pbs1
    asm.ldp_q_post(8, 9, 23, 32)   # wj0, wj1

    asm.fmul_2d(10, 4, 1)          # phr0 = ez0 * zc0
    asm.fmul_2d(11, 5, 3)          # phr1 = ez1 * zc1
    asm.fsub_2d(10, 10, 6)         # phr0 - pbs0
    asm.fsub_2d(11, 11, 7)         # phr1 - pbs1
    asm.fmul_2d(10, 8, 10)         # phi_re0
    asm.fmul_2d(11, 9, 11)         # phi_re1

    asm.fmul_2d(12, 4, 0)          # phi0 = ez0 * zs0
    asm.fmul_2d(13, 5, 2)          # phi1 = ez1 * zs1
    asm.fmul_2d(12, 8, 12)         # phi_im0
    asm.fmul_2d(13, 9, 13)         # phi_im1

    # 256-bit paired store to L1 phi_re & phi_im!
    asm.stp_q_post(10, 11, 19, 32)
    asm.stp_q_post(12, 13, 20, 32)

    asm.subs_imm(24, 24, 1)
    asm.b_cond("ne", lp)

    asm.ldr_d(0, SP, 48)           # return d0 = v_bar
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_heston_eval_strikes_4x(asm: Arm64Asm, fn_label: str = "_heston_eval_strikes_4x") -> None:
    """4-strike blocked, 8-accumulator LDP-Q streaming contraction + 4-wide Black-76 control variate!

    Saturates ALL 4 Apple Silicon FP64 FMA pipes during the 64-node inner loop by keeping
    8 independent FP64 NEON accumulators (v0..v7) in flight across 4 strikes simultaneously,
    cutting L1 loads of phi_re/phi_im by 4x!

    Input:  x0=phi_re_ptr, x1=phi_im_ptr, x2=prices_out_ptr, d0=v_bar
            (reads market/strike/trig pointers from [WS + HCTX_*])
    Preserves x19-x28, FP, LR.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)
    asm.stp_pre(27, 28, SP, -16)
    asm.sub_imm(SP, SP, 128)       # [0]=sum01, [16]=sum23, [32]=d1_01, [48]=d1_23, [64]=d2_01, [80]=d2_23, [96]=E1_01, [112]=E1_23

    asm.mov(19, 0)                 # phi_re_ptr
    asm.mov(20, 1)                 # phi_im_ptr
    asm.mov(21, 2)                 # prices_out_ptr
    asm.ldr(22, WS, HCTX_N_K)      # n_k
    asm.movz(23, 0)                # m = 0

    # Hoist Black-76 CV scalars in v24..v28 (preserved across _norm_cdf_4d!)
    # v24 = vF, v25 = vdf, v26 = vs_sqrtT, v27 = vhalf_s2, v28 = vinv_s
    asm.ldr_d(1, WS, HCTX_T)
    asm.fmul_d(2, 0, 1)            # v_bar * T
    asm.fsqrt_d(2, 2)              # s_sqrtT
    asm.adr(9, "c_kconst")
    asm.ldr_d(3, 9, 16)            # 0.5
    asm.ldr_d(4, 9, 32)            # 1.0
    asm.fmul_d(5, 2, 2)
    asm.fmul_d(5, 5, 3)            # half_s2 = 0.5 * s^2
    asm.fdiv_d(6, 4, 2)            # inv_s = 1 / s_sqrtT

    asm.add_imm(9, WS, HCTX_F)
    asm.ld1r_2d(24, 9)             # v24 = F
    asm.add_imm(9, WS, HCTX_DF)
    asm.ld1r_2d(25, 9)             # v25 = df
    asm.dup_2d_elem0(26, 2)        # v26 = s_sqrtT
    asm.dup_2d_elem0(27, 5)        # v27 = half_s2
    asm.dup_2d_elem0(28, 6)        # v28 = inv_s

    asm.ldr(24, WS, HCTX_T_COS)    # T_cos base
    asm.ldr(25, WS, HCTX_T_SIN)    # T_sin base

    # ---------- Main 4-strike blocked loop (m + 3 < n_k, single-branch bottom test) ----------
    lp4 = f"{fn_label}_lp4"
    tail_check = f"{fn_label}_tail_chk"
    asm.cmp_imm(22, 4)
    asm.b_cond("lo", tail_check)
    asm.label(lp4)

    # Zero 8 independent FP64 NEON accumulators (v0..v7) via zero-latency movi.2d #0:
    # (v0,v1) = strike m+0, (v2,v3) = strike m+1, (v4,v5) = strike m+2, (v6,v7) = strike m+3
    for r in range(8):
        asm.movi_2d_zero(r)

    # Each strike row in T_cos/T_sin is QUAD_N*8 = 1280 bytes = (m << 10) + (m << 8).
    # Use 8 auto-incrementing row pointers (x11..x17, x26) + phi_re(x9), phi_im(x10), cnt(x27)!
    asm.mov(9, 19)                 # phi_re cur
    asm.mov(10, 20)                # phi_im cur
    asm.lsl_imm(26, 23, 10)        # m * 1024
    asm.add(26, 26, 23, shift_lsl=8)  # m * 1280
    asm.add(11, 24, 26)            # tc0 (m+0)
    asm.add_imm(12, 11, QUAD_N * 8)  # tc1 (m+1)
    asm.add_imm(13, 12, QUAD_N * 8)  # tc2 (m+2)
    asm.add_imm(14, 13, QUAD_N * 8)  # tc3 (m+3)
    asm.add(15, 25, 26)            # ts0 (m+0)
    asm.add_imm(16, 15, QUAD_N * 8)  # ts1 (m+1)
    asm.add_imm(17, 16, QUAD_N * 8)  # ts2 (m+2)
    asm.add_imm(26, 17, QUAD_N * 8)  # ts3 (m+3)
    asm.movz(27, QUAD_N // 4)      # 40 iters x 4 nodes = 160 nodes

    dot4 = f"{fn_label}_dot4"
    asm.label(dot4)
    # Stream 4 phi_re & 4 phi_im via 256-bit LDP Q!
    asm.ldp_q_post(8, 9, 9, 32)    # pr0, pr1
    asm.ldp_q_post(10, 11, 10, 32) # pi0, pi1

    # Phase 1: All 8 cosine FMLA ops across strikes m+0..m+3 (zero RAW stall!)
    asm.ldp_q_post(12, 13, 11, 32) # tc0
    asm.ldp_q_post(14, 15, 12, 32) # tc1
    asm.ldp_q_post(16, 17, 13, 32) # tc2
    asm.ldp_q_post(18, 19, 14, 32) # tc3
    asm.fmla_2d(0, 8, 12)
    asm.fmla_2d(1, 9, 13)
    asm.fmla_2d(2, 8, 14)
    asm.fmla_2d(3, 9, 15)
    asm.fmla_2d(4, 8, 16)
    asm.fmla_2d(5, 9, 17)
    asm.fmla_2d(6, 8, 18)
    asm.fmla_2d(7, 9, 19)

    # Phase 2: All 8 sine FMLS ops across strikes m+0..m+3 (full 8-op separation from Phase 1!)
    asm.ldp_q_post(12, 13, 15, 32) # ts0
    asm.ldp_q_post(14, 15, 16, 32) # ts1
    asm.ldp_q_post(16, 17, 17, 32) # ts2
    asm.ldp_q_post(18, 19, 26, 32) # ts3
    asm.fmls_2d(0, 10, 12)
    asm.fmls_2d(1, 11, 13)
    asm.fmls_2d(2, 10, 14)
    asm.fmls_2d(3, 11, 15)
    asm.fmls_2d(4, 10, 16)
    asm.fmls_2d(5, 11, 17)
    asm.fmls_2d(6, 10, 18)
    asm.fmls_2d(7, 11, 19)

    asm.subs_imm(27, 27, 1)
    asm.b_cond("ne", dot4)

    # Pairwise horizontal reduction of all 4 strikes into 2 vectors: v0=sum01, v1=sum23!
    asm.fadd_2d(0, 0, 1)
    asm.fadd_2d(2, 2, 3)
    asm.fadd_2d(4, 4, 5)
    asm.fadd_2d(6, 6, 7)
    asm.faddp_2d(0, 0, 2)          # sum01 = [s0, s1]
    asm.faddp_2d(1, 4, 6)          # sum23 = [s2, s3]
    asm.stp_q(0, 1, SP, 0)

    # 4-Strike Single-Exp Black-76 Control Variate (ONLY ONE _exp_4d + TWO zero-spill _erfcx_88_4d!)
    asm.ldr(9, WS, HCTX_K_LOG)
    asm.add(9, 9, 23, shift_lsl=3)
    asm.ldp_q(0, 1, 9, 0)          # k_log[m..m+1], k_log[m+2..m+3]
    asm.fadd_2d(0, 0, 27)
    asm.fadd_2d(1, 1, 27)
    asm.fmul_2d(0, 0, 28)          # d1_01
    asm.fmul_2d(1, 1, 28)          # d1_23
    asm.fsub_2d(2, 0, 26)          # d2_01
    asm.fsub_2d(3, 1, 26)          # d2_23
    asm.stp_q(0, 1, SP, 32)
    asm.stp_q(2, 3, SP, 64)

    # ONE _exp_4d for ALL 4 strikes!
    asm.adr(9, "c_erfcx88")
    asm.ldr_q(16, 9, 32)           # -0.5
    asm.fmul_2d(0, 0, 0)
    asm.fmul_2d(1, 1, 1)
    asm.fmul_2d(0, 0, 16)
    asm.fmul_2d(1, 1, 16)
    asm.bl("_exp_4d")              # v0=E1_01, v1=E1_23
    asm.stp_q(0, 1, SP, 96)

    # Pair 01: erfcx(|d1_01|/sqrt2, |d2_01|/sqrt2) -> price01 in v29 (preserved across 2nd erfcx!)
    asm.adr(9, "c_erfcx88")
    asm.ldr_q(18, 9, 16)           # INV_SQRT_2
    asm.ldr_q(0, SP, 32)           # d1_01
    asm.ldr_q(1, SP, 64)           # d2_01
    asm.fabs_2d(0, 0)
    asm.fabs_2d(1, 1)
    asm.fmul_2d(0, 0, 18)
    asm.fmul_2d(1, 1, 18)
    asm.bl("_erfcx_88_4d")         # v0=ex1_01, v1=ex2_01

    asm.adr(9, "c_erfcx88")
    asm.ldp_q(16, 17, 9, 48)       # 0.5, 0.0
    asm.ldr(9, WS, HCTX_K_ARR)
    asm.add(9, 9, 23, shift_lsl=3)
    asm.ldr_q(3, 9, 0)             # K01
    asm.ldr_q(4, SP, 32)           # d1_01
    asm.ldr_q(5, SP, 64)           # d2_01
    asm.ldr_q(6, SP, 96)           # E1_01

    asm.fcmgt_2d_zero(8, 4)
    asm.fcmgt_2d_zero(9, 5)
    asm.bsl_v16b(8, 24, 17)
    asm.bsl_v16b(9, 3, 17)
    asm.fsub_2d(8, 8, 9)           # base01
    asm.fcmlt_2d_zero(10, 4)
    asm.fcmlt_2d_zero(11, 5)
    asm.fneg_2d(12, 0)
    asm.fneg_2d(13, 1)
    asm.bsl_v16b(10, 0, 12)
    asm.bsl_v16b(11, 13, 1)
    asm.fadd_2d(10, 10, 11)
    asm.fmul_2d(6, 6, 16)
    asm.fmul_2d(6, 6, 24)
    asm.fmla_2d(8, 6, 10)
    asm.fmul_2d(29, 25, 8)         # c_bs01 in v29 (preserved!)
    asm.ldr(9, WS, HCTX_S_SCALE)
    asm.add(9, 9, 23, shift_lsl=3)
    asm.ldr_q(3, 9, 0)
    asm.ldr_q(4, SP, 0)            # sum01
    asm.fmls_2d(29, 3, 4)          # v29 = price01!

    # Pair 23: erfcx(|d1_23|/sqrt2, |d2_23|/sqrt2) -> price23 in v8
    asm.adr(9, "c_erfcx88")
    asm.ldr_q(18, 9, 16)           # INV_SQRT_2
    asm.ldr_q(0, SP, 48)           # d1_23
    asm.ldr_q(1, SP, 80)           # d2_23
    asm.fabs_2d(0, 0)
    asm.fabs_2d(1, 1)
    asm.fmul_2d(0, 0, 18)
    asm.fmul_2d(1, 1, 18)
    asm.bl("_erfcx_88_4d")         # v0=ex1_23, v1=ex2_23

    asm.adr(9, "c_erfcx88")
    asm.ldp_q(16, 17, 9, 48)       # 0.5, 0.0
    asm.ldr(9, WS, HCTX_K_ARR)
    asm.add(9, 9, 23, shift_lsl=3)
    asm.ldr_q(3, 9, 16)            # K23
    asm.ldr_q(4, SP, 48)           # d1_23
    asm.ldr_q(5, SP, 80)           # d2_23
    asm.ldr_q(6, SP, 112)          # E1_23

    asm.fcmgt_2d_zero(8, 4)
    asm.fcmgt_2d_zero(9, 5)
    asm.bsl_v16b(8, 24, 17)
    asm.bsl_v16b(9, 3, 17)
    asm.fsub_2d(8, 8, 9)           # base23
    asm.fcmlt_2d_zero(10, 4)
    asm.fcmlt_2d_zero(11, 5)
    asm.fneg_2d(12, 0)
    asm.fneg_2d(13, 1)
    asm.bsl_v16b(10, 0, 12)
    asm.bsl_v16b(11, 13, 1)
    asm.fadd_2d(10, 10, 11)
    asm.fmul_2d(6, 6, 16)
    asm.fmul_2d(6, 6, 24)
    asm.fmla_2d(8, 6, 10)
    asm.fmul_2d(8, 25, 8)          # c_bs23
    asm.ldr(9, WS, HCTX_S_SCALE)
    asm.add(9, 9, 23, shift_lsl=3)
    asm.ldr_q(3, 9, 16)
    asm.ldr_q(4, SP, 16)           # sum23
    asm.fmls_2d(8, 3, 4)           # v8 = price23!

    # Store all 4 prices via 256-bit STP Q!
    asm.add(9, 21, 23, shift_lsl=3)
    asm.stp_q(29, 8, 9, 0)

    asm.add_imm(23, 23, 4)
    asm.add_imm(9, 23, 4)
    asm.cmp(9, 22)
    asm.b_cond("ls", lp4)

    # ---------- Remainder loop (0..3 tail strikes, 1 strike at a time) ----------
    asm.label(tail_check)
    done_lbl = f"{fn_label}_done"
    asm.cmp(23, 22)
    asm.b_cond("hs", done_lbl)

    asm.movi_2d_zero(0)
    asm.movi_2d_zero(1)
    asm.mov(9, 19)
    asm.mov(10, 20)
    asm.lsl_imm(26, 23, 10)        # m * 1024
    asm.add(26, 26, 23, shift_lsl=8)  # m * 1280
    asm.add(11, 24, 26)
    asm.add(13, 25, 26)
    asm.movz(15, QUAD_N // 4)      # 40 iters x 4 nodes = 160 nodes
    dot1 = f"{fn_label}_dot1"
    asm.label(dot1)
    asm.ldp_q_post(8, 9, 9, 32)
    asm.ldp_q_post(10, 11, 10, 32)
    asm.ldp_q_post(12, 13, 11, 32)
    asm.ldp_q_post(14, 15, 13, 32)
    asm.fmla_2d(0, 8, 12)
    asm.fmla_2d(1, 9, 13)
    asm.fmls_2d(0, 10, 14)
    asm.fmls_2d(1, 11, 15)
    asm.subs_imm(15, 15, 1)
    asm.b_cond("ne", dot1)

    asm.fadd_2d(0, 0, 1)
    asm.faddp_d(0, 0)
    asm.str_d(0, SP, 0)            # acc

    asm.ldr(9, WS, HCTX_K_LOG)
    asm.add(9, 9, 23, shift_lsl=3)
    asm.ld1r_2d(0, 9)
    asm.fadd_2d(0, 0, 27)
    asm.fmul_2d(0, 0, 28)
    asm.fsub_2d(1, 0, 26)
    asm.bl("_norm_cdf_4d")
    asm.ldr(9, WS, HCTX_K_ARR)
    asm.ldr_d_reg_lsl3(2, 9, 23)   # K[m]
    asm.fmul_d(0, 24, 0)
    asm.fmsub_d(0, 2, 1, 0)
    asm.fmul_d(0, 25, 0)           # c_bs
    asm.ldr(9, WS, HCTX_S_SCALE)
    asm.ldr_d_reg_lsl3(3, 9, 23)
    asm.ldr_d(4, SP, 0)
    asm.fmsub_d(0, 3, 4, 0)
    asm.str_d_reg_lsl3(0, 21, 23)

    asm.add_imm(23, 23, 1)
    asm.b(tail_check)

    asm.label(done_lbl)
    asm.add_imm(SP, SP, 128)
    asm.ldp_post(27, 28, SP, 16)
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_calib_heston_one(asm: Arm64Asm, fn_label: str = "_calib_heston_one") -> None:
    """Mode 3 kernel: damped Levenberg-Marquardt Heston calibration for one initial start.

    Reads HCTX_* and WS_HLM_{P0,PP,PM,J,SUM,POUT,MAXIT} from WS; start5 pointer in x0.
    Preserves x19-x28, FP, LR.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)

    asm.ldr(19, WS, HCTX_N_K)      # n_k
    asm.ldr(20, WS, HCTX_C_MKT)    # C_mkt
    asm.ldr(21, WS, HCTX_W_ARR)    # w_arr

    # Clamp start5 into [WS + WS_HLM_TH]
    asm.adr(9, "c_hlm_lo")
    asm.adr(10, "c_hlm_hi")
    asm.add_imm(11, WS, WS_HLM_TH)
    for d in range(5):
        asm.ldr_d(1, 0, 8 * d)
        asm.ldr_d(2, 9, 8 * d)
        asm.ldr_d(3, 10, 8 * d)
        _emit_clamp_d(asm, 1, 2, 3)
        asm.str_d(1, 11, 8 * d)

    def _eval_heston_from(th_off: int, dst_ptr_off: int) -> None:
        asm.ldr_d(0, WS, HCTX_T)
        asm.add_imm(9, WS, th_off)
        asm.ldr_d(1, 9, 0)
        asm.ldr_d(2, 9, 8)
        asm.ldr_d(3, 9, 16)
        asm.ldr_d(4, 9, 24)
        asm.ldr_d(5, 9, 32)
        asm.add_imm(0, WS, WS_PHI_RE)
        asm.add_imm(1, WS, WS_PHI_IM)
        asm.bl("_heston_stage_a_4node")  # d0 = v_bar
        asm.add_imm(0, WS, WS_PHI_RE)
        asm.add_imm(1, WS, WS_PHI_IM)
        asm.ldr(2, WS, dst_ptr_off)
        asm.bl("_heston_eval_strikes_4x")

    def _compute_sse(tag: str, p_ptr_off: int) -> None:
        asm.ldr(9, WS, p_ptr_off)
        asm.adr(10, "c_kconst")
        asm.ldr_d(0, 10, 0)        # sse = 0.0
        asm.movz(11, 0)
        lp = f"{fn_label}_sse_{tag}"
        dn = f"{fn_label}_sse_{tag}_dn"
        asm.label(lp)
        asm.cmp(11, 19)
        asm.b_cond("hs", dn)
        asm.ldr_d_reg_lsl3(1, 9, 11)
        asm.ldr_d_reg_lsl3(2, 20, 11)
        asm.ldr_d_reg_lsl3(3, 21, 11)
        asm.fsub_d(1, 1, 2)
        asm.fmul_d(1, 1, 1)
        asm.fmadd_d(0, 3, 1, 0)
        asm.add_imm(11, 11, 1)
        asm.b(lp)
        asm.label(dn)

    # Initial evaluation -> work_p0, sse
    _eval_heston_from(WS_HLM_TH, WS_HLM_P0)
    _compute_sse("init", WS_HLM_P0)
    asm.str_d(0, WS, WS_HLM_SSE)
    asm.adr(9, "c_kconst")
    asm.ldr_d(1, 9, 272)           # lam = 1e-2
    asm.str_d(1, WS, WS_HLM_LAM)
    asm.movz(9, 0)
    asm.str(9, WS, WS_HLM_IT)

    # Main LM iteration loop
    lm_lp = f"{fn_label}_lm"
    lm_dn = f"{fn_label}_lm_dn"
    asm.label(lm_lp)
    asm.ldr(9, WS, WS_HLM_IT)
    asm.ldr(10, WS, WS_HLM_MAXIT)
    asm.cmp(9, 10)
    asm.b_cond("hs", lm_dn)
    asm.add_imm(9, 9, 1)
    asm.str(9, WS, WS_HLM_IT)

    # Compute 5 central-difference Jacobian rows J[d, m]
    asm.movz(22, 0)                # d = 0..4
    jd_lp = f"{fn_label}_jd"
    jd_dn = f"{fn_label}_jd_dn"
    asm.label(jd_lp)
    asm.cmp_imm(22, 5)
    asm.b_cond("hs", jd_dn)

    # Copy th -> tmp, perturb +eps[d] -> work_pp
    asm.add_imm(9, WS, WS_HLM_TH)
    asm.add_imm(10, WS, WS_HLM_TMP)
    for k in range(5):
        asm.ldr_d(1, 9, 8 * k)
        asm.str_d(1, 10, 8 * k)
    asm.adr(11, "c_hlm_lo")
    asm.adr(12, "c_hlm_hi")
    asm.adr(13, "c_hlm_eps")
    asm.ldr_d_reg_lsl3(1, 9, 22)
    asm.ldr_d_reg_lsl3(2, 11, 22)
    asm.ldr_d_reg_lsl3(3, 12, 22)
    asm.ldr_d_reg_lsl3(4, 13, 22)
    asm.fadd_d(5, 1, 4)
    _emit_clamp_d(asm, 5, 2, 3)    # tp[d]
    asm.str_d_reg_lsl3(5, 10, 22)
    asm.str_d(5, WS, WS_HLM_TP)    # save tp[d]
    _eval_heston_from(WS_HLM_TMP, WS_HLM_PP)

    # Perturb -eps[d] -> work_pm
    asm.add_imm(9, WS, WS_HLM_TH)
    asm.add_imm(10, WS, WS_HLM_TMP)
    asm.adr(11, "c_hlm_lo")
    asm.adr(12, "c_hlm_hi")
    asm.adr(13, "c_hlm_eps")
    asm.ldr_d_reg_lsl3(1, 9, 22)
    asm.ldr_d_reg_lsl3(2, 11, 22)
    asm.ldr_d_reg_lsl3(3, 12, 22)
    asm.ldr_d_reg_lsl3(4, 13, 22)
    asm.fsub_d(6, 1, 4)
    _emit_clamp_d(asm, 6, 2, 3)    # tm[d]
    asm.str_d_reg_lsl3(6, 10, 22)
    asm.str_d(6, WS, WS_HLM_TM)    # save tm[d]
    _eval_heston_from(WS_HLM_TMP, WS_HLM_PM)

    # J[d*n_k + m] = (work_pp[m] - work_pm[m]) / (tp[d] - tm[d])
    asm.ldr_d(5, WS, WS_HLM_TP)
    asm.ldr_d(6, WS, WS_HLM_TM)
    asm.fsub_d(5, 5, 6)
    asm.adr(9, "c_kconst")
    asm.ldr_d(7, 9, 32)            # 1.0
    asm.fdiv_d(5, 7, 5)            # inv_d

    asm.ldr(9, WS, WS_HLM_PP)
    asm.ldr(10, WS, WS_HLM_PM)
    asm.ldr(11, WS, WS_HLM_J)
    asm.mul(12, 22, 19)
    asm.add(11, 11, 12, shift_lsl=3)  # J_row_ptr
    asm.movz(13, 0)
    jm_lp = f"{fn_label}_jm"
    jm_dn = f"{fn_label}_jm_dn"
    asm.label(jm_lp)
    asm.cmp(13, 19)
    asm.b_cond("hs", jm_dn)
    asm.ldr_d_reg_lsl3(1, 9, 13)
    asm.ldr_d_reg_lsl3(2, 10, 13)
    asm.fsub_d(1, 1, 2)
    asm.fmul_d(1, 1, 5)
    asm.str_d_reg_lsl3(1, 11, 13)
    asm.add_imm(13, 13, 1)
    asm.b(jm_lp)
    asm.label(jm_dn)

    asm.add_imm(22, 22, 1)
    asm.b(jd_lp)
    asm.label(jd_dn)

    # Accumulate 5x5 H = J^T W J and 5x1 g = J^T W r
    asm.adr(9, "c_kconst")
    asm.ldr_d(0, 9, 0)             # 0.0
    asm.add_imm(10, WS, WS_HLM_H)
    for k in range(25):
        asm.str_d(0, 10, 8 * k)
    asm.add_imm(11, WS, WS_HLM_G)
    for k in range(5):
        asm.str_d(0, 11, 8 * k)

    asm.ldr(23, WS, WS_HLM_P0)     # work_p0
    asm.ldr(24, WS, WS_HLM_J)      # J_base
    asm.movz(12, 0)                # m = 0..n_k-1
    hm_lp = f"{fn_label}_hm"
    hm_dn = f"{fn_label}_hm_dn"
    asm.label(hm_lp)
    asm.cmp(12, 19)
    asm.b_cond("hs", hm_dn)
    asm.ldr_d_reg_lsl3(0, 23, 12)  # p0[m]
    asm.ldr_d_reg_lsl3(1, 20, 12)  # C_mkt[m]
    asm.ldr_d_reg_lsl3(2, 21, 12)  # w[m]
    asm.fsub_d(0, 0, 1)            # res
    asm.fmul_d(0, 0, 2)            # w * res

    # Load J[0..4, m] into d3..d7
    asm.mov(13, 12)
    for d in range(5):
        asm.ldr_d_reg_lsl3(3 + d, 24, 13)
        if d < 4:
            asm.add(13, 13, 19)

    # Update g[a] and upper triangle of H[a][b]
    for a in range(5):
        asm.ldr_d(8, 11, 8 * a)
        asm.fmadd_d(8, 3 + a, 0, 8)
        asm.str_d(8, 11, 8 * a)
        asm.fmul_d(9, 2, 3 + a)    # w * ja
        for b in range(a, 5):
            off = 8 * (5 * a + b)
            asm.ldr_d(10, 10, off)
            asm.fmadd_d(10, 9, 3 + b, 10)
            asm.str_d(10, 10, off)

    asm.add_imm(12, 12, 1)
    asm.b(hm_lp)
    asm.label(hm_dn)

    # Fill symmetric lower triangle & build 5x6 augmented matrix at [WS + WS_SOLVE_MAT]
    asm.adr(9, "c_kconst")
    asm.ldr_d(14, 9, 496)          # 1e-8
    asm.ldr_d(15, WS, WS_HLM_LAM)  # lam
    asm.add_imm(12, WS, WS_SOLVE_MAT)
    for a in range(5):
        for b in range(5):
            src_a, src_b = (a, b) if a <= b else (b, a)
            asm.ldr_d(1, 10, 8 * (5 * src_a + src_b))
            if a == b:
                asm.fmax_d(2, 1, 14)
                asm.fmadd_d(1, 15, 2, 1)
            asm.str_d(1, 12, 8 * (6 * a + b))
        asm.ldr_d(3, 11, 8 * a)
        asm.fneg_d(3, 3)
        asm.str_d(3, 12, 8 * (6 * a + 5))

    asm.mov(0, 12)
    asm.add_imm(1, WS, WS_SOLVE_X)
    asm.movz(2, 5)
    asm.bl("_solve_nxn")
    hsol_ok = f"{fn_label}_sol_ok"
    asm.cbnz(0, hsol_ok)
    asm.adr(9, "c_kconst")
    asm.ldr_d(0, WS, WS_HLM_LAM)
    asm.ldr_d(1, 9, 384)           # 10.0
    asm.ldr_d(2, 9, 416)           # 1e12
    asm.fmul_d(0, 0, 1)
    asm.fmin_d(0, 0, 2)
    asm.str_d(0, WS, WS_HLM_LAM)
    asm.b(lm_lp)

    asm.label(hsol_ok)
    # cand[d] = clamp(th[d] + step[d], lo[d], hi[d])
    asm.add_imm(9, WS, WS_HLM_TH)
    asm.add_imm(10, WS, WS_SOLVE_X)
    asm.add_imm(11, WS, WS_HLM_CAND)
    asm.adr(12, "c_hlm_lo")
    asm.adr(13, "c_hlm_hi")
    for d in range(5):
        asm.ldr_d(0, 9, 8 * d)
        asm.ldr_d(1, 10, 8 * d)
        asm.fadd_d(0, 0, 1)
        asm.ldr_d(2, 12, 8 * d)
        asm.ldr_d(3, 13, 8 * d)
        _emit_clamp_d(asm, 0, 2, 3)
        asm.str_d(0, 11, 8 * d)

    _eval_heston_from(WS_HLM_CAND, WS_HLM_PP)
    _compute_sse("cand", WS_HLM_PP)  # d0 = new_sse
    asm.ldr_d(1, WS, WS_HLM_SSE)
    hrej = f"{fn_label}_rej"
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", hrej)

    # Accept: update th, copy work_pp -> work_p0, check max_rel < 1e-7 or dsse < 1e-16
    asm.fsub_d(14, 1, 0)           # dsse
    asm.str_d(0, WS, WS_HLM_SSE)
    asm.adr(9, "c_kconst")
    asm.ldr_d(10, 9, 0)            # max_rel = 0.0
    asm.ldr_d(11, 9, 400)          # 1e-3
    asm.add_imm(12, WS, WS_HLM_TH)
    asm.add_imm(13, WS, WS_HLM_CAND)
    for d in range(5):
        asm.ldr_d(2, 12, 8 * d)
        asm.ldr_d(3, 13, 8 * d)
        asm.fsub_d(4, 3, 2)
        asm.fabs_d(4, 4)
        asm.fabs_d(5, 2)
        asm.fmax_d(5, 5, 11)
        asm.fdiv_d(4, 4, 5)
        asm.fmax_d(10, 10, 4)
        asm.str_d(3, 12, 8 * d)

    # Copy work_pp -> work_p0
    asm.ldr(12, WS, WS_HLM_P0)
    asm.ldr(13, WS, WS_HLM_PP)
    asm.movz(14, 0)
    cp_lp = f"{fn_label}_cp"
    cp_dn = f"{fn_label}_cp_dn"
    asm.label(cp_lp)
    asm.cmp(14, 19)
    asm.b_cond("hs", cp_dn)
    asm.ldr_d_reg_lsl3(2, 13, 14)
    asm.str_d_reg_lsl3(2, 12, 14)
    asm.add_imm(14, 14, 1)
    asm.b(cp_lp)
    asm.label(cp_dn)

    # lam = max(lam / 3.0, 1e-10)
    asm.ldr_d(0, WS, WS_HLM_LAM)
    asm.ldr_d(1, 9, 432)           # 3.0
    asm.ldr_d(2, 9, 464)           # 1e-10
    asm.fdiv_d(0, 0, 1)
    asm.fmax_d(0, 0, 2)
    asm.str_d(0, WS, WS_HLM_LAM)

    asm.ldr_d(1, 9, 320)           # 1e-7
    asm.fcmp_d(10, 1)
    asm.b_cond("lt", lm_dn)
    asm.ldr_d(1, 9, 512)           # 1e-16
    asm.fcmp_d(14, 1)
    asm.b_cond("lt", lm_dn)
    asm.b(lm_lp)

    asm.label(hrej)
    asm.adr(9, "c_kconst")
    asm.ldr_d(0, WS, WS_HLM_LAM)
    asm.ldr_d(1, 9, 448)           # 5.0
    asm.ldr_d(2, 9, 416)           # 1e12
    asm.fmul_d(0, 0, 1)
    asm.fmin_d(0, 0, 2)
    asm.str_d(0, WS, WS_HLM_LAM)
    asm.b(lm_lp)

    asm.label(lm_dn)
    # Copy work_p0 -> prices_out, guard finite negative call prices (< 0 -> EXIT_DOMAIN_ERR), and compute sum_w
    asm.ldr(12, WS, WS_HLM_P0)
    asm.ldr(13, WS, WS_HLM_POUT)
    asm.adr(9, "c_kconst")
    asm.ldr_d(0, 9, 0)             # sum_w
    asm.movz(14, 0)
    out_lp = f"{fn_label}_out"
    out_dn = f"{fn_label}_out_dn"
    p_ok = f"{fn_label}_pok"
    asm.label(out_lp)
    asm.cmp(14, 19)
    asm.b_cond("hs", out_dn)
    asm.ldr_d_reg_lsl3(1, 12, 14)
    asm.fcmp_d_zero(1)
    asm.b_cond("pl", p_ok)
    asm.fmov_x_d(15, 1)
    asm.mov_imm64(10, 0x7FF0000000000000)
    asm.and_reg(15, 15, 10)
    asm.cmp(15, 10)
    asm.b_cond("eq", p_ok)
    asm.b("_fail_domain")
    asm.label(p_ok)
    asm.str_d_reg_lsl3(1, 13, 14)
    asm.ldr_d_reg_lsl3(2, 21, 14)
    asm.fadd_d(0, 0, 2)
    asm.add_imm(14, 14, 1)
    asm.b(out_lp)
    asm.label(out_dn)

    asm.ldr_d(1, 9, 32)            # 1.0
    asm.fcmp_d_zero(0)
    sw_ok = f"{fn_label}_swok"
    asm.b_cond("gt", sw_ok)
    asm.fmov_d(0, 1)
    asm.label(sw_ok)
    asm.ldr_d(2, WS, WS_HLM_SSE)
    asm.fdiv_d(2, 2, 0)
    asm.fsqrt_d(2, 2)              # rmse

    asm.ldr(10, WS, WS_HLM_SUM)
    asm.add_imm(11, WS, WS_HLM_TH)
    for d in range(5):
        asm.ldr_d(3 + d, 11, 8 * d)
        asm.str_d(3 + d, 10, 8 * d)
    # feller = 2 * kappa * theta - sigma_v^2  (d4=kappa, d5=theta, d6=sigma_v)
    asm.ldr_d(8, 9, 48)            # 2.0
    asm.fmul_d(8, 8, 4)
    asm.fmul_d(8, 8, 5)
    asm.fmsub_d(8, 6, 6, 8)        # 2*kappa*theta - sigma_v^2
    asm.ldr(14, WS, WS_HLM_IT)
    asm.ucvtf_d_x(9, 14)
    asm.str_d(2, 10, 40)           # rmse
    asm.str_d(8, 10, 48)           # feller
    asm.str_d(9, 10, 56)           # iters

    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()
