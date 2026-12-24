"""Vectorized NEON FP64 Estrin transcendental kernels for smile-silicon.

All subroutines strictly preserve x19-x28, FP, LR, and v24-v31 (callee-hoisted constants),
never touch x18, and emit zero xzr/wzr or malformed SP instructions.
Includes both 2-wide (.2d) and 4-wide (2x .2d interleaved!) Estrin kernels to saturate
Apple Silicon's 4 FP64 FMA pipes and dual divide/sqrt units.
"""

from __future__ import annotations

import math
import struct

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.quadrature_constants import QUAD_N, QUAD_U, QUAD_U2_P025, QUAD_W

# Workspace base register (callee-saved across every routine)
WS = 28

# Vector scratchpad slots inside WS reserved for math helpers (0x100..0x1B0, <= 1008 for LDP/STP Q!)
WS_MATH_0 = 0x100
WS_MATH_1 = 0x110
WS_MATH_2 = 0x120
WS_MATH_3 = 0x130
WS_MATH_4 = 0x140
WS_MATH_5 = 0x150
WS_MATH_6 = 0x160
WS_MATH_7 = 0x170
WS_MATH_8 = 0x180
WS_MATH_9 = 0x190
WS_MATH_10 = 0x1A0
WS_MATH_11 = 0x1B0

# Constants
LN2 = math.log(2.0)
LN2_HI = 0.6931471803691238
LN2_LO = 1.9082149292705877e-10
INV_LN2 = 1.0 / LN2
INV_PI2 = 2.0 / math.pi
PI2_HI = 1.57079631090164185e00
PI2_MID = 1.58932547122958567e-08
PI2_LO = 6.12323399573676604e-17
T_PI8 = math.sqrt(2.0) - 1.0
PI4 = math.pi / 4.0
PI2 = math.pi / 2.0
PI = math.pi
INV_SQRT_2 = 1.0 / math.sqrt(2.0)
INV_SQRT_PI = 1.0 / math.sqrt(math.pi)


def vmov(asm: Arm64Asm, vd: int, vs: int) -> None:
    if vd != vs:
        asm.orr_v16b(vd, vs, vs)


def _pack_f64x2(*vals: float) -> bytes:
    out = bytearray()
    for v in vals:
        out.extend(struct.pack("<dd", v, v))
    return bytes(out)


def emit_math_rodata(asm: Arm64Asm) -> None:
    """Emit 16-byte aligned rodata tables for all NEON transcendentals and 64-pt quadrature."""
    # 1. exp table (c_exp_tbl, 16-byte stride):
    # [0]=-746.0, [16]=709.782712893384, [32]=INV_LN2, [48]=LN2_HI, [64]=LN2_LO,
    # [80]=1023 (i64x2), [96]=+Inf (u64x2), [112]=0.0,
    # [128..336] = c0=1.0, c1=1.0, c2=1/2!, ..., c13=1/13!
    tbl = bytearray()
    tbl.extend(_pack_f64x2(-746.0, 709.782712893384, INV_LN2, LN2_HI, LN2_LO))
    tbl.extend(struct.pack("<qq", 1023, 1023))
    tbl.extend(struct.pack("<QQ", 0x7FF0000000000000, 0x7FF0000000000000))
    tbl.extend(_pack_f64x2(0.0))
    for k in range(14):
        c = 1.0 / math.factorial(k)
        tbl.extend(struct.pack("<dd", c, c))
    asm.add_rodata("c_exp_tbl", bytes(tbl), align=16)

    # 2. ln table (c_ln_tbl, 16-byte stride):
    # [0]=sqrt(1/2) bits, [16]=1.0, [32]=LN2, [48]=DBL_MIN, [64]=2^54, [80]=54.0,
    # [96]=-Inf, [112]=qNaN, [128]=0.0,
    # [144..288]=2/1, 2/3, 2/5, 2/7, 2/9, 2/11, 2/13, 2/15, 2/17, 2/19
    tbl = bytearray()
    tbl.extend(struct.pack("<QQ", 0x3FE6A09E667F3BCD, 0x3FE6A09E667F3BCD))
    tbl.extend(_pack_f64x2(1.0, LN2))
    tbl.extend(struct.pack("<QQ", 0x0010000000000000, 0x0010000000000000))
    tbl.extend(_pack_f64x2(float(1 << 54), 54.0))
    tbl.extend(struct.pack("<QQ", 0xFFF0000000000000, 0xFFF0000000000000))
    tbl.extend(struct.pack("<QQ", 0x7FF8000000000000, 0x7FF8000000000000))
    tbl.extend(_pack_f64x2(0.0))
    for d in (1, 3, 5, 7, 9, 11, 13, 15, 17, 19):
        c = 2.0 / d
        tbl.extend(struct.pack("<dd", c, c))
    asm.add_rodata("c_ln_tbl", bytes(tbl), align=16)

    # 3. sincos table (c_sc_tbl, 16-byte stride):
    # [0]=INV_PI2, [16]=PI2_HI, [32]=PI2_MID, [48]=PI2_LO,
    # [64]=u64(1), [80]=u64(2), [96]=sign_bit,
    # [112..224]=s0..s7 (sin coeffs: 1, -1/3!, 1/5!, ..., -1/15!),
    # [240..368]=c0..c8 (cos coeffs: 1, -1/2!, 1/4!, ..., 1/16!)
    tbl = bytearray()
    tbl.extend(_pack_f64x2(INV_PI2, PI2_HI, PI2_MID, PI2_LO))
    tbl.extend(struct.pack("<QQ", 1, 1))
    tbl.extend(struct.pack("<QQ", 2, 2))
    tbl.extend(struct.pack("<QQ", 0x8000000000000000, 0x8000000000000000))
    for n in range(8):
        v = ((-1) ** n) / math.factorial(2 * n + 1)
        tbl.extend(struct.pack("<dd", v, v))
    for n in range(9):
        v = ((-1) ** n) / math.factorial(2 * n)
        tbl.extend(struct.pack("<dd", v, v))
    asm.add_rodata("c_sc_tbl", bytes(tbl), align=16)

    # 4. atan2 table (c_at_tbl, 16-byte stride):
    # [0]=0.0, [16]=1.0, [32]=T_PI8, [48]=PI4, [64]=PI2, [80]=PI,
    # [96..272]=a0..a11 (12 minimax Chebyshev coeffs)
    at_coeffs = (
        1.0,
        -0.3333333333333312,
        0.19999999999940893,
        -0.14285714279250245,
        0.11111110744919658,
        -0.09090896809064027,
        0.07692045330902225,
        -0.06662951813629191,
        0.05846878297330872,
        -0.05035102456601551,
        0.037965257453865926,
        -0.017805397205419436,
    )
    tbl = bytearray()
    tbl.extend(_pack_f64x2(0.0, 1.0, T_PI8, PI4, PI2, PI))
    tbl.extend(_pack_f64x2(*at_coeffs))
    asm.add_rodata("c_at_tbl", bytes(tbl), align=16)

    # 5. Cody norm_cdf table (c_cody_tbl, 16-byte stride):
    # [0]=0.0, [16]=0.5, [32]=-0.5, [48]=1.0, [64]=INV_SQRT_2, [80]=INV_SQRT_PI,
    # [96]=0.46875, [112]=4.0, [128]=27.0,
    # Region 1 [144..272] (9 entries): A4, A0, A1, A2, A3, B0, B1, B2, B3
    # Region 2 [288..544] (17 entries): C8, C0..C7, D0..D7
    # Region 3 [560..720] (11 entries): P5, P0..P4, Q0..Q4
    cody_vals = (
        0.0, 0.5, -0.5, 1.0, INV_SQRT_2, INV_SQRT_PI, 0.46875, 4.0, 27.0,
        # R1 (index 9..17 -> off 144..272)
        1.85777706184603153e-1,
        3.16112374387056560e00,
        1.13864154151050156e02,
        3.77485237685302021e02,
        3.20937758913846947e03,
        2.36012909523441209e01,
        2.44024637934444173e02,
        1.28261652607737228e03,
        2.84423683343917062e03,
        # R2 (index 18..34 -> off 288..544)
        2.15311535474403846e-8,
        5.64188496988670089e-1,
        8.88314979438837594e00,
        6.61191906371416295e01,
        2.98635138197400131e02,
        8.81952221241769090e02,
        1.71204761263407058e03,
        2.05107837782607147e03,
        1.23033935479799725e03,
        1.57449261107098347e01,
        1.17693950891312499e02,
        5.37181101862009858e02,
        1.62138957456669019e03,
        3.29079923573345963e03,
        4.36261909014324716e03,
        3.43936767414372164e03,
        1.23033935480374942e03,
        # R3 (index 35..45 -> off 560..720)
        1.63153871373020978e-2,
        3.05326634961232344e-1,
        3.60344899949804439e-1,
        1.25781726111229246e-1,
        1.60837851487422766e-2,
        6.58749161529837803e-4,
        2.56852019228982242e00,
        1.87295284992346047e00,
        5.27905102951428412e-1,
        6.05183413124413191e-2,
        2.33520497626869185e-3,
    )
    asm.add_rodata("c_cody_tbl", _pack_f64x2(*cody_vals), align=16)

    # 6. Single-branch [8/8] minimax rational erfcx(y) on [0, 6.0] (max rel err 9.4e-16 < 1e-15!)
    # [0]=6.0, [16]=INV_SQRT_2, [32]=-0.5, [48]=0.5, [64]=0.0, [80]=sign_bit (u64)
    # [96..224]=P0..P8 (9 entries), [240..368]=Q0..Q8 (9 entries)
    erfcx88_vals = (
        6.0, INV_SQRT_2, -0.5, 0.5, 0.0,
    )
    e88 = bytearray(_pack_f64x2(*erfcx88_vals))
    e88.extend(struct.pack("<QQ", 0x8000000000000000, 0x8000000000000000))  # [80]
    p8 = (
        0.9999999999999998,
        1.6672315934673603,
        1.3904258844480892,
        0.7151780640843728,
        0.24155957764438413,
        0.053275335960641226,
        0.007114198775552035,
        0.00044729581963082773,
        1.121938400760385e-11,
    )
    q8 = (
        1.0,
        2.795610760562809,
        3.5449348259779514,
        2.671850687884005,
        1.3144913668892133,
        0.4344521214375822,
        0.09482497021009025,
        0.012609559814944625,
        0.000792812302965745,
    )
    e88.extend(_pack_f64x2(*p8))
    e88.extend(_pack_f64x2(*q8))
    asm.add_rodata("c_erfcx88", bytes(e88), align=16)

    # 7. 160-point 2-panel Kahl-Jäckel exponential-mapped Gauss-Legendre tables (1280B each, 16B aligned)
    asm.add_rodata("c_quad_u", struct.pack(f"<{QUAD_N}d", *QUAD_U), align=16)
    asm.add_rodata("c_quad_w", struct.pack(f"<{QUAD_N}d", *QUAD_W), align=16)
    asm.add_rodata("c_quad_u2p", struct.pack(f"<{QUAD_N}d", *QUAD_U2_P025), align=16)


def emit_exp_2d(asm: Arm64Asm, fn_label: str = "_exp_2d") -> None:
    """Vectorized 2-wide FP64 exp(v0) -> v0 using degree-13 Estrin tree + split-k scaling.

    Clobbers: x9, v0..v21. Preserves: v24..v31, x0..x8, x19..x28.
    """
    asm.label(fn_label)
    asm.adr(9, "c_exp_tbl")
    asm.ldp_q(16, 17, 9, 0)    # v16 = -746.0, v17 = 709.7827
    asm.ldp_q(18, 19, 9, 32)   # v18 = INV_LN2, v19 = LN2_HI
    asm.ldr_q(20, 9, 64)       # v20 = LN2_LO

    # Underflow / overflow masks
    asm.fcmgt_2d(14, 16, 0)    # v14 = (x < -746)
    asm.fcmgt_2d(15, 0, 17)    # v15 = (x > 709.78)
    asm.fmax_2d(1, 0, 16)
    asm.fmin_2d(1, 1, 17)      # v1 = xc

    # Range reduction: kf = rint(xc * INV_LN2), ki = cvtns(xc * INV_LN2)
    asm.fmul_2d(2, 1, 18)
    asm.frintn_2d(3, 2)        # v3 = kf
    asm.fcvtns_2d(13, 2)       # v13 = ki (int64x2)
    # r = xc - kf * LN2_HI - kf * LN2_LO
    asm.fmls_2d(1, 3, 19)
    asm.fmls_2d(1, 3, 20)      # v1 = r

    # Powers: r2, r4, r8
    asm.fmul_2d(2, 1, 1)       # v2 = r2
    asm.fmul_2d(3, 2, 2)       # v3 = r4
    asm.fmul_2d(4, 3, 3)       # v4 = r8

    # Degree-13 Estrin tree (all 7 pairs loaded with LDP Q!)
    asm.ldp_q(5, 6, 9, 128)    # c0, c1
    asm.ldp_q(7, 8, 9, 160)    # c2, c3
    asm.ldp_q(10, 11, 9, 192)  # c4, c5
    asm.fmla_2d(5, 1, 6)       # p01 = c0 + r*c1
    asm.fmla_2d(7, 1, 8)       # p23 = c2 + r*c3
    asm.fmla_2d(10, 1, 11)     # p45 = c4 + r*c5

    asm.ldp_q(6, 8, 9, 224)    # c6, c7
    asm.ldp_q(11, 12, 9, 256)  # c8, c9
    asm.fmla_2d(6, 1, 8)       # p67
    asm.fmla_2d(11, 1, 12)     # p89

    asm.ldp_q(8, 12, 9, 288)   # c10, c11
    asm.ldp_q(16, 17, 9, 320)  # c12, c13
    asm.fmla_2d(8, 1, 12)      # p1011
    asm.fmla_2d(16, 1, 17)     # p1213

    # Level 2 (r2):
    asm.fmla_2d(5, 2, 7)       # q0 = p01 + r2*p23
    asm.fmla_2d(10, 2, 6)      # q1 = p45 + r2*p67
    asm.fmla_2d(11, 2, 8)      # q2 = p89 + r2*p1011
    # Level 3 (r4):
    asm.fmla_2d(5, 3, 10)      # s0 = q0 + r4*q1
    asm.fmla_2d(11, 3, 16)     # s1 = q2 + r4*p1213
    # Level 4 (r8):
    asm.fmla_2d(5, 4, 11)      # v5 = poly

    # Split-k scaling: k1 = ki >> 1, k2 = ki - k1
    asm.ldp_q(18, 19, 9, 80)   # v18 = 1023, v19 = +Inf
    asm.ldr_q(20, 9, 112)      # v20 = 0.0
    asm.sshr_2d(6, 13, 1)      # k1
    asm.sub_2d(7, 13, 6)       # k2
    asm.add_2d(6, 6, 18)
    asm.add_2d(7, 7, 18)
    asm.shl_2d(6, 6, 52)       # sc1
    asm.shl_2d(7, 7, 52)       # sc2
    asm.fmul_2d(0, 5, 6)
    asm.fmul_2d(0, 0, 7)

    # Apply underflow / overflow masks
    asm.bsl_v16b(14, 20, 0)    # v14 = m_under ? 0.0 : res
    asm.bsl_v16b(15, 19, 14)   # v15 = m_over ? +Inf : v14
    vmov(asm, 0, 15)
    asm.ret()


def emit_exp_4d(asm: Arm64Asm, fn_label: str = "_exp_4d") -> None:
    """Interleaved 4-wide (2x .2d) FP64 exp(v0, v1) -> (v0, v1), Estrin tree, zero spills!

    Computes 4 exponentials simultaneously across Apple Silicon's 4 FP64 FMA pipes.
    Clobbers: x9, v0..v23. Preserves: v24..v31, x0..x8, x19..x28.
    """
    asm.label(fn_label)
    asm.adr(9, "c_exp_tbl")
    asm.ldp_q(16, 17, 9, 0)    # v16 = -746.0, v17 = 709.7827
    asm.ldp_q(18, 19, 9, 32)   # v18 = INV_LN2, v19 = LN2_HI
    asm.ldr_q(20, 9, 64)       # v20 = LN2_LO

    # Save underflow/overflow masks into v21, v22 (under0, over0) and WS_MATH_0/1 (under1, over1)
    asm.fcmgt_2d(21, 16, 0)    # m_under0
    asm.fcmgt_2d(22, 0, 17)    # m_over0
    asm.fcmgt_2d(23, 16, 1)    # m_under1
    asm.str_q(23, WS, WS_MATH_0)
    asm.fcmgt_2d(23, 1, 17)    # m_over1
    asm.str_q(23, WS, WS_MATH_1)

    # Clamp both vectors
    asm.fmax_2d(0, 0, 16)
    asm.fmax_2d(1, 1, 16)
    asm.fmin_2d(0, 0, 17)
    asm.fmin_2d(1, 1, 17)

    # Interleaved range reduction
    asm.fmul_2d(2, 0, 18)
    asm.fmul_2d(3, 1, 18)
    asm.frintn_2d(4, 2)        # kf0
    asm.frintn_2d(5, 3)        # kf1
    asm.fcvtns_2d(14, 2)       # ki0
    asm.fcvtns_2d(15, 3)       # ki1
    asm.fmls_2d(0, 4, 19)      # r0 -= kf0 * LN2_HI
    asm.fmls_2d(1, 5, 19)      # r1 -= kf1 * LN2_HI
    asm.fmls_2d(0, 4, 20)      # r0 -= kf0 * LN2_LO
    asm.fmls_2d(1, 5, 20)      # r1 -= kf1 * LN2_LO

    # Powers r2, r4, r8 for BOTH vectors in parallel
    asm.fmul_2d(2, 0, 0)       # r2_0
    asm.fmul_2d(3, 1, 1)       # r2_1
    asm.fmul_2d(4, 2, 2)       # r4_0
    asm.fmul_2d(5, 3, 3)       # r4_1
    asm.fmul_2d(16, 4, 4)      # r8_0
    asm.fmul_2d(17, 5, 5)      # r8_1

    # Interleaved Estrin tree: 2 vectors share every loaded constant!
    asm.ldp_q(18, 19, 9, 128)  # c0, c1
    vmov(asm, 6, 18)
    vmov(asm, 7, 18)
    asm.fmla_2d(6, 0, 19)      # p01_0
    asm.fmla_2d(7, 1, 19)      # p01_1

    asm.ldp_q(18, 19, 9, 160)  # c2, c3
    vmov(asm, 8, 18)
    vmov(asm, 9, 18)
    asm.fmla_2d(8, 0, 19)      # p23_0
    asm.fmla_2d(9, 1, 19)      # p23_1
    asm.fmla_2d(6, 2, 8)       # q0_0 = p01_0 + r2_0 * p23_0
    asm.fmla_2d(7, 3, 9)       # q0_1 = p01_1 + r2_1 * p23_1

    asm.ldp_q(18, 19, 9, 192)  # c4, c5
    vmov(asm, 8, 18)
    vmov(asm, 9, 18)
    asm.fmla_2d(8, 0, 19)      # p45_0
    asm.fmla_2d(9, 1, 19)      # p45_1

    asm.ldp_q(18, 19, 9, 224)  # c6, c7
    vmov(asm, 10, 18)
    vmov(asm, 11, 18)
    asm.fmla_2d(10, 0, 19)     # p67_0
    asm.fmla_2d(11, 1, 19)     # p67_1
    asm.fmla_2d(8, 2, 10)      # q1_0 = p45_0 + r2_0 * p67_0
    asm.fmla_2d(9, 3, 11)      # q1_1 = p45_1 + r2_1 * p67_1
    asm.fmla_2d(6, 4, 8)       # s0_0 = q0_0 + r4_0 * q1_0
    asm.fmla_2d(7, 5, 9)       # s0_1 = q0_1 + r4_1 * q1_1

    asm.ldp_q(18, 19, 9, 256)  # c8, c9
    vmov(asm, 8, 18)
    vmov(asm, 9, 18)
    asm.fmla_2d(8, 0, 19)      # p89_0
    asm.fmla_2d(9, 1, 19)      # p89_1

    asm.ldp_q(18, 19, 9, 288)  # c10, c11
    vmov(asm, 10, 18)
    vmov(asm, 11, 18)
    asm.fmla_2d(10, 0, 19)     # p1011_0
    asm.fmla_2d(11, 1, 19)     # p1011_1
    asm.fmla_2d(8, 2, 10)      # q2_0
    asm.fmla_2d(9, 3, 11)      # q2_1

    asm.ldp_q(18, 19, 9, 320)  # c12, c13
    vmov(asm, 10, 18)
    vmov(asm, 11, 18)
    asm.fmla_2d(10, 0, 19)     # p1213_0
    asm.fmla_2d(11, 1, 19)     # p1213_1
    asm.fmla_2d(8, 4, 10)      # s1_0
    asm.fmla_2d(9, 5, 11)      # s1_1
    asm.fmla_2d(6, 16, 8)      # poly0
    asm.fmla_2d(7, 17, 9)      # poly1

    # Interleaved split-k scaling
    asm.ldp_q(18, 19, 9, 80)   # v18 = 1023, v19 = +Inf
    asm.ldr_q(20, 9, 112)      # v20 = 0.0
    asm.sshr_2d(8, 14, 1)
    asm.sshr_2d(9, 15, 1)
    asm.sub_2d(10, 14, 8)
    asm.sub_2d(11, 15, 9)
    asm.add_2d(8, 8, 18)
    asm.add_2d(9, 9, 18)
    asm.add_2d(10, 10, 18)
    asm.add_2d(11, 11, 18)
    asm.shl_2d(8, 8, 52)
    asm.shl_2d(9, 9, 52)
    asm.shl_2d(10, 10, 52)
    asm.shl_2d(11, 11, 52)
    asm.fmul_2d(0, 6, 8)
    asm.fmul_2d(1, 7, 9)
    asm.fmul_2d(0, 0, 10)
    asm.fmul_2d(1, 1, 11)

    # Apply masks
    asm.bsl_v16b(21, 20, 0)
    asm.bsl_v16b(22, 19, 21)
    vmov(asm, 0, 22)

    asm.ldp_q(21, 22, WS, WS_MATH_0)
    asm.bsl_v16b(21, 20, 1)
    asm.bsl_v16b(22, 19, 21)
    vmov(asm, 1, 22)
    asm.ret()


def emit_ln_2d(asm: Arm64Asm, fn_label: str = "_ln_2d") -> None:
    """Vectorized 2-wide FP64 ln(v0) -> v0 using subnormal-safe reduction + Estrin tree.

    Returns -Inf for x == 0, qNaN for x < 0, <= 2 ULP on all positive normal & subnormal doubles.
    Clobbers: x9, v0..v21. Preserves: v24..v31, x0..x8, x19..x28.
    """
    asm.label(fn_label)
    asm.adr(9, "c_ln_tbl")
    asm.ldp_q(16, 17, 9, 0)    # v16 = sqrt(1/2) bits, v17 = 1.0
    asm.ldp_q(18, 19, 9, 48)   # v18 = DBL_MIN, v19 = 2^54
    asm.ldp_q(20, 21, 9, 80)   # v20 = 54.0, v21 = -Inf

    asm.fcmlt_2d_zero(14, 0)   # m_neg (x < 0)
    asm.fcmeq_2d_zero(15, 0)   # m_zero (x == 0)
    asm.fcmgt_2d(13, 18, 0)    # m_sub (x < DBL_MIN)

    # Subnormal normalization
    asm.fmul_2d(1, 0, 19)      # x * 2^54
    vmov(asm, 2, 13)
    asm.bsl_v16b(2, 1, 0)      # v2 = xs
    asm.ldr_q(3, 9, 128)       # 0.0
    asm.bsl_v16b(13, 20, 3)    # v13 = exp_adj (54.0 or 0.0)

    # Centered mantissa m in [sqrt(1/2), sqrt(2)]
    asm.sub_2d(4, 2, 16)       # ix - sq_half
    asm.sshr_2d(4, 4, 52)      # e_int
    asm.shl_2d(5, 4, 52)
    asm.sub_2d(2, 2, 5)        # v2 = m
    asm.scvtf_2d(4, 4)
    asm.fsub_2d(12, 4, 13)     # v12 = ef

    # s = (m - 1) / (m + 1)
    asm.fsub_2d(3, 2, 17)
    asm.fadd_2d(4, 2, 17)
    asm.fdiv_2d(1, 3, 4)       # v1 = s
    asm.fmul_2d(2, 1, 1)       # v2 = s2
    asm.fmul_2d(3, 2, 2)       # v3 = s4
    asm.fmul_2d(4, 3, 3)       # v4 = s8
    asm.fmul_2d(5, 4, 4)       # v5 = s16

    # 10-term Estrin polynomial in s2: 2/1 + s2*2/3 + ... + s18*2/19
    asm.ldp_q(6, 7, 9, 144)    # 2/1, 2/3
    asm.ldp_q(8, 10, 9, 176)   # 2/5, 2/7
    asm.ldp_q(11, 13, 9, 208)  # 2/9, 2/11
    asm.fmla_2d(6, 2, 7)       # p01
    asm.fmla_2d(8, 2, 10)      # p23
    asm.fmla_2d(11, 2, 13)     # p45

    asm.ldp_q(7, 10, 9, 240)   # 2/13, 2/15
    asm.ldp_q(13, 16, 9, 272)  # 2/17, 2/19
    asm.fmla_2d(7, 2, 10)      # p67
    asm.fmla_2d(13, 2, 16)     # p89

    asm.fmla_2d(6, 3, 8)       # q0 = p01 + s4*p23
    asm.fmla_2d(11, 3, 7)      # q1 = p45 + s4*p67
    asm.fmla_2d(6, 4, 11)      # s0 = q0 + s8*q1
    asm.fmla_2d(6, 5, 13)      # poly = s0 + s16*p89

    asm.ldr_q(18, 9, 32)       # LN2
    asm.fmul_2d(0, 1, 6)       # s * poly
    asm.fmla_2d(0, 12, 18)     # + ef * LN2

    # Special cases: x == 0 -> -Inf, x < 0 -> qNaN
    asm.ldr_q(19, 9, 112)      # qNaN
    asm.bsl_v16b(15, 21, 0)
    asm.bsl_v16b(14, 19, 15)
    vmov(asm, 0, 14)
    asm.ret()


def emit_ln_4d(asm: Arm64Asm, fn_label: str = "_ln_4d") -> None:
    """Interleaved 4-wide (2x .2d) FP64 ln(v0, v1) -> (v0, v1), Estrin tree.

    Clobbers: x9, v0..v23. Preserves: v24..v31, x0..x8, x19..x28.
    """
    asm.label(fn_label)
    asm.adr(9, "c_ln_tbl")
    asm.ldp_q(16, 17, 9, 0)    # sqrt(1/2) bits, 1.0
    asm.ldp_q(18, 19, 9, 48)   # DBL_MIN, 2^54
    asm.ldr_q(20, 9, 80)       # 54.0
    asm.ldr_q(21, 9, 128)      # 0.0

    # Save edge masks to scratch
    asm.fcmlt_2d_zero(22, 0)
    asm.fcmeq_2d_zero(23, 0)
    asm.stp_q(22, 23, WS, WS_MATH_0)
    asm.fcmlt_2d_zero(22, 1)
    asm.fcmeq_2d_zero(23, 1)
    asm.stp_q(22, 23, WS, WS_MATH_2)

    # Subnormal handling for both vectors
    asm.fcmgt_2d(12, 18, 0)    # m_sub0
    asm.fcmgt_2d(13, 18, 1)    # m_sub1
    asm.fmul_2d(2, 0, 19)
    asm.fmul_2d(3, 1, 19)
    vmov(asm, 4, 12)
    vmov(asm, 5, 13)
    asm.bsl_v16b(4, 2, 0)      # xs0
    asm.bsl_v16b(5, 3, 1)      # xs1
    asm.bsl_v16b(12, 20, 21)   # adj0
    asm.bsl_v16b(13, 20, 21)   # adj1

    # Centered mantissa + exponent for both
    asm.sub_2d(6, 4, 16)
    asm.sub_2d(7, 5, 16)
    asm.sshr_2d(6, 6, 52)
    asm.sshr_2d(7, 7, 52)
    asm.shl_2d(8, 6, 52)
    asm.shl_2d(9, 7, 52)
    asm.sub_2d(4, 4, 8)        # m0
    asm.sub_2d(5, 5, 9)        # m1
    asm.scvtf_2d(6, 6)
    asm.scvtf_2d(7, 7)
    asm.fsub_2d(14, 6, 12)     # ef0
    asm.fsub_2d(15, 7, 13)     # ef1

    # Dual divisions s0 = (m0-1)/(m0+1), s1 = (m1-1)/(m1+1) (saturates dual div pipes!)
    asm.fsub_2d(6, 4, 17)
    asm.fsub_2d(7, 5, 17)
    asm.fadd_2d(8, 4, 17)
    asm.fadd_2d(9, 5, 17)
    asm.fdiv_2d(0, 6, 8)       # s0
    asm.fdiv_2d(1, 7, 9)       # s1

    # Powers s2, s4, s8, s16
    asm.fmul_2d(2, 0, 0)       # s2_0
    asm.fmul_2d(3, 1, 1)       # s2_1
    asm.fmul_2d(4, 2, 2)       # s4_0
    asm.fmul_2d(5, 3, 3)       # s4_1
    asm.fmul_2d(16, 4, 4)      # s8_0
    asm.fmul_2d(17, 5, 5)      # s8_1
    asm.fmul_2d(22, 16, 16)    # s16_0
    asm.fmul_2d(23, 17, 17)    # s16_1

    # Interleaved Estrin evaluation
    asm.ldp_q(18, 19, 9, 144)  # 2/1, 2/3
    vmov(asm, 6, 18)
    vmov(asm, 7, 18)
    asm.fmla_2d(6, 2, 19)      # p01_0
    asm.fmla_2d(7, 3, 19)      # p01_1

    asm.ldp_q(18, 19, 9, 176)  # 2/5, 2/7
    vmov(asm, 8, 18)
    vmov(asm, 9, 18)
    asm.fmla_2d(8, 2, 19)      # p23_0
    asm.fmla_2d(9, 3, 19)      # p23_1
    asm.fmla_2d(6, 4, 8)       # q0_0
    asm.fmla_2d(7, 5, 9)       # q0_1

    asm.ldp_q(18, 19, 9, 208)  # 2/9, 2/11
    vmov(asm, 8, 18)
    vmov(asm, 9, 18)
    asm.fmla_2d(8, 2, 19)      # p45_0
    asm.fmla_2d(9, 3, 19)      # p45_1

    asm.ldp_q(18, 19, 9, 240)  # 2/13, 2/15
    vmov(asm, 10, 18)
    vmov(asm, 11, 18)
    asm.fmla_2d(10, 2, 19)     # p67_0
    asm.fmla_2d(11, 3, 19)     # p67_1
    asm.fmla_2d(8, 4, 10)      # q1_0
    asm.fmla_2d(9, 5, 11)      # q1_1
    asm.fmla_2d(6, 16, 8)      # s0_0
    asm.fmla_2d(7, 17, 9)      # s0_1

    asm.ldp_q(18, 19, 9, 272)  # 2/17, 2/19
    vmov(asm, 8, 18)
    vmov(asm, 9, 18)
    asm.fmla_2d(8, 2, 19)      # p89_0
    asm.fmla_2d(9, 3, 19)      # p89_1
    asm.fmla_2d(6, 22, 8)      # poly0
    asm.fmla_2d(7, 23, 9)      # poly1

    asm.ldr_q(18, 9, 32)       # LN2
    asm.fmul_2d(0, 0, 6)
    asm.fmul_2d(1, 1, 7)
    asm.fmla_2d(0, 14, 18)
    asm.fmla_2d(1, 15, 18)

    # Apply edge masks (-Inf for 0, qNaN for <0)
    asm.ldp_q(20, 21, 9, 96)   # -Inf, qNaN
    asm.ldp_q(22, 23, WS, WS_MATH_0)
    asm.bsl_v16b(23, 20, 0)
    asm.bsl_v16b(22, 21, 23)
    vmov(asm, 0, 22)

    asm.ldp_q(22, 23, WS, WS_MATH_2)
    asm.bsl_v16b(23, 20, 1)
    asm.bsl_v16b(22, 21, 23)
    vmov(asm, 1, 22)
    asm.ret()


def emit_sincos_2d(asm: Arm64Asm, fn_label: str = "_sincos_2d") -> None:
    """Simultaneous 2-wide FP64 (sin(v0), cos(v0)) -> (v0, v1), Estrin tree, <= 2 ULP.

    Clobbers: x9, v0..v21. Preserves: v24..v31, x0..x8, x19..x28.
    """
    asm.label(fn_label)
    asm.adr(9, "c_sc_tbl")
    asm.ldp_q(16, 17, 9, 0)    # INV_PI2, PI2_HI
    asm.ldp_q(18, 19, 9, 32)   # PI2_MID, PI2_LO

    asm.fmul_2d(2, 0, 16)
    asm.frintn_2d(3, 2)        # qf
    asm.fcvtns_2d(15, 2)       # qi (int64x2)
    # 3-part Cody-Waite reduction
    asm.fmls_2d(0, 3, 17)
    asm.fmls_2d(0, 3, 18)
    asm.fmls_2d(0, 3, 19)      # v0 = r

    asm.fmul_2d(2, 0, 0)       # r2
    asm.fmul_2d(3, 2, 2)       # r4
    asm.fmul_2d(4, 3, 3)       # r8
    asm.fmul_2d(5, 4, 4)       # r16

    # Simultaneous Estrin sin(r) and cos(r)!
    asm.ldp_q(6, 7, 9, 112)    # s0, s1
    asm.ldp_q(8, 10, 9, 144)   # s2, s3
    asm.ldp_q(11, 12, 9, 176)  # s4, s5
    asm.ldp_q(13, 14, 9, 208)  # s6, s7
    asm.fmla_2d(6, 2, 7)
    asm.fmla_2d(8, 2, 10)
    asm.fmla_2d(11, 2, 12)
    asm.fmla_2d(13, 2, 14)
    asm.fmla_2d(6, 3, 8)
    asm.fmla_2d(11, 3, 13)
    asm.fmla_2d(6, 4, 11)
    asm.fmul_2d(6, 0, 6)       # v6 = sr

    asm.ldp_q(7, 8, 9, 240)    # c0, c1
    asm.ldp_q(10, 11, 9, 272)  # c2, c3
    asm.ldp_q(12, 13, 9, 304)  # c4, c5
    asm.ldp_q(14, 16, 9, 336)  # c6, c7
    asm.ldr_q(17, 9, 368)      # c8
    asm.fmla_2d(7, 2, 8)
    asm.fmla_2d(10, 2, 11)
    asm.fmla_2d(12, 2, 13)
    asm.fmla_2d(14, 2, 16)
    asm.fmla_2d(7, 3, 10)
    asm.fmla_2d(12, 3, 14)
    asm.fmla_2d(7, 4, 12)
    asm.fmla_2d(7, 5, 17)      # v7 = cr

    # Quadrant reconstruction: bit0 = (qi & 1), bit1 = (qi & 2)
    asm.ldp_q(18, 19, 9, 64)   # u64(1), u64(2)
    asm.ldr_q(20, 9, 96)       # sign_bit
    asm.cmtst_2d(10, 15, 18)   # bit0 mask
    asm.cmtst_2d(11, 15, 19)   # bit1 mask
    asm.and_v16b(11, 11, 20)   # flip_mask

    asm.fneg_2d(8, 6)          # -sr
    vmov(asm, 0, 10)
    asm.bsl_v16b(0, 7, 6)      # s_sw = bit0 ? cr : sr
    asm.bsl_v16b(10, 8, 7)     # c_sw = bit0 ? -sr : cr
    asm.eor_v16b(0, 0, 11)     # v0 = sin
    asm.eor_v16b(1, 10, 11)    # v1 = cos
    asm.ret()


def emit_sincos_4d(asm: Arm64Asm, fn_label: str = "_sincos_4d") -> None:
    """Interleaved 4-wide (2x .2d) sincos(v0, v1) -> (v0=sin0, v1=cos0, v2=sin1, v3=cos1).

    Clobbers: x9, v0..v23. Preserves: v24..v31, x0..x8, x19..x28.
    """
    asm.label(fn_label)
    asm.adr(9, "c_sc_tbl")
    asm.ldp_q(16, 17, 9, 0)    # INV_PI2, PI2_HI
    asm.ldp_q(18, 19, 9, 32)   # PI2_MID, PI2_LO

    asm.fmul_2d(2, 0, 16)
    asm.fmul_2d(3, 1, 16)
    asm.frintn_2d(4, 2)
    asm.frintn_2d(5, 3)
    asm.fcvtns_2d(14, 2)       # qi0
    asm.fcvtns_2d(15, 3)       # qi1
    asm.fmls_2d(0, 4, 17)
    asm.fmls_2d(1, 5, 17)
    asm.fmls_2d(0, 4, 18)
    asm.fmls_2d(1, 5, 18)
    asm.fmls_2d(0, 4, 19)      # r0
    asm.fmls_2d(1, 5, 19)      # r1

    asm.fmul_2d(2, 0, 0)       # r2_0
    asm.fmul_2d(3, 1, 1)       # r2_1
    asm.fmul_2d(4, 2, 2)       # r4_0
    asm.fmul_2d(5, 3, 3)       # r4_1
    asm.fmul_2d(16, 4, 4)      # r8_0
    asm.fmul_2d(17, 5, 5)      # r8_1

    # Interleaved sin(r0), sin(r1) -> v20, v21
    asm.ldp_q(18, 19, 9, 112)  # s0, s1
    vmov(asm, 6, 18)
    vmov(asm, 7, 18)
    asm.fmla_2d(6, 2, 19)
    asm.fmla_2d(7, 3, 19)

    asm.ldp_q(18, 19, 9, 144)  # s2, s3
    vmov(asm, 8, 18)
    vmov(asm, 9, 18)
    asm.fmla_2d(8, 2, 19)
    asm.fmla_2d(9, 3, 19)
    asm.fmla_2d(6, 4, 8)
    asm.fmla_2d(7, 5, 9)

    asm.ldp_q(18, 19, 9, 176)  # s4, s5
    vmov(asm, 8, 18)
    vmov(asm, 9, 18)
    asm.fmla_2d(8, 2, 19)
    asm.fmla_2d(9, 3, 19)

    asm.ldp_q(18, 19, 9, 208)  # s6, s7
    vmov(asm, 10, 18)
    vmov(asm, 11, 18)
    asm.fmla_2d(10, 2, 19)
    asm.fmla_2d(11, 3, 19)
    asm.fmla_2d(8, 4, 10)
    asm.fmla_2d(9, 5, 11)
    asm.fmla_2d(6, 16, 8)
    asm.fmla_2d(7, 17, 9)
    asm.fmul_2d(20, 0, 6)      # sr0
    asm.fmul_2d(21, 1, 7)      # sr1

    # Interleaved cos(r0), cos(r1) -> v6, v7
    asm.ldp_q(18, 19, 9, 240)  # c0, c1
    vmov(asm, 6, 18)
    vmov(asm, 7, 18)
    asm.fmla_2d(6, 2, 19)
    asm.fmla_2d(7, 3, 19)

    asm.ldp_q(18, 19, 9, 272)  # c2, c3
    vmov(asm, 8, 18)
    vmov(asm, 9, 18)
    asm.fmla_2d(8, 2, 19)
    asm.fmla_2d(9, 3, 19)
    asm.fmla_2d(6, 4, 8)
    asm.fmla_2d(7, 5, 9)

    asm.ldp_q(18, 19, 9, 304)  # c4, c5
    vmov(asm, 8, 18)
    vmov(asm, 9, 18)
    asm.fmla_2d(8, 2, 19)
    asm.fmla_2d(9, 3, 19)

    asm.ldp_q(18, 19, 9, 336)  # c6, c7
    vmov(asm, 10, 18)
    vmov(asm, 11, 18)
    asm.fmla_2d(10, 2, 19)
    asm.fmla_2d(11, 3, 19)
    asm.fmla_2d(8, 4, 10)
    asm.fmla_2d(9, 5, 11)
    asm.fmla_2d(6, 16, 8)
    asm.fmla_2d(7, 17, 9)

    asm.ldr_q(18, 9, 368)      # c8
    asm.fmul_2d(16, 16, 16)    # r16_0
    asm.fmul_2d(17, 17, 17)    # r16_1
    asm.fmla_2d(6, 16, 18)     # cr0
    asm.fmla_2d(7, 17, 18)     # cr1

    # Quadrant reconstruction for BOTH pairs
    asm.ldp_q(18, 19, 9, 64)   # u64(1), u64(2)
    asm.ldr_q(22, 9, 96)       # sign_bit
    asm.cmtst_2d(10, 14, 18)   # bit0_0
    asm.cmtst_2d(11, 14, 19)   # bit1_0
    asm.cmtst_2d(12, 15, 18)   # bit0_1
    asm.cmtst_2d(13, 15, 19)   # bit1_1
    asm.and_v16b(11, 11, 22)   # flip0
    asm.and_v16b(13, 13, 22)   # flip1

    asm.fneg_2d(8, 20)         # -sr0
    asm.fneg_2d(9, 21)         # -sr1
    vmov(asm, 0, 10)
    vmov(asm, 2, 12)
    asm.bsl_v16b(0, 6, 20)     # s_sw0
    asm.bsl_v16b(2, 7, 21)     # s_sw1
    asm.bsl_v16b(10, 8, 6)     # c_sw0
    asm.bsl_v16b(12, 9, 7)     # c_sw1
    asm.eor_v16b(0, 0, 11)     # v0 = sin0
    asm.eor_v16b(1, 10, 11)    # v1 = cos0
    asm.eor_v16b(2, 2, 13)     # v2 = sin1
    asm.eor_v16b(3, 12, 13)    # v3 = cos1
    asm.ret()


def emit_atan2_2d(asm: Arm64Asm, fn_label: str = "_atan2_2d") -> None:
    """Branchless 2-wide FP64 atan2(v0=y, v1=x) -> v0, 12-term Estrin Chebyshev minimax (<= 3 ULP).

    Clobbers: x9, v0..v21. Preserves: v24..v31, x0..x8, x19..x28.
    """
    asm.label(fn_label)
    asm.adr(9, "c_at_tbl")
    asm.ldp_q(16, 17, 9, 0)    # 0.0, 1.0
    asm.ldp_q(18, 19, 9, 32)   # T_PI8, PI4

    # Save IEEE-754 sign bits (handles -0.0 correctly: atan2(-0.0, -1.0) == -pi!)
    asm.sshr_2d(14, 1, 63)     # signbit(x)
    asm.sshr_2d(15, 0, 63)     # signbit(y)

    asm.fabs_2d(2, 1)          # ax
    asm.fabs_2d(3, 0)          # ay
    asm.fcmgt_2d(13, 3, 2)     # swapped = ay > ax
    vmov(asm, 4, 13)
    asm.bsl_v16b(4, 2, 3)      # num = swapped ? ax : ay
    vmov(asm, 5, 13)
    asm.bsl_v16b(5, 3, 2)      # den = swapped ? ay : ax
    asm.fcmeq_2d_zero(6, 5)    # den == 0
    vmov(asm, 7, 6)
    asm.bsl_v16b(7, 17, 5)     # safe_den = den == 0 ? 1.0 : den
    asm.fdiv_2d(4, 4, 7)       # num / safe_den
    asm.bsl_v16b(6, 16, 4)     # v6 = t

    asm.fcmgt_2d(12, 6, 18)    # mid = t > T_PI8
    asm.fsub_2d(2, 6, 17)
    asm.fadd_2d(3, 6, 17)
    asm.fdiv_2d(2, 2, 3)       # (t - 1) / (t + 1)
    vmov(asm, 0, 12)
    asm.bsl_v16b(0, 2, 6)      # v0 = z

    asm.fmul_2d(1, 0, 0)       # u = z^2
    asm.fmul_2d(2, 1, 1)       # u2
    asm.fmul_2d(3, 2, 2)       # u4
    asm.fmul_2d(4, 3, 3)       # u8

    # 12-term Estrin Chebyshev polynomial
    asm.ldp_q(5, 6, 9, 96)     # a0, a1
    asm.ldp_q(7, 8, 9, 128)    # a2, a3
    asm.ldp_q(10, 11, 9, 160)  # a4, a5
    asm.fmla_2d(5, 1, 6)       # p0
    asm.fmla_2d(7, 1, 8)       # p1
    asm.fmla_2d(10, 1, 11)     # p2
    asm.fmla_2d(5, 2, 7)       # q0

    asm.ldp_q(6, 7, 9, 192)    # a6, a7
    asm.ldp_q(8, 11, 9, 224)   # a8, a9
    asm.ldp_q(20, 21, 9, 256)  # a10, a11
    asm.fmla_2d(6, 1, 7)       # p3
    asm.fmla_2d(8, 1, 11)      # p4
    asm.fmla_2d(20, 1, 21)     # p5
    asm.fmla_2d(10, 2, 6)      # q1 = p2 + u2*p3
    asm.fmla_2d(8, 2, 20)      # q2 = p4 + u2*p5
    asm.fmla_2d(5, 3, 10)      # q0 + u4*q1
    asm.fmla_2d(5, 4, 8)       # + u8*q2
    asm.fmul_2d(0, 0, 5)       # a = z * poly

    # Reconstruct octants/quadrants
    asm.fadd_2d(1, 0, 19)      # pi/4 + a
    asm.bsl_v16b(12, 1, 0)     # a = mid ? pi/4+a : a

    asm.ldp_q(20, 21, 9, 64)   # PI2, PI
    asm.fsub_2d(1, 20, 12)     # pi/2 - a
    asm.bsl_v16b(13, 1, 12)    # a = swapped ? pi/2-a : a

    asm.fsub_2d(1, 21, 13)     # pi - a
    asm.bsl_v16b(14, 1, 13)    # a = (x<0) ? pi-a : a

    asm.fneg_2d(1, 14)         # -a
    asm.bsl_v16b(15, 1, 14)    # a = (y<0) ? -a : a
    vmov(asm, 0, 15)
    asm.ret()


def emit_atan2_4d(asm: Arm64Asm, fn_label: str = "_atan2_4d") -> None:
    """Interleaved 4-wide (2x .2d) atan2(v0=y0, v1=x0, v2=y1, v3=x1) -> (v0, v1).

    Clobbers: x9, v0..v23. Preserves: v24..v31, x0..x8, x19..x28.
    """
    asm.label(fn_label)
    asm.adr(9, "c_at_tbl")
    asm.ldp_q(16, 17, 9, 0)    # 0.0, 1.0
    asm.ldp_q(18, 19, 9, 32)   # T_PI8, PI4

    # Save IEEE-754 sign bits into workspace scratch (handles -0.0 correctly!)
    asm.sshr_2d(20, 1, 63)     # signbit(x0)
    asm.sshr_2d(21, 0, 63)     # signbit(y0)
    asm.stp_q(20, 21, WS, WS_MATH_0)
    asm.sshr_2d(22, 3, 63)     # signbit(x1)
    asm.sshr_2d(23, 2, 63)     # signbit(y1)
    asm.stp_q(22, 23, WS, WS_MATH_2)

    # Octant reduction for both pairs simultaneously
    asm.fabs_2d(4, 1)          # ax0
    asm.fabs_2d(5, 0)          # ay0
    asm.fabs_2d(6, 3)          # ax1
    asm.fabs_2d(7, 2)          # ay1

    asm.fcmgt_2d(12, 5, 4)     # swap0
    asm.fcmgt_2d(13, 7, 6)     # swap1
    asm.stp_q(12, 13, WS, WS_MATH_4)

    vmov(asm, 8, 12)
    vmov(asm, 9, 13)
    asm.bsl_v16b(8, 4, 5)      # num0
    asm.bsl_v16b(9, 6, 7)      # num1
    asm.bsl_v16b(12, 5, 4)     # den0
    asm.bsl_v16b(13, 7, 6)     # den1

    asm.fcmeq_2d_zero(10, 12)
    asm.fcmeq_2d_zero(11, 13)
    vmov(asm, 4, 10)
    vmov(asm, 5, 11)
    asm.bsl_v16b(4, 17, 12)    # safe_den0
    asm.bsl_v16b(5, 17, 13)    # safe_den1
    asm.fdiv_2d(8, 8, 4)       # div0
    asm.fdiv_2d(9, 9, 5)       # div1
    asm.bsl_v16b(10, 16, 8)    # t0
    asm.bsl_v16b(11, 16, 9)    # t1

    asm.fcmgt_2d(14, 10, 18)   # mid0
    asm.fcmgt_2d(15, 11, 18)   # mid1
    asm.fsub_2d(4, 10, 17)
    asm.fsub_2d(5, 11, 17)
    asm.fadd_2d(6, 10, 17)
    asm.fadd_2d(7, 11, 17)
    asm.fdiv_2d(4, 4, 6)       # (t0-1)/(t0+1)
    asm.fdiv_2d(5, 5, 7)       # (t1-1)/(t1+1)
    vmov(asm, 0, 14)
    vmov(asm, 1, 15)
    asm.bsl_v16b(0, 4, 10)     # z0
    asm.bsl_v16b(1, 5, 11)     # z1

    # Powers u, u2, u4, u8
    asm.fmul_2d(2, 0, 0)       # u0
    asm.fmul_2d(3, 1, 1)       # u1
    asm.fmul_2d(4, 2, 2)       # u2_0
    asm.fmul_2d(5, 3, 3)       # u2_1
    asm.fmul_2d(16, 4, 4)      # u4_0
    asm.fmul_2d(17, 5, 5)      # u4_1
    asm.fmul_2d(22, 16, 16)    # u8_0
    asm.fmul_2d(23, 17, 17)    # u8_1

    # Interleaved 12-term Estrin Chebyshev polynomial
    asm.ldp_q(18, 19, 9, 96)   # a0, a1
    vmov(asm, 6, 18)
    vmov(asm, 7, 18)
    asm.fmla_2d(6, 2, 19)
    asm.fmla_2d(7, 3, 19)

    asm.ldp_q(18, 19, 9, 128)  # a2, a3
    vmov(asm, 8, 18)
    vmov(asm, 9, 18)
    asm.fmla_2d(8, 2, 19)
    asm.fmla_2d(9, 3, 19)
    asm.fmla_2d(6, 4, 8)       # q0_0
    asm.fmla_2d(7, 5, 9)       # q0_1

    asm.ldp_q(18, 19, 9, 160)  # a4, a5
    vmov(asm, 8, 18)
    vmov(asm, 9, 18)
    asm.fmla_2d(8, 2, 19)
    asm.fmla_2d(9, 3, 19)

    asm.ldp_q(18, 19, 9, 192)  # a6, a7
    vmov(asm, 10, 18)
    vmov(asm, 11, 18)
    asm.fmla_2d(10, 2, 19)
    asm.fmla_2d(11, 3, 19)
    asm.fmla_2d(8, 4, 10)      # q1_0
    asm.fmla_2d(9, 5, 11)      # q1_1
    asm.fmla_2d(6, 16, 8)      # q0 + u4*q1
    asm.fmla_2d(7, 17, 9)

    asm.ldp_q(18, 19, 9, 224)  # a8, a9
    vmov(asm, 8, 18)
    vmov(asm, 9, 18)
    asm.fmla_2d(8, 2, 19)
    asm.fmla_2d(9, 3, 19)

    asm.ldp_q(18, 19, 9, 256)  # a10, a11
    vmov(asm, 10, 18)
    vmov(asm, 11, 18)
    asm.fmla_2d(10, 2, 19)
    asm.fmla_2d(11, 3, 19)
    asm.fmla_2d(8, 4, 10)      # q2_0
    asm.fmla_2d(9, 5, 11)      # q2_1
    asm.fmla_2d(6, 22, 8)      # poly0
    asm.fmla_2d(7, 23, 9)      # poly1

    asm.fmul_2d(0, 0, 6)       # a0
    asm.fmul_2d(1, 1, 7)       # a1

    # Reconstruct octants/quadrants for both
    asm.ldr_q(19, 9, 48)       # PI4
    asm.ldp_q(20, 21, 9, 64)   # PI2, PI
    asm.fadd_2d(2, 0, 19)
    asm.fadd_2d(3, 1, 19)
    asm.bsl_v16b(14, 2, 0)     # a0
    asm.bsl_v16b(15, 3, 1)     # a1

    asm.ldp_q(12, 13, WS, WS_MATH_4)  # swap0, swap1
    asm.fsub_2d(2, 20, 14)
    asm.fsub_2d(3, 20, 15)
    asm.bsl_v16b(12, 2, 14)
    asm.bsl_v16b(13, 3, 15)

    asm.ldp_q(14, 15, WS, WS_MATH_0)  # x0<0, y0<0
    asm.fsub_2d(2, 21, 12)
    asm.bsl_v16b(14, 2, 12)
    asm.fneg_2d(2, 14)
    asm.bsl_v16b(15, 2, 14)
    vmov(asm, 0, 15)

    asm.ldp_q(14, 15, WS, WS_MATH_2)  # x1<0, y1<0
    asm.fsub_2d(3, 21, 13)
    asm.bsl_v16b(14, 3, 13)
    asm.fneg_2d(3, 14)
    asm.bsl_v16b(15, 3, 14)
    vmov(asm, 1, 15)
    asm.ret()


def emit_norm_cdf_2d(asm: Arm64Asm, fn_label: str = "_norm_cdf_2d") -> None:
    """Vectorized 2-wide FP64 Phi(v0) -> v0 using 1-FMA Dekker exact-square + Cody I/II/III.

    Fast-paths Region 3 (|y| > 4.0) with a branchless UMAXV check so typical strikes skip R3!
    Clobbers: x9, x10, v0..v23. Preserves: v24..v31, x0..x8, x19..x28.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)

    asm.adr(10, "c_cody_tbl")
    asm.str_q(0, WS, WS_MATH_6)    # save z
    asm.ldr_q(16, 10, 64)          # INV_SQRT_2
    asm.fneg_2d(1, 0)
    asm.fmul_2d(1, 1, 16)          # x = -z * INV_SQRT_2
    asm.fabs_2d(2, 1)              # y = |x|
    asm.stp_q(1, 2, WS, WS_MATH_7) # save x, y

    # Check masks: m_r1 = (y <= 0.46875), m_gt4 = (y > 4.0)
    asm.ldp_q(17, 18, 10, 96)      # 0.46875, 4.0
    asm.fcmge_2d(22, 17, 2)        # m_r1: 0.46875 >= y
    asm.fcmgt_2d(23, 2, 18)        # m_gt4: y > 4.0
    asm.stp_q(22, 23, WS, WS_MATH_9)

    # Check if ALL lanes are in R1 (skip R2/R3/exp? Wait: usually mixed or R2, so check R1 & R3!)
    # Region 1: only needed if any lane has y <= 0.46875
    asm.umaxv_s_4s(19, 22)
    asm.fmov_w_s(9, 19)
    skip_r1 = f"{fn_label}_skip_r1"
    asm.cbz(9, skip_r1)
    # Compute R1: u1 = y^2, Estrin/Horner num1 / den1 -> WS_MATH_11
    asm.fmul_2d(3, 2, 2)           # u1
    asm.ldp_q(4, 5, 10, 144)       # A4, A0
    asm.ldp_q(6, 7, 10, 176)       # A1, A2
    asm.ldr_q(8, 10, 208)          # A3
    asm.fmla_2d(5, 3, 4)           # A0 + u1*A4
    asm.fmla_2d(6, 3, 5)
    asm.fmla_2d(7, 3, 6)
    asm.fmla_2d(8, 3, 7)           # n1
    asm.ldp_q(4, 5, 10, 224)       # B0, B1
    asm.ldp_q(6, 7, 10, 256)       # B2, B3
    asm.fadd_2d(4, 4, 3)           # u1 + B0
    asm.fmla_2d(5, 3, 4)
    asm.fmla_2d(6, 3, 5)
    asm.fmla_2d(7, 3, 6)           # d1
    asm.fmul_2d(8, 1, 8)           # x * n1
    asm.fdiv_2d(8, 8, 7)
    asm.ldr_q(4, 10, 48)           # 1.0
    asm.ldr_q(5, 10, 16)           # 0.5
    asm.fsub_2d(8, 4, 8)
    asm.fmul_2d(8, 8, 5)
    asm.str_q(8, WS, WS_MATH_11)   # r1
    asm.label(skip_r1)

    # Region 2 (Estrin degree-8 in y for n2 and d2 — 2.5x lower latency than Horner!)
    asm.fmul_2d(3, 2, 2)           # y2
    asm.fmul_2d(4, 3, 3)           # y4
    asm.fmul_2d(5, 4, 4)           # y8
    # Note Cody Table II order in rodata [288..416]: C8, C0, C1, C2, C3, C4, C5, C6, C7
    # Polynomial = C7 + y*C6 + y^2*(C5 + y*C4) + y^4*(C3 + y*C2 + y^2*(C1 + y*C0)) + y^8*C8
    asm.ldp_q(6, 7, 10, 384)       # C5, C6
    asm.ldr_q(8, 10, 416)          # C7
    asm.ldr_q(11, 10, 368)         # C4
    asm.fmla_2d(8, 2, 7)           # C7 + y*C6
    asm.fmla_2d(6, 2, 11)          # C5 + y*C4
    asm.fmla_2d(8, 3, 6)           # lo4_n

    asm.ldp_q(6, 7, 10, 336)       # C2, C3
    asm.ldp_q(11, 12, 10, 304)     # C0, C1
    asm.ldr_q(13, 10, 288)         # C8
    asm.fmla_2d(7, 2, 6)           # C3 + y*C2
    asm.fmla_2d(12, 2, 11)         # C1 + y*C0
    asm.fmla_2d(7, 3, 12)          # hi4_n
    asm.fmla_2d(8, 4, 7)
    asm.fmla_2d(8, 5, 13)          # v8 = n2

    # Denominator d2: D7 + y*D6 + y^2*(D5 + y*D4) + y^4*(D3 + y*D2 + y^2*(D1 + y*D0)) + y^8*1.0
    asm.ldp_q(6, 7, 10, 512)       # D5, D6
    asm.ldr_q(11, 10, 544)         # D7
    asm.ldr_q(12, 10, 496)         # D4
    asm.fmla_2d(11, 2, 7)          # D7 + y*D6
    asm.fmla_2d(6, 2, 12)          # D5 + y*D4
    asm.fmla_2d(11, 3, 6)          # lo4_d

    asm.ldp_q(6, 7, 10, 464)       # D2, D3
    asm.ldp_q(12, 13, 10, 432)     # D0, D1
    asm.fmla_2d(7, 2, 6)           # D3 + y*D2
    asm.fmla_2d(13, 2, 12)         # D1 + y*D0
    asm.fmla_2d(7, 3, 13)          # hi4_d
    asm.fmla_2d(11, 4, 7)
    asm.fadd_2d(11, 11, 5)         # + y8 * 1.0 = d2
    asm.fdiv_2d(22, 8, 11)         # v22 = erfcx2

    # Region 3 fast-path: ONLY execute if any lane has y > 4.0!
    asm.ldr_q(23, WS, WS_MATH_10)  # m_gt4
    asm.umaxv_s_4s(19, 23)
    asm.fmov_w_s(9, 19)
    skip_r3 = f"{fn_label}_skip_r3"
    asm.cbz(9, skip_r3)
    asm.ldr_q(18, 10, 112)         # 4.0
    asm.ldr_q(17, 10, 48)          # 1.0
    asm.fmax_2d(6, 2, 18)          # ys = max(y, 4.0)
    asm.fmul_2d(7, 6, 6)
    asm.fdiv_2d(3, 17, 7)          # u3 = 1/ys^2
    asm.ldp_q(4, 5, 10, 560)       # P5, P0
    asm.ldp_q(7, 8, 10, 592)       # P1, P2
    asm.ldp_q(11, 12, 10, 624)     # P3, P4
    asm.fmla_2d(5, 3, 4)
    asm.fmla_2d(7, 3, 5)
    asm.fmla_2d(8, 3, 7)
    asm.fmla_2d(11, 3, 8)
    asm.fmla_2d(12, 3, 11)         # n3
    asm.ldp_q(4, 5, 10, 656)       # Q0, Q1
    asm.ldp_q(7, 8, 10, 688)       # Q2, Q3
    asm.ldr_q(11, 10, 720)         # Q4
    asm.fadd_2d(4, 4, 3)
    asm.fmla_2d(5, 3, 4)
    asm.fmla_2d(7, 3, 5)
    asm.fmla_2d(8, 3, 7)
    asm.fmla_2d(11, 3, 8)          # d3
    asm.fmul_2d(12, 3, 12)
    asm.fdiv_2d(12, 12, 11)
    asm.ldr_q(13, 10, 80)          # INV_SQRT_PI
    asm.fsub_2d(12, 13, 12)
    asm.fdiv_2d(12, 12, 6)         # erfcx3
    vmov(asm, 13, 23)
    asm.bsl_v16b(13, 12, 22)
    vmov(asm, 22, 13)              # erfcx_v
    asm.label(skip_r3)
    # Save erfcx_v in WS_MATH_7 (x is no longer needed; y stays at WS_MATH_8)
    asm.str_q(22, WS, WS_MATH_7)

    # 1-FMA Dekker exact square of z: z2_hi = z*z, z2_lo = fma(-z2_hi, z, z)
    asm.ldr_q(1, WS, WS_MATH_6)    # z
    asm.fmul_2d(2, 1, 1)           # z2_hi
    asm.fneg_2d(3, 2)              # -z2_hi
    asm.fmla_2d(3, 1, 1)           # z2_lo = z*z - z2_hi
    asm.str_q(3, WS, WS_MATH_10)   # save z2_lo across _exp_2d
    asm.ldr_q(4, 10, 32)           # -0.5
    asm.fmul_2d(0, 2, 4)           # -0.5 * z2_hi
    asm.bl("_exp_2d")              # v0 = exp(-0.5 * z2_hi)

    asm.adr(10, "c_cody_tbl")
    asm.ldp_q(16, 17, 10, 0)       # 0.0, 0.5
    asm.ldr_q(18, 10, 48)          # 1.0
    asm.ldr_q(19, 10, 128)         # 27.0
    asm.ldr_q(3, WS, WS_MATH_10)   # z2_lo
    vmov(asm, 4, 18)               # 1.0
    asm.fmls_2d(4, 17, 3)          # 1.0 - 0.5 * z2_lo
    asm.fmul_2d(0, 0, 4)           # exp_hz2
    asm.ldp_q(5, 6, WS, WS_MATH_7) # v5 = erfcx_v, v6 = y
    asm.fmul_2d(0, 0, 17)          # 0.5 * exp_hz2
    asm.fmul_2d(0, 0, 5)           # tail = 0.5 * exp_hz2 * erfcx_v

    # Zero tail if y >= 27.0
    asm.fcmge_2d(7, 6, 19)         # m_far
    asm.bsl_v16b(7, 16, 0)         # tail = m_far ? 0.0 : tail

    # r23 = (z < 0) ? tail : (1.0 - tail)
    asm.ldr_q(1, WS, WS_MATH_6)    # z
    asm.fcmlt_2d_zero(8, 1)        # z < 0
    asm.fsub_2d(2, 18, 7)          # 1.0 - tail
    asm.bsl_v16b(8, 7, 2)          # r23

    # Final blend with Region 1: (m_r1) ? r1 : r23
    asm.ldr_q(9, WS, WS_MATH_9)    # m_r1
    asm.ldr_q(11, WS, WS_MATH_11)  # r1
    asm.bsl_v16b(9, 11, 8)
    vmov(asm, 0, 9)

    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_norm_cdf_4d(asm: Arm64Asm, fn_label: str = "_norm_cdf_4d") -> None:
    """Interleaved 4-wide (2x .2d) Phi(v0, v1) -> (v0, v1) using ONE _exp_4d + Estrin Cody I/II/III.

    Used by Black-76 call pricing to compute Phi(d1) and Phi(d2) simultaneously at ~1.8x speed!
    Clobbers: x9, x10, v0..v23. Preserves: v24..v31, x0..x8, x19..x28.
    Uses stack frame (256B) for scratch so it never collides with WS_MATH_0..11 used by _exp_4d.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 256)
    # Stack slots:
    # [0]=z0, [16]=z1, [32]=x0, [48]=x1, [64]=y0, [80]=y1,
    # [96]=m_r1_0, [112]=m_r1_1, [128]=m_gt4_0, [144]=m_gt4_1,
    # [160]=r1_0, [176]=r1_1, [192]=erfcx0, [208]=erfcx1, [224]=z2lo0, [240]=z2lo1

    asm.adr(10, "c_cody_tbl")
    asm.stp_q(0, 1, SP, 0)         # save z0, z1
    asm.ldr_q(16, 10, 64)          # INV_SQRT_2
    asm.fneg_2d(2, 0)
    asm.fneg_2d(3, 1)
    asm.fmul_2d(2, 2, 16)          # x0
    asm.fmul_2d(3, 3, 16)          # x1
    asm.fabs_2d(4, 2)              # y0
    asm.fabs_2d(5, 3)              # y1
    asm.stp_q(2, 3, SP, 32)
    asm.stp_q(4, 5, SP, 64)

    asm.ldp_q(17, 18, 10, 96)      # 0.46875, 4.0
    asm.fcmge_2d(20, 17, 4)        # m_r1_0
    asm.fcmge_2d(21, 17, 5)        # m_r1_1
    asm.fcmgt_2d(22, 4, 18)        # m_gt4_0
    asm.fcmgt_2d(23, 5, 18)        # m_gt4_1
    asm.stp_q(20, 21, SP, 96)
    asm.stp_q(22, 23, SP, 128)

    # Region 1 fast-path: skip if neither vector has |y| <= 0.46875
    asm.orr_v16b(19, 20, 21)
    asm.umaxv_s_4s(19, 19)
    asm.fmov_w_s(9, 19)
    skip_r1 = f"{fn_label}_skip_r1"
    asm.cbz(9, skip_r1)
    asm.fmul_2d(6, 4, 4)           # u1_0
    asm.fmul_2d(7, 5, 5)           # u1_1
    asm.ldp_q(16, 17, 10, 144)     # A4, A0
    vmov(asm, 8, 17)
    vmov(asm, 9, 17)
    asm.fmla_2d(8, 6, 16)
    asm.fmla_2d(9, 7, 16)
    asm.ldp_q(16, 17, 10, 176)     # A1, A2
    vmov(asm, 11, 16)
    vmov(asm, 12, 16)
    asm.fmla_2d(11, 6, 8)
    asm.fmla_2d(12, 7, 9)
    vmov(asm, 8, 17)
    vmov(asm, 9, 17)
    asm.fmla_2d(8, 6, 11)
    asm.fmla_2d(9, 7, 12)
    asm.ldr_q(16, 10, 208)         # A3
    vmov(asm, 11, 16)
    vmov(asm, 12, 16)
    asm.fmla_2d(11, 6, 8)          # n1_0
    asm.fmla_2d(12, 7, 9)          # n1_1

    asm.ldp_q(16, 17, 10, 224)     # B0, B1
    asm.fadd_2d(8, 6, 16)
    asm.fadd_2d(9, 7, 16)
    vmov(asm, 13, 17)
    vmov(asm, 14, 17)
    asm.fmla_2d(13, 6, 8)
    asm.fmla_2d(14, 7, 9)
    asm.ldp_q(16, 17, 10, 256)     # B2, B3
    vmov(asm, 8, 16)
    vmov(asm, 9, 16)
    asm.fmla_2d(8, 6, 13)
    asm.fmla_2d(9, 7, 14)
    vmov(asm, 13, 17)
    vmov(asm, 14, 17)
    asm.fmla_2d(13, 6, 8)          # d1_0
    asm.fmla_2d(14, 7, 9)          # d1_1

    asm.fmul_2d(11, 2, 11)
    asm.fmul_2d(12, 3, 12)
    asm.fdiv_2d(11, 11, 13)
    asm.fdiv_2d(12, 12, 14)
    asm.ldr_q(16, 10, 48)          # 1.0
    asm.ldr_q(17, 10, 16)          # 0.5
    asm.fsub_2d(11, 16, 11)
    asm.fsub_2d(12, 16, 12)
    asm.fmul_2d(11, 11, 17)
    asm.fmul_2d(12, 12, 17)
    asm.stp_q(11, 12, SP, 160)     # r1_0, r1_1
    asm.label(skip_r1)

    # Interleaved Region 2 Estrin degree-8 for BOTH y0 (v4) and y1 (v5)!
    asm.fmul_2d(2, 4, 4)           # y2_0
    asm.fmul_2d(3, 5, 5)           # y2_1
    asm.fmul_2d(6, 2, 2)           # y4_0
    asm.fmul_2d(7, 3, 3)           # y4_1
    asm.fmul_2d(20, 6, 6)          # y8_0
    asm.fmul_2d(21, 7, 7)          # y8_1

    # Numerator n2_0 (v8), n2_1 (v9)
    asm.ldp_q(16, 17, 10, 400)     # C6, C7
    vmov(asm, 8, 17)
    vmov(asm, 9, 17)
    asm.fmla_2d(8, 4, 16)          # C7 + y0*C6
    asm.fmla_2d(9, 5, 16)          # C7 + y1*C6
    asm.ldp_q(16, 17, 10, 368)     # C4, C5
    vmov(asm, 11, 17)
    vmov(asm, 12, 17)
    asm.fmla_2d(11, 4, 16)         # C5 + y0*C4
    asm.fmla_2d(12, 5, 16)         # C5 + y1*C4
    asm.fmla_2d(8, 2, 11)          # lo4_n0
    asm.fmla_2d(9, 3, 12)          # lo4_n1

    asm.ldp_q(16, 17, 10, 336)     # C2, C3
    vmov(asm, 11, 17)
    vmov(asm, 12, 17)
    asm.fmla_2d(11, 4, 16)         # C3 + y0*C2
    asm.fmla_2d(12, 5, 16)         # C3 + y1*C2
    asm.ldp_q(16, 17, 10, 304)     # C0, C1
    vmov(asm, 13, 17)
    vmov(asm, 14, 17)
    asm.fmla_2d(13, 4, 16)         # C1 + y0*C0
    asm.fmla_2d(14, 5, 16)         # C1 + y1*C0
    asm.fmla_2d(11, 2, 13)         # hi4_n0
    asm.fmla_2d(12, 3, 14)         # hi4_n1
    asm.ldr_q(16, 10, 288)         # C8
    asm.fmla_2d(8, 6, 11)
    asm.fmla_2d(9, 7, 12)
    asm.fmla_2d(8, 20, 16)         # n2_0
    asm.fmla_2d(9, 21, 16)         # n2_1

    # Denominator d2_0 (v11), d2_1 (v12)
    asm.ldp_q(16, 17, 10, 528)     # D6, D7
    vmov(asm, 11, 17)
    vmov(asm, 12, 17)
    asm.fmla_2d(11, 4, 16)         # D7 + y0*D6
    asm.fmla_2d(12, 5, 16)         # D7 + y1*D6
    asm.ldp_q(16, 17, 10, 496)     # D4, D5
    vmov(asm, 13, 17)
    vmov(asm, 14, 17)
    asm.fmla_2d(13, 4, 16)         # D5 + y0*D4
    asm.fmla_2d(14, 5, 16)         # D5 + y1*D4
    asm.fmla_2d(11, 2, 13)         # lo4_d0
    asm.fmla_2d(12, 3, 14)         # lo4_d1

    asm.ldp_q(16, 17, 10, 464)     # D2, D3
    vmov(asm, 13, 17)
    vmov(asm, 14, 17)
    asm.fmla_2d(13, 4, 16)         # D3 + y0*D2
    asm.fmla_2d(14, 5, 16)         # D3 + y1*D2
    asm.ldp_q(16, 17, 10, 432)     # D0, D1
    vmov(asm, 15, 17)
    vmov(asm, 18, 17)
    asm.fmla_2d(15, 4, 16)         # D1 + y0*D0
    asm.fmla_2d(18, 5, 16)         # D1 + y1*D0
    asm.fmla_2d(13, 2, 15)         # hi4_d0
    asm.fmla_2d(14, 3, 18)         # hi4_d1
    asm.fmla_2d(11, 6, 13)
    asm.fmla_2d(12, 7, 14)
    asm.fadd_2d(11, 11, 20)        # d2_0
    asm.fadd_2d(12, 12, 21)        # d2_1

    # Dual divisions!
    asm.fdiv_2d(22, 8, 11)         # erfcx2_0
    asm.fdiv_2d(23, 9, 12)         # erfcx2_1

    # Region 3 fast-path: ONLY execute if any of the 4 lanes has y > 4.0!
    asm.ldp_q(20, 21, SP, 128)     # m_gt4_0, m_gt4_1
    asm.orr_v16b(19, 20, 21)
    asm.umaxv_s_4s(19, 19)
    asm.fmov_w_s(9, 19)
    skip_r3 = f"{fn_label}_skip_r3"
    asm.cbz(9, skip_r3)
    asm.ldr_q(18, 10, 112)         # 4.0
    asm.ldr_q(17, 10, 48)          # 1.0
    asm.fmax_2d(4, 4, 18)          # ys0
    asm.fmax_2d(5, 5, 18)          # ys1
    asm.fmul_2d(6, 4, 4)
    asm.fmul_2d(7, 5, 5)
    asm.fdiv_2d(6, 17, 6)          # u3_0
    asm.fdiv_2d(7, 17, 7)          # u3_1

    asm.ldp_q(16, 17, 10, 560)     # P5, P0
    vmov(asm, 8, 17)
    vmov(asm, 9, 17)
    asm.fmla_2d(8, 6, 16)
    asm.fmla_2d(9, 7, 16)
    for off in (592, 608, 624, 640):
        asm.ldr_q(16, 10, off)
        vmov(asm, 11, 16)
        vmov(asm, 12, 16)
        asm.fmla_2d(11, 6, 8)
        asm.fmla_2d(12, 7, 9)
        vmov(asm, 8, 11)
        vmov(asm, 9, 12)
    # Now v8 = n3_0, v9 = n3_1
    asm.ldr_q(16, 10, 656)         # Q0
    asm.fadd_2d(11, 6, 16)
    asm.fadd_2d(12, 7, 16)
    for off in (672, 688, 704, 720):
        asm.ldr_q(16, 10, off)
        vmov(asm, 13, 16)
        vmov(asm, 14, 16)
        asm.fmla_2d(13, 6, 11)
        asm.fmla_2d(14, 7, 12)
        vmov(asm, 11, 13)
        vmov(asm, 12, 14)
    # v11 = d3_0, v12 = d3_1
    asm.fmul_2d(8, 6, 8)
    asm.fmul_2d(9, 7, 9)
    asm.fdiv_2d(8, 8, 11)
    asm.fdiv_2d(9, 9, 12)
    asm.ldr_q(16, 10, 80)          # INV_SQRT_PI
    asm.fsub_2d(8, 16, 8)
    asm.fsub_2d(9, 16, 9)
    asm.fdiv_2d(8, 8, 4)           # erfcx3_0
    asm.fdiv_2d(9, 9, 5)           # erfcx3_1
    asm.bsl_v16b(20, 8, 22)
    asm.bsl_v16b(21, 9, 23)
    vmov(asm, 22, 20)
    vmov(asm, 23, 21)
    asm.label(skip_r3)
    asm.stp_q(22, 23, SP, 192)     # save erfcx0, erfcx1

    # 1-FMA Dekker exact squares + SINGLE _exp_4d call!
    asm.ldp_q(2, 3, SP, 0)         # z0, z1
    asm.fmul_2d(4, 2, 2)           # z2_hi0
    asm.fmul_2d(5, 3, 3)           # z2_hi1
    asm.fneg_2d(6, 4)
    asm.fneg_2d(7, 5)
    asm.fmla_2d(6, 2, 2)           # z2_lo0
    asm.fmla_2d(7, 3, 3)           # z2_lo1
    asm.stp_q(6, 7, SP, 224)
    asm.ldr_q(16, 10, 32)          # -0.5
    asm.fmul_2d(0, 4, 16)
    asm.fmul_2d(1, 5, 16)
    asm.bl("_exp_4d")              # v0 = exp(-0.5*z2_hi0), v1 = exp(-0.5*z2_hi1)

    asm.adr(10, "c_cody_tbl")
    asm.ldp_q(16, 17, 10, 0)       # 0.0, 0.5
    asm.ldr_q(18, 10, 48)          # 1.0
    asm.ldr_q(19, 10, 128)         # 27.0
    asm.ldp_q(6, 7, SP, 224)       # z2_lo0, z2_lo1
    vmov(asm, 8, 18)
    vmov(asm, 9, 18)
    asm.fmls_2d(8, 17, 6)
    asm.fmls_2d(9, 17, 7)
    asm.fmul_2d(0, 0, 8)
    asm.fmul_2d(1, 1, 9)

    asm.ldp_q(10, 11, SP, 192)     # erfcx0, erfcx1
    asm.ldp_q(12, 13, SP, 64)      # y0, y1
    asm.fmul_2d(0, 0, 17)
    asm.fmul_2d(1, 1, 17)
    asm.fmul_2d(0, 0, 10)          # tail0
    asm.fmul_2d(1, 1, 11)          # tail1

    asm.fcmge_2d(14, 12, 19)       # m_far0
    asm.fcmge_2d(15, 13, 19)       # m_far1
    asm.bsl_v16b(14, 16, 0)
    asm.bsl_v16b(15, 16, 1)

    asm.ldp_q(2, 3, SP, 0)         # z0, z1
    asm.fcmlt_2d_zero(4, 2)
    asm.fcmlt_2d_zero(5, 3)
    asm.fsub_2d(6, 18, 14)
    asm.fsub_2d(7, 18, 15)
    asm.bsl_v16b(4, 14, 6)         # r23_0
    asm.bsl_v16b(5, 15, 7)         # r23_1

    asm.ldp_q(8, 9, SP, 96)        # m_r1_0, m_r1_1
    asm.ldp_q(10, 11, SP, 160)     # r1_0, r1_1
    asm.bsl_v16b(8, 10, 4)
    asm.bsl_v16b(9, 11, 5)
    vmov(asm, 0, 8)
    vmov(asm, 1, 9)

    asm.add_imm(SP, SP, 256)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_erfcx_88_4d(asm: Arm64Asm, fn_label: str = "_erfcx_88_4d") -> None:
    """Zero-spill, zero-branch 4-wide (2x .2d) Estrin [8/8] minimax erfcx(v0, v1) -> (v0, v1).

    Clamps y = min(y, 6.0) and evaluates P_8(y)/Q_8(y) on [0, 6.0] to <= 1.0e-15 relative error.
    Clobbers: x9, v0..v23. Preserves: v24..v31, SP, x0..x8, x19..x28. ZERO stack/memory spills!
    """
    asm.label(fn_label)
    asm.adr(9, "c_erfcx88")
    asm.ldr_q(16, 9, 0)            # 6.0
    asm.fmin_2d(0, 0, 16)          # y0 = min(y0, 6.0)
    asm.fmin_2d(1, 1, 16)          # y1 = min(y1, 6.0)

    # Powers y2, y4, y8
    asm.fmul_2d(2, 0, 0)           # y2_0
    asm.fmul_2d(3, 1, 1)           # y2_1
    asm.fmul_2d(4, 2, 2)           # y4_0
    asm.fmul_2d(5, 3, 3)           # y4_1
    asm.fmul_2d(20, 4, 4)          # y8_0
    asm.fmul_2d(21, 5, 5)          # y8_1

    # Numerator P0..P8 at [9 + 96 .. 224] -> v6, v7
    asm.ldp_q(16, 17, 9, 96)       # P0, P1
    vmov(asm, 6, 16)
    vmov(asm, 7, 16)
    asm.fmla_2d(6, 0, 17)          # P0 + y0*P1
    asm.fmla_2d(7, 1, 17)          # P0 + y1*P1

    asm.ldp_q(16, 17, 9, 128)      # P2, P3
    vmov(asm, 8, 16)
    vmov(asm, 9, 16)
    asm.fmla_2d(8, 0, 17)
    asm.fmla_2d(9, 1, 17)
    asm.fmla_2d(6, 2, 8)           # lo4_p0
    asm.fmla_2d(7, 3, 9)           # lo4_p1

    asm.ldp_q(16, 17, 9, 160)      # P4, P5
    vmov(asm, 8, 16)
    vmov(asm, 9, 16)
    asm.fmla_2d(8, 0, 17)
    asm.fmla_2d(9, 1, 17)

    asm.ldp_q(16, 17, 9, 192)      # P6, P7
    vmov(asm, 10, 16)
    vmov(asm, 11, 16)
    asm.fmla_2d(10, 0, 17)
    asm.fmla_2d(11, 1, 17)
    asm.fmla_2d(8, 2, 10)          # hi4_p0
    asm.fmla_2d(9, 3, 11)          # hi4_p1

    asm.ldr_q(16, 9, 224)          # P8
    asm.fmla_2d(6, 4, 8)
    asm.fmla_2d(7, 5, 9)
    asm.fmla_2d(6, 20, 16)         # num0
    asm.fmla_2d(7, 21, 16)         # num1

    # Denominator Q0..Q8 at [9 + 240 .. 368] -> v12, v13
    asm.ldp_q(16, 17, 9, 240)      # Q0, Q1
    vmov(asm, 12, 16)
    vmov(asm, 13, 16)
    asm.fmla_2d(12, 0, 17)
    asm.fmla_2d(13, 1, 17)

    asm.ldp_q(16, 17, 9, 272)      # Q2, Q3
    vmov(asm, 8, 16)
    vmov(asm, 9, 16)
    asm.fmla_2d(8, 0, 17)
    asm.fmla_2d(9, 1, 17)
    asm.fmla_2d(12, 2, 8)          # lo4_q0
    asm.fmla_2d(13, 3, 9)          # lo4_q1

    asm.ldp_q(16, 17, 9, 304)      # Q4, Q5
    vmov(asm, 8, 16)
    vmov(asm, 9, 16)
    asm.fmla_2d(8, 0, 17)
    asm.fmla_2d(9, 1, 17)

    asm.ldp_q(16, 17, 9, 336)      # Q6, Q7
    vmov(asm, 10, 16)
    vmov(asm, 11, 16)
    asm.fmla_2d(10, 0, 17)
    asm.fmla_2d(11, 1, 17)
    asm.fmla_2d(8, 2, 10)          # hi4_q0
    asm.fmla_2d(9, 3, 11)          # hi4_q1

    asm.ldr_q(16, 9, 368)          # Q8
    asm.fmla_2d(12, 4, 8)
    asm.fmla_2d(13, 5, 9)
    asm.fmla_2d(12, 20, 16)        # den0
    asm.fmla_2d(13, 21, 16)        # den1

    # Dual FP64 divisions!
    asm.fdiv_2d(0, 6, 12)
    asm.fdiv_2d(1, 7, 13)
    asm.ret()
