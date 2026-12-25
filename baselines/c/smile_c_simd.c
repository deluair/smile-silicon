/* 100% Fair Matched NEON-C SIMD baseline for smile-silicon.
 * Compiled with: clang -O3 -mcpu=native -Wall -Wextra -Werror -lm
 * Mirrors EVERY algorithmic optimization of dist/smile_arm64:
 *   1. 4-node (2x float64x2_t) interleaved Albrecher Little Trap 160-pt Kahl-Jäckel CF
 *   2. 4-strike blocked, 8-accumulator contraction in Stage B
 *   3. Single-exp + zero-branch [8/8] minimax erfcx Black-76 control variate & BS-76 pricer
 *   4. Precomputed SABR Jacobian invariants (y, fk_pow, a_den) hoisted once per strike pair
 *   5. Vectorized NEON RMSE + max-error + negative-price guard in Mode 2
 *   6. Matched pre-touched buffers outside CNTVCT_EL0 timing + strict negative-vol/zero-weight guards
 */

#include "smile_io.h"
#include "smile_quadrature.h"

#if defined(__aarch64__)
#include <arm_neon.h>

static inline int is_finite_le0(double x) {
    return is_finite_f64(x) && x <= 0.0;
}

static inline int is_finite_lt0(double x) {
    return is_finite_f64(x) && x < 0.0;
}

static inline int check_vec_pos_finite(float64x2_t v) {
    double a = vgetq_lane_f64(v, 0);
    double b = vgetq_lane_f64(v, 1);
    if (is_finite_le0(a) || is_finite_le0(b)) return 0;
    return 1;
}

static inline int check_vec_ge0_finite(float64x2_t v) {
    double a = vgetq_lane_f64(v, 0);
    double b = vgetq_lane_f64(v, 1);
    if (is_finite_lt0(a) || is_finite_lt0(b)) return 0;
    return 1;
}

static inline float64x2_t neon_exp_2d(float64x2_t x) {
    const float64x2_t lo = vdupq_n_f64(-746.0);
    const float64x2_t hi = vdupq_n_f64(709.782712893384);
    const float64x2_t inv_ln2 = vdupq_n_f64(1.4426950408889634073599246810019);
    const float64x2_t ln2_hi = vdupq_n_f64(0.6931471803691238);
    const float64x2_t ln2_lo = vdupq_n_f64(1.9082149292705877e-10);
    const float64x2_t zero = vdupq_n_f64(0.0);

    uint64x2_t m_under = vcltq_f64(x, lo);
    uint64x2_t m_over = vcgtq_f64(x, hi);
    float64x2_t xc = vminq_f64(vmaxq_f64(x, lo), hi);

    float64x2_t kf = vrndnq_f64(vmulq_f64(xc, inv_ln2));
    int64x2_t ki = vcvtnq_s64_f64(vmulq_f64(xc, inv_ln2));
    float64x2_t r = vfmsq_f64(vfmsq_f64(xc, kf, ln2_hi), kf, ln2_lo);

    float64x2_t r2 = vmulq_f64(r, r);
    float64x2_t r4 = vmulq_f64(r2, r2);
    float64x2_t r8 = vmulq_f64(r4, r4);

    float64x2_t p01 = vfmaq_f64(vdupq_n_f64(1.0), r, vdupq_n_f64(1.0));
    float64x2_t p23 = vfmaq_f64(vdupq_n_f64(0.5), r, vdupq_n_f64(1.0 / 6.0));
    float64x2_t p45 = vfmaq_f64(vdupq_n_f64(1.0 / 24.0), r, vdupq_n_f64(1.0 / 120.0));
    float64x2_t p67 = vfmaq_f64(vdupq_n_f64(1.0 / 720.0), r, vdupq_n_f64(1.0 / 5040.0));
    float64x2_t p89 = vfmaq_f64(vdupq_n_f64(1.0 / 40320.0), r, vdupq_n_f64(1.0 / 362880.0));
    float64x2_t p1011 = vfmaq_f64(vdupq_n_f64(1.0 / 3628800.0), r, vdupq_n_f64(1.0 / 39916800.0));
    float64x2_t p1213 = vfmaq_f64(vdupq_n_f64(1.0 / 479001600.0), r, vdupq_n_f64(1.0 / 6227020800.0));

    float64x2_t q0 = vfmaq_f64(p01, r2, p23);
    float64x2_t q1 = vfmaq_f64(p45, r2, p67);
    float64x2_t q2 = vfmaq_f64(p89, r2, p1011);
    float64x2_t s0 = vfmaq_f64(q0, r4, q1);
    float64x2_t s1 = vfmaq_f64(q2, r4, p1213);
    float64x2_t poly = vfmaq_f64(s0, r8, s1);

    int64x2_t k1 = vshrq_n_s64(ki, 1);
    int64x2_t k2 = vsubq_s64(ki, k1);
    int64x2_t bias = vdupq_n_s64(1023);
    float64x2_t sc1 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k1, bias), 52));
    float64x2_t sc2 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k2, bias), 52));
    float64x2_t res = vmulq_f64(vmulq_f64(poly, sc1), sc2);
    res = vbslq_f64(m_under, zero, res);
    res = vbslq_f64(m_over, vreinterpretq_f64_u64(vdupq_n_u64(0x7FF0000000000000ULL)), res);
    return res;
}

static inline void neon_exp_4d(float64x2_t x0, float64x2_t x1, float64x2_t *restrict o0, float64x2_t *restrict o1) {
    *o0 = neon_exp_2d(x0);
    *o1 = neon_exp_2d(x1);
}

static inline float64x2_t neon_ln_2d(float64x2_t x) {
    const float64x2_t zero = vdupq_n_f64(0.0);
    const float64x2_t one = vdupq_n_f64(1.0);
    const float64x2_t dbl_min = vreinterpretq_f64_u64(vdupq_n_u64(0x0010000000000000ULL));
    const float64x2_t scale54 = vdupq_n_f64((double)(1ULL << 54));
    const float64x2_t sub54 = vdupq_n_f64(54.0);
    const float64x2_t ln2 = vdupq_n_f64(0.69314718055994530941723212145818);

    uint64x2_t m_neg = vcltq_f64(x, zero);
    uint64x2_t m_zero = vceqq_f64(x, zero);
    uint64x2_t m_sub = vcltq_f64(x, dbl_min);

    float64x2_t xs = vbslq_f64(m_sub, vmulq_f64(x, scale54), x);
    float64x2_t exp_adj = vbslq_f64(m_sub, sub54, zero);

    int64x2_t ix = vreinterpretq_s64_f64(xs);
    int64x2_t sq_half = vdupq_n_s64(0x3FE6A09E667F3BCDLL);
    int64x2_t diff = vsubq_s64(ix, sq_half);
    int64x2_t e_int = vshrq_n_s64(diff, 52);
    int64x2_t m_bits = vsubq_s64(ix, vshlq_n_s64(e_int, 52));
    float64x2_t m = vreinterpretq_f64_s64(m_bits);
    float64x2_t ef = vsubq_f64(vcvtq_f64_s64(e_int), exp_adj);

    float64x2_t s = vdivq_f64(vsubq_f64(m, one), vaddq_f64(m, one));
    float64x2_t s2 = vmulq_f64(s, s);
    float64x2_t s4 = vmulq_f64(s2, s2);
    float64x2_t s8 = vmulq_f64(s4, s4);

    float64x2_t p01 = vfmaq_f64(vdupq_n_f64(2.0), s2, vdupq_n_f64(2.0 / 3.0));
    float64x2_t p23 = vfmaq_f64(vdupq_n_f64(2.0 / 5.0), s2, vdupq_n_f64(2.0 / 7.0));
    float64x2_t p45 = vfmaq_f64(vdupq_n_f64(2.0 / 9.0), s2, vdupq_n_f64(2.0 / 11.0));
    float64x2_t p67 = vfmaq_f64(vdupq_n_f64(2.0 / 13.0), s2, vdupq_n_f64(2.0 / 15.0));
    float64x2_t p89 = vfmaq_f64(vdupq_n_f64(2.0 / 17.0), s2, vdupq_n_f64(2.0 / 19.0));

    float64x2_t q0 = vfmaq_f64(p01, s4, p23);
    float64x2_t q1 = vfmaq_f64(p45, s4, p67);
    float64x2_t poly = vfmaq_f64(vfmaq_f64(q0, s8, q1), vmulq_f64(s8, s8), p89);
    float64x2_t res = vfmaq_f64(vmulq_f64(s, poly), ef, ln2);

    res = vbslq_f64(m_zero, vreinterpretq_f64_u64(vdupq_n_u64(0xFFF0000000000000ULL)), res);
    res = vbslq_f64(m_neg, vreinterpretq_f64_u64(vdupq_n_u64(0x7FF8000000000000ULL)), res);
    return res;
}

static inline void neon_ln_4d(float64x2_t x0, float64x2_t x1, float64x2_t *restrict o0, float64x2_t *restrict o1) {
    *o0 = neon_ln_2d(x0);
    *o1 = neon_ln_2d(x1);
}

static inline void neon_sincos_2d(float64x2_t x, float64x2_t *restrict out_s, float64x2_t *restrict out_c) {
    const float64x2_t inv_pi2 = vdupq_n_f64(0.63661977236758134307553505349006);
    const float64x2_t p2_hi = vdupq_n_f64(1.57079631090164185e+00);
    const float64x2_t p2_mid = vdupq_n_f64(1.58932547122958567e-08);
    const float64x2_t p2_lo = vdupq_n_f64(6.12323399573676604e-17);

    float64x2_t qf = vrndnq_f64(vmulq_f64(x, inv_pi2));
    int64x2_t qi = vcvtnq_s64_f64(vmulq_f64(x, inv_pi2));
    float64x2_t r = vfmsq_f64(vfmsq_f64(vfmsq_f64(x, qf, p2_hi), qf, p2_mid), qf, p2_lo);

    float64x2_t r2 = vmulq_f64(r, r);
    float64x2_t r4 = vmulq_f64(r2, r2);
    float64x2_t r8 = vmulq_f64(r4, r4);

    float64x2_t sp0 = vfmaq_f64(vdupq_n_f64(1.0), r2, vdupq_n_f64(-1.0 / 6.0));
    float64x2_t sp1 = vfmaq_f64(vdupq_n_f64(1.0 / 120.0), r2, vdupq_n_f64(-1.0 / 5040.0));
    float64x2_t sp2 = vfmaq_f64(vdupq_n_f64(1.0 / 362880.0), r2, vdupq_n_f64(-1.0 / 39916800.0));
    float64x2_t sp3 = vfmaq_f64(vdupq_n_f64(1.0 / 6227020800.0), r2, vdupq_n_f64(-1.0 / 1307674368000.0));
    float64x2_t sr = vmulq_f64(r, vfmaq_f64(vfmaq_f64(sp0, r4, sp1), r8, vfmaq_f64(sp2, r4, sp3)));

    float64x2_t cp0 = vfmaq_f64(vdupq_n_f64(1.0), r2, vdupq_n_f64(-0.5));
    float64x2_t cp1 = vfmaq_f64(vdupq_n_f64(1.0 / 24.0), r2, vdupq_n_f64(-1.0 / 720.0));
    float64x2_t cp2 = vfmaq_f64(vdupq_n_f64(1.0 / 40320.0), r2, vdupq_n_f64(-1.0 / 3628800.0));
    float64x2_t cp3 = vfmaq_f64(vdupq_n_f64(1.0 / 479001600.0), r2, vdupq_n_f64(-1.0 / 87178291200.0));
    float64x2_t cr = vfmaq_f64(vfmaq_f64(vfmaq_f64(cp0, r4, cp1), r8, vfmaq_f64(cp2, r4, cp3)),
                               vmulq_f64(r8, r8), vdupq_n_f64(1.0 / 20922789888000.0));

    uint64x2_t bit0 = vtstq_u64(vreinterpretq_u64_s64(qi), vdupq_n_u64(1ULL));
    uint64x2_t bit1 = vtstq_u64(vreinterpretq_u64_s64(qi), vdupq_n_u64(2ULL));
    uint64x2_t sign_bit = vdupq_n_u64(0x8000000000000000ULL);

    float64x2_t s_sw = vbslq_f64(bit0, cr, sr);
    float64x2_t c_sw = vbslq_f64(bit0, vnegq_f64(sr), cr);
    uint64x2_t flip = vandq_u64(bit1, sign_bit);
    *out_s = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(s_sw), flip));
    *out_c = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(c_sw), flip));
}

static inline void neon_sincos_4d(
    float64x2_t x0, float64x2_t x1,
    float64x2_t *restrict s0, float64x2_t *restrict c0, float64x2_t *restrict s1, float64x2_t *restrict c1
) {
    neon_sincos_2d(x0, s0, c0);
    neon_sincos_2d(x1, s1, c1);
}

static inline float64x2_t neon_atan2_2d(float64x2_t y, float64x2_t x) {
    const float64x2_t zero = vdupq_n_f64(0.0);
    const float64x2_t one = vdupq_n_f64(1.0);
    const float64x2_t t_pi8 = vdupq_n_f64(0.41421356237309504880168872420970);
    const float64x2_t pi4 = vdupq_n_f64(0.78539816339744830961566084581988);
    const float64x2_t pi2 = vdupq_n_f64(1.57079632679489661923132169163975);
    const float64x2_t pi = vdupq_n_f64(3.14159265358979323846264338327950);

    /* Use IEEE-754 sign bits so atan2(-0.0, -1.0) == -pi */
    uint64x2_t sx = vreinterpretq_u64_s64(vshrq_n_s64(vreinterpretq_s64_f64(x), 63));
    uint64x2_t sy = vreinterpretq_u64_s64(vshrq_n_s64(vreinterpretq_s64_f64(y), 63));

    float64x2_t ax = vabsq_f64(x);
    float64x2_t ay = vabsq_f64(y);
    uint64x2_t swapped = vcgtq_f64(ay, ax);
    float64x2_t num = vbslq_f64(swapped, ax, ay);
    float64x2_t den = vbslq_f64(swapped, ay, ax);
    uint64x2_t den_z = vceqq_f64(den, zero);
    float64x2_t t = vbslq_f64(den_z, zero, vdivq_f64(num, vbslq_f64(den_z, one, den)));

    uint64x2_t mid = vcgtq_f64(t, t_pi8);
    float64x2_t z = vbslq_f64(mid, vdivq_f64(vsubq_f64(t, one), vaddq_f64(t, one)), t);
    float64x2_t u = vmulq_f64(z, z);
    float64x2_t u2 = vmulq_f64(u, u);
    float64x2_t u4 = vmulq_f64(u2, u2);
    float64x2_t u8 = vmulq_f64(u4, u4);

    float64x2_t p0 = vfmaq_f64(vdupq_n_f64(1.0), u, vdupq_n_f64(-0.3333333333333312));
    float64x2_t p1 = vfmaq_f64(vdupq_n_f64(0.19999999999940893), u, vdupq_n_f64(-0.14285714279250245));
    float64x2_t p2 = vfmaq_f64(vdupq_n_f64(0.11111110744919658), u, vdupq_n_f64(-0.09090896809064027));
    float64x2_t p3 = vfmaq_f64(vdupq_n_f64(0.07692045330902225), u, vdupq_n_f64(-0.06662951813629191));
    float64x2_t p4 = vfmaq_f64(vdupq_n_f64(0.05846878297330872), u, vdupq_n_f64(-0.05035102456601551));
    float64x2_t p5 = vfmaq_f64(vdupq_n_f64(0.037965257453865926), u, vdupq_n_f64(-0.017805397205419436));

    float64x2_t poly = vfmaq_f64(vfmaq_f64(vfmaq_f64(p0, u2, p1), u4, vfmaq_f64(p2, u2, p3)),
                                 u8, vfmaq_f64(p4, u2, p5));
    float64x2_t a = vmulq_f64(z, poly);
    a = vbslq_f64(mid, vaddq_f64(pi4, a), a);
    a = vbslq_f64(swapped, vsubq_f64(pi2, a), a);
    a = vbslq_f64(sx, vsubq_f64(pi, a), a);
    a = vbslq_f64(sy, vnegq_f64(a), a);
    return a;
}

static inline void neon_atan2_4d(
    float64x2_t y0, float64x2_t x0, float64x2_t y1, float64x2_t x1,
    float64x2_t *restrict o0, float64x2_t *restrict o1
) {
    *o0 = neon_atan2_2d(y0, x0);
    *o1 = neon_atan2_2d(y1, x1);
}

static inline float64x2_t neon_erfcx_88_2d(float64x2_t y) {
    y = vminq_f64(y, vdupq_n_f64(6.0));
    float64x2_t y2 = vmulq_f64(y, y);
    float64x2_t y4 = vmulq_f64(y2, y2);
    float64x2_t y8 = vmulq_f64(y4, y4);

    float64x2_t p01 = vfmaq_f64(vdupq_n_f64(0.9999999999999998), y, vdupq_n_f64(1.6672315934673603));
    float64x2_t p23 = vfmaq_f64(vdupq_n_f64(1.3904258844480892), y, vdupq_n_f64(0.7151780640843728));
    float64x2_t p45 = vfmaq_f64(vdupq_n_f64(0.24155957764438413), y, vdupq_n_f64(0.053275335960641226));
    float64x2_t p67 = vfmaq_f64(vdupq_n_f64(0.007114198775552035), y, vdupq_n_f64(0.00044729581963082773));
    float64x2_t num = vfmaq_f64(vfmaq_f64(vfmaq_f64(p01, y2, p23), y4, vfmaq_f64(p45, y2, p67)),
                                y8, vdupq_n_f64(1.121938400760385e-11));

    float64x2_t q01 = vfmaq_f64(vdupq_n_f64(1.0), y, vdupq_n_f64(2.795610760562809));
    float64x2_t q23 = vfmaq_f64(vdupq_n_f64(3.5449348259779514), y, vdupq_n_f64(2.671850687884005));
    float64x2_t q45 = vfmaq_f64(vdupq_n_f64(1.3144913668892133), y, vdupq_n_f64(0.4344521214375822));
    float64x2_t q67 = vfmaq_f64(vdupq_n_f64(0.09482497021009025), y, vdupq_n_f64(0.012609559814944625));
    float64x2_t den = vfmaq_f64(vfmaq_f64(vfmaq_f64(q01, y2, q23), y4, vfmaq_f64(q45, y2, q67)),
                                y8, vdupq_n_f64(0.000792812302965745));
    return vdivq_f64(num, den);
}

static inline float64x2_t neon_norm_cdf_2d(float64x2_t z) {
    const float64x2_t zero = vdupq_n_f64(0.0);
    const float64x2_t half = vdupq_n_f64(0.5);
    const float64x2_t one = vdupq_n_f64(1.0);
    const float64x2_t inv_sq2 = vdupq_n_f64(0.70710678118654752440084436210485);
    const float64x2_t inv_sqpi = vdupq_n_f64(0.56418958354775628694807945156077);

    float64x2_t x = vmulq_f64(vnegq_f64(z), inv_sq2);
    float64x2_t y = vabsq_f64(x);

    float64x2_t u1 = vmulq_f64(y, y);
    float64x2_t n1 = vfmaq_f64(vdupq_n_f64(3.16112374387056560e00), u1, vdupq_n_f64(1.85777706184603153e-1));
    n1 = vfmaq_f64(vdupq_n_f64(1.13864154151050156e02), u1, n1);
    n1 = vfmaq_f64(vdupq_n_f64(3.77485237685302021e02), u1, n1);
    n1 = vfmaq_f64(vdupq_n_f64(3.20937758913846947e03), u1, n1);
    float64x2_t d1 = vaddq_f64(u1, vdupq_n_f64(2.36012909523441209e01));
    d1 = vfmaq_f64(vdupq_n_f64(2.44024637934444173e02), u1, d1);
    d1 = vfmaq_f64(vdupq_n_f64(1.28261652607737228e03), u1, d1);
    d1 = vfmaq_f64(vdupq_n_f64(2.84423683343917062e03), u1, d1);
    float64x2_t r1 = vmulq_f64(half, vsubq_f64(one, vdivq_f64(vmulq_f64(x, n1), d1)));

    float64x2_t n2 = vfmaq_f64(vdupq_n_f64(5.64188496988670089e-1), y, vdupq_n_f64(2.15311535474403846e-8));
    n2 = vfmaq_f64(vdupq_n_f64(8.88314979438837594e00), y, n2);
    n2 = vfmaq_f64(vdupq_n_f64(6.61191906371416295e01), y, n2);
    n2 = vfmaq_f64(vdupq_n_f64(2.98635138197400131e02), y, n2);
    n2 = vfmaq_f64(vdupq_n_f64(8.81952221241769090e02), y, n2);
    n2 = vfmaq_f64(vdupq_n_f64(1.71204761263407058e03), y, n2);
    n2 = vfmaq_f64(vdupq_n_f64(2.05107837782607147e03), y, n2);
    n2 = vfmaq_f64(vdupq_n_f64(1.23033935479799725e03), y, n2);
    float64x2_t d2 = vaddq_f64(y, vdupq_n_f64(1.57449261107098347e01));
    d2 = vfmaq_f64(vdupq_n_f64(1.17693950891312499e02), y, d2);
    d2 = vfmaq_f64(vdupq_n_f64(5.37181101862009858e02), y, d2);
    d2 = vfmaq_f64(vdupq_n_f64(1.62138957456669019e03), y, d2);
    d2 = vfmaq_f64(vdupq_n_f64(3.29079923573345963e03), y, d2);
    d2 = vfmaq_f64(vdupq_n_f64(4.36261909014324716e03), y, d2);
    d2 = vfmaq_f64(vdupq_n_f64(3.43936767414372164e03), y, d2);
    d2 = vfmaq_f64(vdupq_n_f64(1.23033935480374942e03), y, d2);
    float64x2_t erfcx2 = vdivq_f64(n2, d2);

    float64x2_t ys = vmaxq_f64(y, vdupq_n_f64(4.0));
    float64x2_t u3 = vdivq_f64(one, vmulq_f64(ys, ys));
    float64x2_t n3 = vfmaq_f64(vdupq_n_f64(3.05326634961232344e-1), u3, vdupq_n_f64(1.63153871373020978e-2));
    n3 = vfmaq_f64(vdupq_n_f64(3.60344899949804439e-1), u3, n3);
    n3 = vfmaq_f64(vdupq_n_f64(1.25781726111229246e-1), u3, n3);
    n3 = vfmaq_f64(vdupq_n_f64(1.60837851487422766e-2), u3, n3);
    n3 = vfmaq_f64(vdupq_n_f64(6.58749161529837803e-4), u3, n3);
    float64x2_t d3 = vaddq_f64(u3, vdupq_n_f64(2.56852019228982242e00));
    d3 = vfmaq_f64(vdupq_n_f64(1.87295284992346047e00), u3, d3);
    d3 = vfmaq_f64(vdupq_n_f64(5.27905102951428412e-1), u3, d3);
    d3 = vfmaq_f64(vdupq_n_f64(6.05183413124413191e-2), u3, d3);
    d3 = vfmaq_f64(vdupq_n_f64(2.33520497626869185e-3), u3, d3);
    float64x2_t erfcx3 = vdivq_f64(vsubq_f64(inv_sqpi, vdivq_f64(vmulq_f64(u3, n3), d3)), ys);

    uint64x2_t m_r1 = vcleq_f64(y, vdupq_n_f64(0.46875));
    uint64x2_t m_r2 = vcleq_f64(y, vdupq_n_f64(4.0));
    uint64x2_t m_far = vcgeq_f64(y, vdupq_n_f64(27.0));

    float64x2_t erfcx_v = vbslq_f64(m_r2, erfcx2, erfcx3);
    float64x2_t z2_hi = vmulq_f64(z, z);
    float64x2_t z2_lo = vfmaq_f64(vnegq_f64(z2_hi), z, z);
    float64x2_t exp_hz2 = vmulq_f64(neon_exp_2d(vmulq_f64(vdupq_n_f64(-0.5), z2_hi)),
                                    vfmsq_f64(one, half, z2_lo));
    float64x2_t tail = vmulq_f64(vmulq_f64(half, exp_hz2), erfcx_v);
    tail = vbslq_f64(m_far, zero, tail);

    uint64x2_t z_neg = vcltq_f64(z, zero);
    float64x2_t r23 = vbslq_f64(z_neg, tail, vsubq_f64(one, tail));
    return vbslq_f64(m_r1, r1, r23);
}

/* Single-exp + zero-branch [8/8] minimax erfcx Black-76 call price (matched to ARM64!) */
static inline float64x2_t bs76_call_erfcx_2d(
    float64x2_t F, float64x2_t K, float64x2_t df, float64x2_t d1, float64x2_t d2, float64x2_t E1
) {
    const float64x2_t zero = vdupq_n_f64(0.0);
    const float64x2_t half = vdupq_n_f64(0.5);
    const float64x2_t inv_sq2 = vdupq_n_f64(0.70710678118654752440084436210485);

    float64x2_t ex1 = neon_erfcx_88_2d(vmulq_f64(vabsq_f64(d1), inv_sq2));
    float64x2_t ex2 = neon_erfcx_88_2d(vmulq_f64(vabsq_f64(d2), inv_sq2));

    float64x2_t base = vsubq_f64(vbslq_f64(vcgtq_f64(d1, zero), F, zero),
                                 vbslq_f64(vcgtq_f64(d2, zero), K, zero));
    float64x2_t s1 = vbslq_f64(vcltq_f64(d1, zero), ex1, vnegq_f64(ex1));
    float64x2_t s2 = vbslq_f64(vcltq_f64(d2, zero), vnegq_f64(ex2), ex2);
    return vmulq_f64(df, vfmaq_f64(base, vmulq_f64(vmulq_f64(half, E1), F), vaddq_f64(s1, s2)));
}

static inline float64x2_t bs76_call_2d(
    float64x2_t F, float64x2_t K, float64x2_t sqrtT, float64x2_t df, float64x2_t sigma
) {
    float64x2_t s = vmulq_f64(sigma, sqrtT);
    float64x2_t half_s2 = vmulq_f64(vdupq_n_f64(0.5), vmulq_f64(s, s));
    float64x2_t d1 = vdivq_f64(vaddq_f64(neon_ln_2d(vdivq_f64(F, K)), half_s2), s);
    float64x2_t d2 = vsubq_f64(d1, s);
    float64x2_t E1 = neon_exp_2d(vmulq_f64(vdupq_n_f64(-0.5), vmulq_f64(d1, d1)));
    return bs76_call_erfcx_2d(F, K, df, d1, d2, E1);
}

static inline float64x2_t sabr_hagan_iv_precomp_2d(
    float64x2_t y, float64x2_t fk_pow, float64x2_t a_den, float64x2_t T,
    float64x2_t alpha, float64x2_t beta, float64x2_t rho, float64x2_t nu
) {
    const float64x2_t one = vdupq_n_f64(1.0);
    const float64x2_t two = vdupq_n_f64(2.0);
    float64x2_t omb = vsubq_f64(one, beta);
    float64x2_t omb2 = vmulq_f64(omb, omb);

    float64x2_t z = vmulq_f64(vmulq_f64(vdivq_f64(nu, alpha), fk_pow), y);
    float64x2_t sq = vsqrtq_f64(vfmaq_f64(vfmsq_f64(one, vmulq_f64(two, rho), z), z, z));
    float64x2_t omr = vsubq_f64(one, rho);
    float64x2_t sqp1 = vaddq_f64(sq, one);
    float64x2_t wz = vdivq_f64(
        vfmaq_f64(vmulq_f64(two, omr), z, vaddq_f64(one, vdivq_f64(vsubq_f64(z, vmulq_f64(two, rho)), sqp1))),
        vmulq_f64(omr, sqp1)
    );
    float64x2_t w = vmulq_f64(z, wz);
    uint64x2_t m_small = vcltq_f64(vabsq_f64(w), vdupq_n_f64(0.15));

    float64x2_t two_pw = vaddq_f64(two, w);
    float64x2_t s = vdivq_f64(w, two_pw);
    float64x2_t s2 = vmulq_f64(s, s);
    float64x2_t poly = vfmaq_f64(vdupq_n_f64(1.0 / 9.0), s2, vdupq_n_f64(1.0 / 11.0));
    poly = vfmaq_f64(vdupq_n_f64(1.0 / 7.0), s2, poly);
    poly = vfmaq_f64(vdupq_n_f64(1.0 / 5.0), s2, poly);
    poly = vfmaq_f64(vdupq_n_f64(1.0 / 3.0), s2, poly);
    poly = vfmaq_f64(one, s2, poly);
    float64x2_t zx_small = vdivq_f64(two_pw, vmulq_f64(vmulq_f64(two, wz), poly));

    float64x2_t arg = vdivq_f64(vsubq_f64(vaddq_f64(sq, z), rho), omr);
    float64x2_t xz = neon_ln_2d(arg);
    float64x2_t zx_reg = vdivq_f64(z, vbslq_f64(m_small, one, xz));
    float64x2_t z_over_x = vbslq_f64(m_small, zx_small, zx_reg);

    float64x2_t a_over_fk = vdivq_f64(alpha, fk_pow);
    float64x2_t r2 = vmulq_f64(rho, rho);
    float64x2_t c1 = vmulq_f64(vmulq_f64(vmulq_f64(a_over_fk, a_over_fk), omb2), vdupq_n_f64(1.0 / 24.0));
    float64x2_t c2 = vmulq_f64(vmulq_f64(vdupq_n_f64(0.25), rho), vmulq_f64(beta, vmulq_f64(nu, a_over_fk)));
    float64x2_t c3 = vmulq_f64(vmulq_f64(vfmsq_f64(two, vdupq_n_f64(3.0), r2), vdupq_n_f64(1.0 / 24.0)),
                               vmulq_f64(nu, nu));
    float64x2_t corr = vfmaq_f64(one, T, vaddq_f64(vaddq_f64(c1, c2), c3));
    return vmulq_f64(vmulq_f64(vdivq_f64(a_over_fk, a_den), z_over_x), corr);
}

static inline float64x2_t sabr_hagan_iv_2d(
    float64x2_t F, float64x2_t K, float64x2_t T,
    float64x2_t alpha, float64x2_t beta, float64x2_t rho, float64x2_t nu
) {
    const float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t omb = vsubq_f64(one, beta);
    float64x2_t y, ln_fk;
    neon_ln_4d(vdivq_f64(F, K), vmulq_f64(F, K), &y, &ln_fk);
    float64x2_t fk_pow = neon_exp_2d(vmulq_f64(vmulq_f64(vdupq_n_f64(0.5), omb), ln_fk));
    float64x2_t y2 = vmulq_f64(y, y);
    float64x2_t omb2 = vmulq_f64(omb, omb);
    float64x2_t a_den = vfmaq_f64(
        vfmaq_f64(one, vmulq_f64(omb2, vdupq_n_f64(1.0 / 24.0)), y2),
        vmulq_f64(vmulq_f64(omb2, omb2), vdupq_n_f64(1.0 / 1920.0)),
        vmulq_f64(y2, y2)
    );
    return sabr_hagan_iv_precomp_2d(y, fk_pow, a_den, T, alpha, beta, rho, nu);
}

static int eval_sabr_smile_simd(
    const double *restrict K_arr, uint64_t n,
    double F, double T, double r, double alpha, double beta, double rho, double nu, double dk_fd,
    double *restrict out4, uint64_t *restrict out_n_arb
) {
    float64x2_t vF = vdupq_n_f64(F), vT = vdupq_n_f64(T);
    float64x2_t vsT = vdupq_n_f64(sqrt(T)), vdf = vdupq_n_f64(exp(-r * T)), verT = vdupq_n_f64(exp(r * T));
    float64x2_t va = vdupq_n_f64(alpha), vb = vdupq_n_f64(beta), vr = vdupq_n_f64(rho), vn = vdupq_n_f64(nu);
    float64x2_t vdk = vdupq_n_f64(dk_fd), vq = vdupq_n_f64(0.25), vtwo = vdupq_n_f64(2.0);
    uint64_t n_arb = 0;

    uint64_t i = 0;
    for (; i + 1 < n; i += 2) {
        float64x2_t K = vld1q_f64(K_arr + i);
        float64x2_t h = vminq_f64(vdk, vmulq_f64(vq, K));
        float64x2_t s0 = sabr_hagan_iv_2d(vF, K, vT, va, vb, vr, vn);
        if (!check_vec_pos_finite(s0)) return EXIT_DOMAIN_ERR;
        float64x2_t c0 = bs76_call_2d(vF, K, vsT, vdf, s0);
        if (!check_vec_ge0_finite(c0)) return EXIT_DOMAIN_ERR;

        float64x2_t sm = sabr_hagan_iv_2d(vF, vsubq_f64(K, h), vT, va, vb, vr, vn);
        if (!check_vec_pos_finite(sm)) return EXIT_DOMAIN_ERR;
        float64x2_t cm = bs76_call_2d(vF, vsubq_f64(K, h), vsT, vdf, sm);
        if (!check_vec_ge0_finite(cm)) return EXIT_DOMAIN_ERR;

        float64x2_t sp = sabr_hagan_iv_2d(vF, vaddq_f64(K, h), vT, va, vb, vr, vn);
        if (!check_vec_pos_finite(sp)) return EXIT_DOMAIN_ERR;
        float64x2_t cp = bs76_call_2d(vF, vaddq_f64(K, h), vsT, vdf, sp);
        if (!check_vec_ge0_finite(cp)) return EXIT_DOMAIN_ERR;

        float64x2_t bl = vdivq_f64(vmulq_f64(verT, vsubq_f64(vaddq_f64(cp, cm), vmulq_f64(vtwo, c0))), vmulq_f64(h, h));

        double s_b[2], c_b[2], bl_b[2];
        vst1q_f64(s_b, s0); vst1q_f64(c_b, c0); vst1q_f64(bl_b, bl);
        for (int l = 0; l < 2; ++l) {
            double fl = (bl_b[l] < -1e-14) ? 1.0 : 0.0;
            if (fl > 0.5) n_arb++;
            out4[4 * (i + l) + 0] = s_b[l];
            out4[4 * (i + l) + 1] = c_b[l];
            out4[4 * (i + l) + 2] = bl_b[l];
            out4[4 * (i + l) + 3] = fl;
        }
    }
    if (i < n) {
        float64x2_t K = vdupq_n_f64(K_arr[i]);
        float64x2_t h = vminq_f64(vdk, vmulq_f64(vq, K));
        float64x2_t s0 = sabr_hagan_iv_2d(vF, K, vT, va, vb, vr, vn);
        if (!check_vec_pos_finite(s0)) return EXIT_DOMAIN_ERR;
        float64x2_t c0 = bs76_call_2d(vF, K, vsT, vdf, s0);
        if (!check_vec_ge0_finite(c0)) return EXIT_DOMAIN_ERR;

        float64x2_t sm = sabr_hagan_iv_2d(vF, vsubq_f64(K, h), vT, va, vb, vr, vn);
        if (!check_vec_pos_finite(sm)) return EXIT_DOMAIN_ERR;
        float64x2_t cm = bs76_call_2d(vF, vsubq_f64(K, h), vsT, vdf, sm);
        if (!check_vec_ge0_finite(cm)) return EXIT_DOMAIN_ERR;

        float64x2_t sp = sabr_hagan_iv_2d(vF, vaddq_f64(K, h), vT, va, vb, vr, vn);
        if (!check_vec_pos_finite(sp)) return EXIT_DOMAIN_ERR;
        float64x2_t cp = bs76_call_2d(vF, vaddq_f64(K, h), vsT, vdf, sp);
        if (!check_vec_ge0_finite(cp)) return EXIT_DOMAIN_ERR;

        float64x2_t bl = vdivq_f64(vmulq_f64(verT, vsubq_f64(vaddq_f64(cp, cm), vmulq_f64(vtwo, c0))), vmulq_f64(h, h));
        double bl0 = vgetq_lane_f64(bl, 0);
        double fl = (bl0 < -1e-14) ? 1.0 : 0.0;
        if (fl > 0.5) n_arb++;
        out4[4 * i + 0] = vgetq_lane_f64(s0, 0);
        out4[4 * i + 1] = vgetq_lane_f64(c0, 0);
        out4[4 * i + 2] = bl0;
        out4[4 * i + 3] = fl;
    }
    *out_n_arb = n_arb;
    return EXIT_OK;
}

/* 4-node (2x float64x2_t) interleaved Albrecher Little Trap 160-pt CF (matched to ARM64!) */
static void heston_stage_a_4node_simd(
    double T, double v0, double kappa, double theta, double sigma_v, double rho,
    double *restrict phi_re, double *restrict phi_im, double *restrict out_vbar
) {
    double kt = kappa * T;
    double decay_ratio = (kt < 1e-6) ? (1.0 - 0.5 * kt + (kt * kt) / 6.0) : ((1.0 - exp(-kt)) / kt);
    double v_bar = theta + (v0 - theta) * decay_ratio;
    if (v_bar < 1e-12) v_bar = 1e-12;
    *out_vbar = v_bar;

    double sv2_s = sigma_v * sigma_v;
    double inv_sv2_s = 1.0 / sv2_s;
    float64x2_t vT = vdupq_n_f64(T);
    float64x2_t vnegT = vdupq_n_f64(-T);
    float64x2_t vv0 = vdupq_n_f64(v0);
    float64x2_t vsv2 = vdupq_n_f64(sv2_s);
    float64x2_t vinv_sv2 = vdupq_n_f64(inv_sv2_s);
    float64x2_t va_sv2 = vdupq_n_f64(kappa * theta * inv_sv2_s);
    float64x2_t vbr = vdupq_n_f64(kappa - 0.5 * rho * sigma_v);
    float64x2_t vbr2 = vmulq_f64(vbr, vbr);
    float64x2_t v2br = vaddq_f64(vbr, vbr);
    float64x2_t vnrs = vdupq_n_f64(-rho * sigma_v);
    float64x2_t vnhvt = vdupq_n_f64(-0.5 * v_bar * T);
    float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t half = vdupq_n_f64(0.5);
    float64x2_t two = vdupq_n_f64(2.0);
    float64x2_t zero = vdupq_n_f64(0.0);
    uint64x2_t sign_bit = vdupq_n_u64(0x8000000000000000ULL);

    for (int j = 0; j < QUAD_N; j += 4) {
        float64x2_t u0 = vld1q_f64(QUAD_U + j);
        float64x2_t u1 = vld1q_f64(QUAD_U + j + 2);
        float64x2_t u2p0 = vld1q_f64(QUAD_U2_P025 + j);
        float64x2_t u2p1 = vld1q_f64(QUAD_U2_P025 + j + 2);
        float64x2_t wj0 = vld1q_f64(QUAD_W + j);
        float64x2_t wj1 = vld1q_f64(QUAD_W + j + 2);

        float64x2_t bi0 = vmulq_f64(vnrs, u0), bi1 = vmulq_f64(vnrs, u1);
        float64x2_t qr0 = vfmsq_f64(vfmaq_f64(vbr2, vsv2, u2p0), bi0, bi0);
        float64x2_t qr1 = vfmsq_f64(vfmaq_f64(vbr2, vsv2, u2p1), bi1, bi1);
        float64x2_t qi0 = vmulq_f64(v2br, bi0), qi1 = vmulq_f64(v2br, bi1);
        float64x2_t rq0 = vsqrtq_f64(vfmaq_f64(vmulq_f64(qr0, qr0), qi0, qi0));
        float64x2_t rq1 = vsqrtq_f64(vfmaq_f64(vmulq_f64(qr1, qr1), qi1, qi1));

        uint64x2_t mp0 = vcgeq_f64(qr0, zero), mp1 = vcgeq_f64(qr1, zero);
        float64x2_t drp0 = vsqrtq_f64(vmaxq_f64(zero, vmulq_f64(half, vaddq_f64(rq0, qr0))));
        float64x2_t drp1 = vsqrtq_f64(vmaxq_f64(zero, vmulq_f64(half, vaddq_f64(rq1, qr1))));
        float64x2_t dip0 = vdivq_f64(qi0, vmulq_f64(two, vbslq_f64(vceqq_f64(drp0, zero), one, drp0)));
        float64x2_t dip1 = vdivq_f64(qi1, vmulq_f64(two, vbslq_f64(vceqq_f64(drp1, zero), one, drp1)));
        float64x2_t ad0 = vsqrtq_f64(vmaxq_f64(zero, vmulq_f64(half, vsubq_f64(rq0, qr0))));
        float64x2_t ad1 = vsqrtq_f64(vmaxq_f64(zero, vmulq_f64(half, vsubq_f64(rq1, qr1))));
        float64x2_t din0 = vreinterpretq_f64_u64(vorrq_u64(vreinterpretq_u64_f64(ad0), vandq_u64(vreinterpretq_u64_f64(qi0), sign_bit)));
        float64x2_t din1 = vreinterpretq_f64_u64(vorrq_u64(vreinterpretq_u64_f64(ad1), vandq_u64(vreinterpretq_u64_f64(qi1), sign_bit)));
        float64x2_t drn0 = vdivq_f64(vabsq_f64(qi0), vmulq_f64(two, vbslq_f64(vceqq_f64(ad0, zero), one, ad0)));
        float64x2_t drn1 = vdivq_f64(vabsq_f64(qi1), vmulq_f64(two, vbslq_f64(vceqq_f64(ad1, zero), one, ad1)));
        float64x2_t dr0 = vbslq_f64(mp0, drp0, drn0), dr1 = vbslq_f64(mp1, drp1, drn1);
        float64x2_t di0 = vbslq_f64(mp0, dip0, din0), di1 = vbslq_f64(mp1, dip1, din1);

        float64x2_t bmdr0 = vsubq_f64(vbr, dr0), bmdi0 = vsubq_f64(bi0, di0);
        float64x2_t bmdr1 = vsubq_f64(vbr, dr1), bmdi1 = vsubq_f64(bi1, di1);
        float64x2_t bpdr0 = vaddq_f64(vbr, dr0), bpdi0 = vaddq_f64(bi0, di0);
        float64x2_t bpdr1 = vaddq_f64(vbr, dr1), bpdi1 = vaddq_f64(bi1, di1);
        float64x2_t bpdn0 = vfmaq_f64(vmulq_f64(bpdr0, bpdr0), bpdi0, bpdi0);
        float64x2_t bpdn1 = vfmaq_f64(vmulq_f64(bpdr1, bpdr1), bpdi1, bpdi1);
        float64x2_t gr0 = vdivq_f64(vfmaq_f64(vmulq_f64(bmdr0, bpdr0), bmdi0, bpdi0), bpdn0);
        float64x2_t gr1 = vdivq_f64(vfmaq_f64(vmulq_f64(bmdr1, bpdr1), bmdi1, bpdi1), bpdn1);
        float64x2_t gi0 = vdivq_f64(vfmsq_f64(vmulq_f64(bmdi0, bpdr0), bmdr0, bpdi0), bpdn0);
        float64x2_t gi1 = vdivq_f64(vfmsq_f64(vmulq_f64(bmdi1, bpdr1), bmdr1, bpdi1), bpdn1);

        float64x2_t ed0, ed1, es0, ec0, es1, ec1;
        neon_exp_4d(vmulq_f64(vnegT, dr0), vmulq_f64(vnegT, dr1), &ed0, &ed1);
        neon_sincos_4d(vmulq_f64(vnegT, di0), vmulq_f64(vnegT, di1), &es0, &ec0, &es1, &ec1);
        float64x2_t er0 = vmulq_f64(ed0, ec0), ei0 = vmulq_f64(ed0, es0);
        float64x2_t er1 = vmulq_f64(ed1, ec1), ei1 = vmulq_f64(ed1, es1);

        float64x2_t gEr0 = vfmsq_f64(vmulq_f64(gr0, er0), gi0, ei0);
        float64x2_t gEi0 = vfmaq_f64(vmulq_f64(gr0, ei0), gi0, er0);
        float64x2_t gEr1 = vfmsq_f64(vmulq_f64(gr1, er1), gi1, ei1);
        float64x2_t gEi1 = vfmaq_f64(vmulq_f64(gr1, ei1), gi1, er1);
        float64x2_t numr0 = vsubq_f64(one, gEr0), numi0 = vnegq_f64(gEi0);
        float64x2_t numr1 = vsubq_f64(one, gEr1), numi1 = vnegq_f64(gEi1);
        float64x2_t denr0 = vsubq_f64(one, gr0), deni0 = vnegq_f64(gi0);
        float64x2_t denr1 = vsubq_f64(one, gr1), deni1 = vnegq_f64(gi1);
        float64x2_t denn0 = vfmaq_f64(vmulq_f64(denr0, denr0), deni0, deni0);
        float64x2_t denn1 = vfmaq_f64(vmulq_f64(denr1, denr1), deni1, deni1);
        float64x2_t wr0 = vdivq_f64(vfmaq_f64(vmulq_f64(numr0, denr0), numi0, deni0), denn0);
        float64x2_t wr1 = vdivq_f64(vfmaq_f64(vmulq_f64(numr1, denr1), numi1, deni1), denn1);
        float64x2_t wi0 = vdivq_f64(vfmsq_f64(vmulq_f64(numi0, denr0), numr0, deni0), denn0);
        float64x2_t wi1 = vdivq_f64(vfmsq_f64(vmulq_f64(numi1, denr1), numr1, deni1), denn1);

        float64x2_t lnr0, lnr1, lni0, lni1;
        neon_ln_4d(vfmaq_f64(vmulq_f64(wr0, wr0), wi0, wi0),
                   vfmaq_f64(vmulq_f64(wr1, wr1), wi1, wi1), &lnr0, &lnr1);
        lnr0 = vmulq_f64(half, lnr0);
        lnr1 = vmulq_f64(half, lnr1);
        neon_atan2_4d(wi0, wr0, wi1, wr1, &lni0, &lni1);

        float64x2_t oer0 = vsubq_f64(one, er0), oei0 = vnegq_f64(ei0);
        float64x2_t oer1 = vsubq_f64(one, er1), oei1 = vnegq_f64(ei1);
        float64x2_t numn0 = vfmaq_f64(vmulq_f64(numr0, numr0), numi0, numi0);
        float64x2_t numn1 = vfmaq_f64(vmulq_f64(numr1, numr1), numi1, numi1);
        float64x2_t q1r0 = vdivq_f64(vfmaq_f64(vmulq_f64(oer0, numr0), oei0, numi0), numn0);
        float64x2_t q1r1 = vdivq_f64(vfmaq_f64(vmulq_f64(oer1, numr1), oei1, numi1), numn1);
        float64x2_t q1i0 = vdivq_f64(vfmsq_f64(vmulq_f64(oei0, numr0), oer0, numi0), numn0);
        float64x2_t q1i1 = vdivq_f64(vfmsq_f64(vmulq_f64(oei1, numr1), oer1, numi1), numn1);

        float64x2_t Dr0 = vmulq_f64(vinv_sv2, vfmsq_f64(vmulq_f64(bmdr0, q1r0), bmdi0, q1i0));
        float64x2_t Dr1 = vmulq_f64(vinv_sv2, vfmsq_f64(vmulq_f64(bmdr1, q1r1), bmdi1, q1i1));
        float64x2_t Di0 = vmulq_f64(vinv_sv2, vfmaq_f64(vmulq_f64(bmdr0, q1i0), bmdi0, q1r0));
        float64x2_t Di1 = vmulq_f64(vinv_sv2, vfmaq_f64(vmulq_f64(bmdr1, q1i1), bmdi1, q1r1));

        float64x2_t Cr0 = vmulq_f64(va_sv2, vfmsq_f64(vmulq_f64(bmdr0, vT), two, lnr0));
        float64x2_t Cr1 = vmulq_f64(va_sv2, vfmsq_f64(vmulq_f64(bmdr1, vT), two, lnr1));
        float64x2_t Ci0 = vmulq_f64(va_sv2, vfmsq_f64(vmulq_f64(bmdi0, vT), two, lni0));
        float64x2_t Ci1 = vmulq_f64(va_sv2, vfmsq_f64(vmulq_f64(bmdi1, vT), two, lni1));

        float64x2_t zr0 = vfmaq_f64(Cr0, Dr0, vv0), zr1 = vfmaq_f64(Cr1, Dr1, vv0);
        float64x2_t zi0 = vfmaq_f64(Ci0, Di0, vv0), zi1 = vfmaq_f64(Ci1, Di1, vv0);

        float64x2_t ez0, ez1, pbs0, pbs1, zs0, zc0, zs1, zc1;
        neon_exp_4d(zr0, zr1, &ez0, &ez1);
        neon_exp_4d(vmulq_f64(vnhvt, u2p0), vmulq_f64(vnhvt, u2p1), &pbs0, &pbs1);
        neon_sincos_4d(zi0, zi1, &zs0, &zc0, &zs1, &zc1);

        vst1q_f64(phi_re + j,     vmulq_f64(wj0, vsubq_f64(vmulq_f64(ez0, zc0), pbs0)));
        vst1q_f64(phi_re + j + 2, vmulq_f64(wj1, vsubq_f64(vmulq_f64(ez1, zc1), pbs1)));
        vst1q_f64(phi_im + j,     vmulq_f64(wj0, vmulq_f64(ez0, zs0)));
        vst1q_f64(phi_im + j + 2, vmulq_f64(wj1, vmulq_f64(ez1, zs1)));
    }
}

/* 4-strike blocked, 8-accumulator contraction + single-exp [8/8] erfcx BS-CV (matched to ARM64!) */
static void heston_eval_strikes_4x_simd(
    double F, double T, double df,
    const double *restrict K_arr, const double *restrict k_log, const double *restrict s_scale,
    const double *restrict T_cos, const double *restrict T_sin, uint64_t n_k,
    const double *restrict phi_re, const double *restrict phi_im, double v_bar,
    double *restrict prices_out
) {
    double s_sqrtT = sqrt(v_bar * T);
    float64x2_t vF = vdupq_n_f64(F);
    float64x2_t vdf = vdupq_n_f64(df);
    float64x2_t vs = vdupq_n_f64(s_sqrtT);
    float64x2_t vhs2 = vdupq_n_f64(0.5 * s_sqrtT * s_sqrtT);
    float64x2_t vinvs = vdupq_n_f64(1.0 / s_sqrtT);
    float64x2_t neg_half = vdupq_n_f64(-0.5);

    uint64_t m = 0;
    for (; m + 3 < n_k; m += 4) {
        const double *tc0 = T_cos + (m + 0) * QUAD_N;
        const double *ts0 = T_sin + (m + 0) * QUAD_N;
        const double *tc1 = T_cos + (m + 1) * QUAD_N;
        const double *ts1 = T_sin + (m + 1) * QUAD_N;
        const double *tc2 = T_cos + (m + 2) * QUAD_N;
        const double *ts2 = T_sin + (m + 2) * QUAD_N;
        const double *tc3 = T_cos + (m + 3) * QUAD_N;
        const double *ts3 = T_sin + (m + 3) * QUAD_N;

        float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
        float64x2_t b0 = vdupq_n_f64(0.0), b1 = vdupq_n_f64(0.0);
        float64x2_t c0 = vdupq_n_f64(0.0), c1 = vdupq_n_f64(0.0);
        float64x2_t d0 = vdupq_n_f64(0.0), d1 = vdupq_n_f64(0.0);

        for (int j = 0; j < QUAD_N; j += 4) {
            float64x2_t pr0 = vld1q_f64(phi_re + j);
            float64x2_t pr1 = vld1q_f64(phi_re + j + 2);
            float64x2_t pi0 = vld1q_f64(phi_im + j);
            float64x2_t pi1 = vld1q_f64(phi_im + j + 2);

            a0 = vfmsq_f64(vfmaq_f64(a0, pr0, vld1q_f64(tc0 + j)),     pi0, vld1q_f64(ts0 + j));
            a1 = vfmsq_f64(vfmaq_f64(a1, pr1, vld1q_f64(tc0 + j + 2)), pi1, vld1q_f64(ts0 + j + 2));
            b0 = vfmsq_f64(vfmaq_f64(b0, pr0, vld1q_f64(tc1 + j)),     pi0, vld1q_f64(ts1 + j));
            b1 = vfmsq_f64(vfmaq_f64(b1, pr1, vld1q_f64(tc1 + j + 2)), pi1, vld1q_f64(ts1 + j + 2));
            c0 = vfmsq_f64(vfmaq_f64(c0, pr0, vld1q_f64(tc2 + j)),     pi0, vld1q_f64(ts2 + j));
            c1 = vfmsq_f64(vfmaq_f64(c1, pr1, vld1q_f64(tc2 + j + 2)), pi1, vld1q_f64(ts2 + j + 2));
            d0 = vfmsq_f64(vfmaq_f64(d0, pr0, vld1q_f64(tc3 + j)),     pi0, vld1q_f64(ts3 + j));
            d1 = vfmsq_f64(vfmaq_f64(d1, pr1, vld1q_f64(tc3 + j + 2)), pi1, vld1q_f64(ts3 + j + 2));
        }

        float64x2_t sum01 = vpaddq_f64(vaddq_f64(a0, a1), vaddq_f64(b0, b1));
        float64x2_t sum23 = vpaddq_f64(vaddq_f64(c0, c1), vaddq_f64(d0, d1));

        float64x2_t d1_01 = vmulq_f64(vaddq_f64(vld1q_f64(k_log + m),     vhs2), vinvs);
        float64x2_t d1_23 = vmulq_f64(vaddq_f64(vld1q_f64(k_log + m + 2), vhs2), vinvs);
        float64x2_t d2_01 = vsubq_f64(d1_01, vs);
        float64x2_t d2_23 = vsubq_f64(d1_23, vs);

        float64x2_t E1_01, E1_23;
        neon_exp_4d(vmulq_f64(neg_half, vmulq_f64(d1_01, d1_01)),
                    vmulq_f64(neg_half, vmulq_f64(d1_23, d1_23)), &E1_01, &E1_23);

        float64x2_t c_bs01 = bs76_call_erfcx_2d(vF, vld1q_f64(K_arr + m),     vdf, d1_01, d2_01, E1_01);
        float64x2_t c_bs23 = bs76_call_erfcx_2d(vF, vld1q_f64(K_arr + m + 2), vdf, d1_23, d2_23, E1_23);

        vst1q_f64(prices_out + m,     vfmsq_f64(c_bs01, vld1q_f64(s_scale + m),     sum01));
        vst1q_f64(prices_out + m + 2, vfmsq_f64(c_bs23, vld1q_f64(s_scale + m + 2), sum23));
    }
    for (; m < n_k; ++m) {
        const double *tc0 = T_cos + m * QUAD_N;
        const double *ts0 = T_sin + m * QUAD_N;
        float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
        for (int j = 0; j < QUAD_N; j += 4) {
            a0 = vfmsq_f64(vfmaq_f64(a0, vld1q_f64(phi_re + j), vld1q_f64(tc0 + j)),
                           vld1q_f64(phi_im + j), vld1q_f64(ts0 + j));
            a1 = vfmsq_f64(vfmaq_f64(a1, vld1q_f64(phi_re + j + 2), vld1q_f64(tc0 + j + 2)),
                           vld1q_f64(phi_im + j + 2), vld1q_f64(ts0 + j + 2));
        }
        double acc = vaddvq_f64(vaddq_f64(a0, a1));
        float64x2_t vk = vdupq_n_f64(k_log[m]);
        float64x2_t vK = vdupq_n_f64(K_arr[m]);
        float64x2_t d1 = vmulq_f64(vaddq_f64(vk, vhs2), vinvs);
        float64x2_t d2 = vsubq_f64(d1, vs);
        float64x2_t c_bs = vmulq_f64(vdf, vsubq_f64(vmulq_f64(vF, neon_norm_cdf_2d(d1)),
                                                    vmulq_f64(vK, neon_norm_cdf_2d(d2))));
        prices_out[m] = vgetq_lane_f64(c_bs, 0) - s_scale[m] * acc;
    }
}

static int solve_3x3(double A[3][3], const double *restrict b, double *restrict x) {
    double M[3][4];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) M[i][j] = A[i][j];
        M[i][3] = b[i];
    }
    for (int col = 0; col < 3; ++col) {
        int piv = col;
        double best = fabs(M[col][col]);
        for (int r = col + 1; r < 3; ++r) {
            double v = fabs(M[r][col]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-30) return 0;
        if (piv != col) {
            for (int j = col; j < 4; ++j) {
                double tmp = M[col][j]; M[col][j] = M[piv][j]; M[piv][j] = tmp;
            }
        }
        double inv = 1.0 / M[col][col];
        for (int r = col + 1; r < 3; ++r) {
            double f = M[r][col] * inv;
            for (int j = col + 1; j < 4; ++j) M[r][j] -= f * M[col][j];
        }
    }
    for (int i = 2; i >= 0; --i) {
        double s = M[i][3];
        for (int j = i + 1; j < 3; ++j) s -= M[i][j] * x[j];
        x[i] = s / M[i][i];
    }
    return 1;
}

static int solve_5x5(double A[5][5], const double *restrict b, double *restrict x) {
    double M[5][6];
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 5; ++j) M[i][j] = A[i][j];
        M[i][5] = b[i];
    }
    for (int col = 0; col < 5; ++col) {
        int piv = col;
        double best = fabs(M[col][col]);
        for (int r = col + 1; r < 5; ++r) {
            double v = fabs(M[r][col]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-30) return 0;
        if (piv != col) {
            for (int j = col; j < 6; ++j) {
                double tmp = M[col][j]; M[col][j] = M[piv][j]; M[piv][j] = tmp;
            }
        }
        double inv = 1.0 / M[col][col];
        for (int r = col + 1; r < 5; ++r) {
            double f = M[r][col] * inv;
            for (int j = col + 1; j < 6; ++j) M[r][j] -= f * M[col][j];
        }
    }
    for (int i = 4; i >= 0; --i) {
        double s = M[i][5];
        for (int j = i + 1; j < 5; ++j) s -= M[i][j] * x[j];
        x[i] = s / M[i][i];
    }
    return 1;
}

static inline double clamp_d(double v, double lo, double hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static int calib_sabr_one_simd(
    const double *restrict K_arr, const double *restrict iv_mkt, const double *restrict w_arr, uint64_t n,
    double F, double T, double r, double beta,
    double alpha, double rho, double nu, double dk_fd, uint64_t max_iter,
    double *restrict summary8, double *restrict out_smile4
) {
    const float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t vF = vdupq_n_f64(F), vT = vdupq_n_f64(T), vb = vdupq_n_f64(beta);
    float64x2_t vomb = vsubq_f64(one, vb);
    float64x2_t vomb2 = vmulq_f64(vomb, vomb);
    float64x2_t vomb4 = vmulq_f64(vomb2, vomb2);
    double lam = 1e-3;

    float64x2_t sse_v = vdupq_n_f64(0.0);
    for (uint64_t i = 0; i < n; i += 2) {
        float64x2_t K = (i + 1 < n) ? vld1q_f64(K_arr + i) : vdupq_n_f64(K_arr[i]);
        float64x2_t iv = (i + 1 < n) ? vld1q_f64(iv_mkt + i) : vdupq_n_f64(iv_mkt[i]);
        float64x2_t w = (i + 1 < n) ? vld1q_f64(w_arr + i) : vsetq_lane_f64(0.0, vdupq_n_f64(w_arr[i]), 1);
        float64x2_t d = vsubq_f64(sabr_hagan_iv_2d(vF, K, vT, vdupq_n_f64(alpha), vb, vdupq_n_f64(rho), vdupq_n_f64(nu)), iv);
        sse_v = vfmaq_f64(sse_v, w, vmulq_f64(d, d));
    }
    double sse = vaddvq_f64(sse_v);

    uint64_t it_done = 0;
    for (uint64_t it = 0; it < max_iter; ++it) {
        it_done = it + 1;
        double da = 1e-6 * (alpha > 1e-2 ? alpha : 1e-2);
        double dr = 1e-6;
        double dn = 1e-6 * (nu > 1e-2 ? nu : 1e-2);
        double rp = clamp_d(rho + dr, -0.9995, 0.9995);
        double rm = clamp_d(rho - dr, -0.9995, 0.9995);
        double np_ = nu + dn;
        double nm_ = (nu - dn > 1e-7) ? (nu - dn) : 1e-7;

        float64x2_t va = vdupq_n_f64(alpha), vr = vdupq_n_f64(rho), vn = vdupq_n_f64(nu);
        float64x2_t vap = vdupq_n_f64(alpha + da), vam = vdupq_n_f64(alpha - da);
        float64x2_t vrp = vdupq_n_f64(rp), vrm = vdupq_n_f64(rm);
        float64x2_t vnp = vdupq_n_f64(np_), vnm = vdupq_n_f64(nm_);
        float64x2_t inv_da = vdupq_n_f64(1.0 / (2.0 * da));
        float64x2_t inv_dr = vdupq_n_f64(1.0 / (rp - rm));
        float64x2_t inv_dn = vdupq_n_f64(1.0 / (np_ - nm_));

        float64x2_t h00 = vdupq_n_f64(0.0), h01 = vdupq_n_f64(0.0), h02 = vdupq_n_f64(0.0);
        float64x2_t h11 = vdupq_n_f64(0.0), h12 = vdupq_n_f64(0.0), h22 = vdupq_n_f64(0.0);
        float64x2_t g0 = vdupq_n_f64(0.0), g1 = vdupq_n_f64(0.0), g2 = vdupq_n_f64(0.0);

        for (uint64_t i = 0; i < n; i += 2) {
            float64x2_t K = (i + 1 < n) ? vld1q_f64(K_arr + i) : vdupq_n_f64(K_arr[i]);
            float64x2_t iv = (i + 1 < n) ? vld1q_f64(iv_mkt + i) : vdupq_n_f64(iv_mkt[i]);
            float64x2_t w = (i + 1 < n) ? vld1q_f64(w_arr + i) : vsetq_lane_f64(0.0, vdupq_n_f64(w_arr[i]), 1);

            /* Hoist SABR invariants (y, fk_pow, a_den) ONCE per strike pair (matched to ARM64!) */
            float64x2_t y, ln_fk;
            neon_ln_4d(vdivq_f64(vF, K), vmulq_f64(vF, K), &y, &ln_fk);
            float64x2_t fk_pow = neon_exp_2d(vmulq_f64(vmulq_f64(vdupq_n_f64(0.5), vomb), ln_fk));
            float64x2_t y2 = vmulq_f64(y, y);
            float64x2_t a_den = vfmaq_f64(
                vfmaq_f64(one, vmulq_f64(vomb2, vdupq_n_f64(1.0 / 24.0)), y2),
                vmulq_f64(vomb4, vdupq_n_f64(1.0 / 1920.0)),
                vmulq_f64(y2, y2)
            );

            float64x2_t res = vsubq_f64(sabr_hagan_iv_precomp_2d(y, fk_pow, a_den, vT, va, vb, vr, vn), iv);
            float64x2_t j0 = vmulq_f64(vsubq_f64(sabr_hagan_iv_precomp_2d(y, fk_pow, a_den, vT, vap, vb, vr, vn),
                                                 sabr_hagan_iv_precomp_2d(y, fk_pow, a_den, vT, vam, vb, vr, vn)), inv_da);
            float64x2_t j1 = vmulq_f64(vsubq_f64(sabr_hagan_iv_precomp_2d(y, fk_pow, a_den, vT, va, vb, vrp, vn),
                                                 sabr_hagan_iv_precomp_2d(y, fk_pow, a_den, vT, va, vb, vrm, vn)), inv_dr);
            float64x2_t j2 = vmulq_f64(vsubq_f64(sabr_hagan_iv_precomp_2d(y, fk_pow, a_den, vT, va, vb, vr, vnp),
                                                 sabr_hagan_iv_precomp_2d(y, fk_pow, a_den, vT, va, vb, vr, vnm)), inv_dn);
            float64x2_t wj0 = vmulq_f64(w, j0), wj1 = vmulq_f64(w, j1), wj2 = vmulq_f64(w, j2);
            g0 = vfmaq_f64(g0, wj0, res); g1 = vfmaq_f64(g1, wj1, res); g2 = vfmaq_f64(g2, wj2, res);
            h00 = vfmaq_f64(h00, wj0, j0); h01 = vfmaq_f64(h01, wj0, j1); h02 = vfmaq_f64(h02, wj0, j2);
            h11 = vfmaq_f64(h11, wj1, j1); h12 = vfmaq_f64(h12, wj1, j2); h22 = vfmaq_f64(h22, wj2, j2);
        }

        double H[3][3] = {
            {vaddvq_f64(h00), vaddvq_f64(h01), vaddvq_f64(h02)},
            {vaddvq_f64(h01), vaddvq_f64(h11), vaddvq_f64(h12)},
            {vaddvq_f64(h02), vaddvq_f64(h12), vaddvq_f64(h22)},
        };
        double neg_g[3] = {-vaddvq_f64(g0), -vaddvq_f64(g1), -vaddvq_f64(g2)};
        double A[3][3], step[3];
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) A[a][b] = H[a][b];
            double diag = H[a][a] > 1e-12 ? H[a][a] : 1e-12;
            A[a][a] += lam * diag;
        }
        if (!solve_3x3(A, neg_g, step)) {
            lam = fmin(lam * 10.0, 1e12);
            continue;
        }
        double na = clamp_d(alpha + step[0], 1e-6, 100.0);
        double nr = clamp_d(rho + step[1], -0.999, 0.999);
        double nn = clamp_d(nu + step[2], 1e-6, 10.0);

        float64x2_t vna = vdupq_n_f64(na), vnr = vdupq_n_f64(nr), vnn = vdupq_n_f64(nn);
        float64x2_t new_sse_v = vdupq_n_f64(0.0);
        for (uint64_t i = 0; i < n; i += 2) {
            float64x2_t K = (i + 1 < n) ? vld1q_f64(K_arr + i) : vdupq_n_f64(K_arr[i]);
            float64x2_t iv = (i + 1 < n) ? vld1q_f64(iv_mkt + i) : vdupq_n_f64(iv_mkt[i]);
            float64x2_t w = (i + 1 < n) ? vld1q_f64(w_arr + i) : vsetq_lane_f64(0.0, vdupq_n_f64(w_arr[i]), 1);
            float64x2_t d = vsubq_f64(sabr_hagan_iv_2d(vF, K, vT, vna, vb, vnr, vnn), iv);
            new_sse_v = vfmaq_f64(new_sse_v, w, vmulq_f64(d, d));
        }
        double new_sse = vaddvq_f64(new_sse_v);
        if (new_sse < sse) {
            double rel_step = fmax(fabs(na - alpha) / fmax(alpha, 1e-4),
                                   fmax(fabs(nr - rho), fabs(nn - nu) / fmax(nu, 1e-4)));
            double dsse = sse - new_sse;
            alpha = na; rho = nr; nu = nn; sse = new_sse;
            lam = fmax(lam / 3.0, 1e-12);
            if (rel_step < 1e-8 || dsse < 1e-14 * sse) break;
        } else {
            lam = fmin(lam * 5.0, 1e12);
        }
    }

    uint64_t n_arb = 0;
    int rc = eval_sabr_smile_simd(K_arr, n, F, T, r, alpha, beta, rho, nu, dk_fd, out_smile4, &n_arb);
    if (rc != EXIT_OK) return rc;

    double sum_w = 0.0, w_sse = 0.0, max_err = 0.0;
    for (uint64_t i = 0; i < n; ++i) {
        double err = fabs(out_smile4[4 * i] - iv_mkt[i]);
        if (err > max_err) max_err = err;
        w_sse += w_arr[i] * err * err;
        sum_w += w_arr[i];
    }
    summary8[0] = alpha;
    summary8[1] = rho;
    summary8[2] = nu;
    summary8[3] = sqrt(w_sse / sum_w);
    summary8[4] = max_err;
    summary8[5] = (double)it_done;
    summary8[6] = (double)n_arb;
    summary8[7] = 0.0;
    return EXIT_OK;
}

static int calib_heston_one_simd(
    double F, double T, double df,
    const double *restrict K_arr, const double *restrict C_mkt, const double *restrict w_arr,
    const double *restrict k_log, const double *restrict s_scale,
    const double *restrict T_cos, const double *restrict T_sin, uint64_t n_k,
    const double *restrict start5, uint64_t max_iter,
    double *restrict summary8, double *restrict prices_out,
    double *restrict work_p0, double *restrict work_pp, double *restrict work_pm, double *restrict work_J
) {
    static const double LO[5] = {1e-4, 0.05, 1e-4, 0.02, -0.995};
    static const double HI[5] = {4.0, 25.0, 4.0, 4.0, 0.995};
    static const double EPS[5] = {1e-5, 1e-4, 1e-5, 1e-4, 1e-4};

    double th[5];
    for (int d = 0; d < 5; ++d) th[d] = clamp_d(start5[d], LO[d], HI[d]);

    double phi_re[QUAD_N] __attribute__((aligned(16)));
    double phi_im[QUAD_N] __attribute__((aligned(16)));
    double v_bar;
    heston_stage_a_4node_simd(T, th[0], th[1], th[2], th[3], th[4], phi_re, phi_im, &v_bar);
    heston_eval_strikes_4x_simd(F, T, df, K_arr, k_log, s_scale, T_cos, T_sin, n_k, phi_re, phi_im, v_bar, work_p0);

    double sse = 0.0;
    for (uint64_t m = 0; m < n_k; ++m) {
        double e = work_p0[m] - C_mkt[m];
        sse += w_arr[m] * e * e;
    }

    double lam = 1e-2;
    uint64_t it_done = 0;
    for (uint64_t it = 0; it < max_iter; ++it) {
        it_done = it + 1;
        for (int d = 0; d < 5; ++d) {
            double tp[5], tm[5];
            for (int k = 0; k < 5; ++k) { tp[k] = th[k]; tm[k] = th[k]; }
            tp[d] = clamp_d(th[d] + EPS[d], LO[d], HI[d]);
            tm[d] = clamp_d(th[d] - EPS[d], LO[d], HI[d]);
            double inv_d = 1.0 / (tp[d] - tm[d]);
            heston_stage_a_4node_simd(T, tp[0], tp[1], tp[2], tp[3], tp[4], phi_re, phi_im, &v_bar);
            heston_eval_strikes_4x_simd(F, T, df, K_arr, k_log, s_scale, T_cos, T_sin, n_k, phi_re, phi_im, v_bar, work_pp);
            heston_stage_a_4node_simd(T, tm[0], tm[1], tm[2], tm[3], tm[4], phi_re, phi_im, &v_bar);
            heston_eval_strikes_4x_simd(F, T, df, K_arr, k_log, s_scale, T_cos, T_sin, n_k, phi_re, phi_im, v_bar, work_pm);
            for (uint64_t m = 0; m < n_k; ++m) {
                work_J[d * n_k + m] = (work_pp[m] - work_pm[m]) * inv_d;
            }
        }

        double H[5][5] = {{0.0}};
        double g[5] = {0.0};
        for (uint64_t m = 0; m < n_k; ++m) {
            double w = w_arr[m];
            double res = work_p0[m] - C_mkt[m];
            for (int a = 0; a < 5; ++a) {
                double ja = work_J[a * n_k + m];
                g[a] += w * ja * res;
                for (int b = a; b < 5; ++b) {
                    H[a][b] += w * ja * work_J[b * n_k + m];
                }
            }
        }
        for (int a = 0; a < 5; ++a)
            for (int b = 0; b < a; ++b)
                H[a][b] = H[b][a];

        double A[5][5], neg_g[5], step[5];
        for (int a = 0; a < 5; ++a) {
            neg_g[a] = -g[a];
            for (int b = 0; b < 5; ++b) A[a][b] = H[a][b];
            double diag = H[a][a] > 1e-8 ? H[a][a] : 1e-8;
            A[a][a] += lam * diag;
        }
        if (!solve_5x5(A, neg_g, step)) {
            lam = fmin(lam * 10.0, 1e12);
            continue;
        }
        double cand[5];
        for (int d = 0; d < 5; ++d) cand[d] = clamp_d(th[d] + step[d], LO[d], HI[d]);

        heston_stage_a_4node_simd(T, cand[0], cand[1], cand[2], cand[3], cand[4], phi_re, phi_im, &v_bar);
        heston_eval_strikes_4x_simd(F, T, df, K_arr, k_log, s_scale, T_cos, T_sin, n_k, phi_re, phi_im, v_bar, work_pp);
        double new_sse = 0.0;
        for (uint64_t m = 0; m < n_k; ++m) {
            double e = work_pp[m] - C_mkt[m];
            new_sse += w_arr[m] * e * e;
        }
        if (new_sse < sse) {
            double max_rel = 0.0;
            for (int d = 0; d < 5; ++d) {
                double rstep = fabs(cand[d] - th[d]) / fmax(fabs(th[d]), 1e-3);
                if (rstep > max_rel) max_rel = rstep;
                th[d] = cand[d];
            }
            memcpy(work_p0, work_pp, n_k * sizeof(double));
            double dsse = sse - new_sse;
            sse = new_sse;
            lam = fmax(lam / 3.0, 1e-10);
            if (max_rel < 1e-7 || dsse < 1e-16) break;
        } else {
            lam = fmin(lam * 5.0, 1e12);
        }
    }

    double sum_w = 0.0;
    for (uint64_t m = 0; m < n_k; ++m) {
        if (is_finite_lt0(work_p0[m])) return EXIT_DOMAIN_ERR;
        prices_out[m] = work_p0[m];
        sum_w += w_arr[m];
    }
    summary8[0] = th[0];
    summary8[1] = th[1];
    summary8[2] = th[2];
    summary8[3] = th[3];
    summary8[4] = th[4];
    summary8[5] = sqrt(sse / sum_w);
    summary8[6] = 2.0 * th[1] * th[2] - th[3] * th[3];
    summary8[7] = (double)it_done;
    return EXIT_OK;
}

static inline void *alloc_pretouched(size_t bytes) {
    if (bytes > (size_t)MAX_OUTPUT_BYTES) return NULL;
    void *p = calloc(1, bytes);
    if (p) memset(p, 0, bytes);
    return p;
}

int main(int argc, char **argv) {
    if (argc != 3) return EXIT_BAD_ARGS;

    PrivateInput pin;
    int rc = read_private_input(argv[1], argv[2], &pin);
    if (rc != EXIT_OK) return rc;

    SmileInHeader hdr;
    memcpy(&hdr, pin.buf, sizeof(hdr));
    if (hdr.magic != MAGIC_IN_U32 || hdr.version != PROTO_VERSION || hdr.mode > MODE_ULP_PROBE) {
        free(pin.buf);
        return EXIT_BAD_HEADER;
    }
    if (hdr.n_strikes == 0 || hdr.n_strikes > MAX_STRIKES ||
        hdr.n_batch == 0 || hdr.n_batch > MAX_BATCH ||
        hdr.max_iter > MAX_ITER_LIMIT) {
        free(pin.buf);
        return EXIT_BAD_HEADER;
    }

    uint64_t cntfrq = read_cntfrq();
    const double *in_f64 = (const double *)(pin.buf + HEADER_BYTES);
    size_t in_doubles = (pin.size - HEADER_BYTES) / sizeof(double);
    if ((pin.size - HEADER_BYTES) % sizeof(double) != 0) {
        free(pin.buf);
        return EXIT_BAD_HEADER;
    }

    uint8_t *out_buf = NULL;
    size_t out_bytes = 0;
    uint64_t n_aux0 = 0, n_aux1 = 0;
    uint64_t t0 = 0, t1 = 0;

    if (hdr.mode == MODE_SABR_EVAL) {
        size_t need = 8U + (size_t)hdr.n_strikes;
        if (in_doubles != need) { free(pin.buf); return EXIT_BAD_HEADER; }
        if (!check_all_finite(in_f64, need)) { free(pin.buf); return EXIT_DOMAIN_ERR; }
        double F = in_f64[0], T = in_f64[1], r = in_f64[2], alpha = in_f64[3];
        double beta = in_f64[4], rho = in_f64[5], nu = in_f64[6], dk_fd = in_f64[7];
        const double *K_arr = in_f64 + 8;
        if (!(F > 0.0 && T > 0.0 && alpha > 0.0 && beta >= 0.0 && beta <= 1.0 &&
              rho > -1.0 && rho < 1.0 && nu >= 0.0 && dk_fd > 0.0)) {
            free(pin.buf); return EXIT_DOMAIN_ERR;
        }
        for (uint64_t i = 0; i < hdr.n_strikes; ++i) {
            if (!(K_arr[i] > 0.0)) { free(pin.buf); return EXIT_DOMAIN_ERR; }
        }
        out_bytes = HEADER_BYTES + (size_t)hdr.n_strikes * 4U * sizeof(double);
        out_buf = (uint8_t *)alloc_pretouched(out_bytes);
        if (!out_buf) { free(pin.buf); return EXIT_MMAP_FAIL; }
        double *out_f64 = (double *)(out_buf + HEADER_BYTES);

        t0 = read_cntvct();
        rc = eval_sabr_smile_simd(K_arr, hdr.n_strikes, F, T, r, alpha, beta, rho, nu, dk_fd, out_f64, &n_aux0);
        t1 = read_cntvct();
        if (rc != EXIT_OK) { free(out_buf); free(pin.buf); return rc; }

        if (!check_all_finite(out_f64, (size_t)hdr.n_strikes * 4U)) {
            free(out_buf); free(pin.buf); return EXIT_NONFINITE_OUT;
        }
    } else if (hdr.mode == MODE_SABR_CALIB) {
        size_t per_b = 8U + 3U * (size_t)hdr.n_strikes;
        size_t need = (size_t)hdr.n_batch * per_b;
        if (in_doubles != need || hdr.max_iter == 0) { free(pin.buf); return EXIT_BAD_HEADER; }
        if (!check_all_finite(in_f64, need)) { free(pin.buf); return EXIT_DOMAIN_ERR; }
        for (uint64_t b = 0; b < hdr.n_batch; ++b) {
            const double *p = in_f64 + b * per_b;
            if (!(p[0] > 0.0 && p[1] > 0.0 && p[3] >= 0.0 && p[3] <= 1.0 &&
                  p[4] > 0.0 && p[5] > -1.0 && p[5] < 1.0 && p[6] >= 0.0 && p[7] > 0.0)) {
                free(pin.buf); return EXIT_DOMAIN_ERR;
            }
            const double *K_arr = p + 8;
            const double *iv = K_arr + hdr.n_strikes;
            const double *w = iv + hdr.n_strikes;
            double sum_w = 0.0;
            for (uint64_t i = 0; i < hdr.n_strikes; ++i) {
                if (!(K_arr[i] > 0.0 && iv[i] > 0.0 && w[i] >= 0.0)) {
                    free(pin.buf); return EXIT_DOMAIN_ERR;
                }
                sum_w += w[i];
            }
            if (!(sum_w > 0.0)) { free(pin.buf); return EXIT_DOMAIN_ERR; }
        }
        size_t out_per_b = 8U + 4U * (size_t)hdr.n_strikes;
        out_bytes = HEADER_BYTES + (size_t)hdr.n_batch * out_per_b * sizeof(double);
        out_buf = (uint8_t *)alloc_pretouched(out_bytes);
        if (!out_buf) { free(pin.buf); return EXIT_MMAP_FAIL; }
        double *out_f64 = (double *)(out_buf + HEADER_BYTES);

        t0 = read_cntvct();
        for (uint64_t b = 0; b < hdr.n_batch; ++b) {
            const double *p = in_f64 + b * per_b;
            const double *K_arr = p + 8;
            const double *iv = K_arr + hdr.n_strikes;
            const double *w = iv + hdr.n_strikes;
            double *ob = out_f64 + b * out_per_b;
            rc = calib_sabr_one_simd(
                K_arr, iv, w, hdr.n_strikes,
                p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], hdr.max_iter,
                ob, ob + 8
            );
            if (rc != EXIT_OK) { free(out_buf); free(pin.buf); return rc; }
            n_aux0 += (uint64_t)ob[6];
        }
        t1 = read_cntvct();

        if (!check_all_finite(out_f64, (size_t)hdr.n_batch * out_per_b)) {
            free(out_buf); free(pin.buf); return EXIT_NONFINITE_OUT;
        }
    } else if (hdr.mode == MODE_HESTON_GRID) {
        size_t n_k = (size_t)hdr.n_strikes, n_p = (size_t)hdr.n_batch;
        size_t need = 8U + 3U * n_k + 5U * n_p;
        if (in_doubles != need) { free(pin.buf); return EXIT_BAD_HEADER; }
        if (!check_all_finite(in_f64, need)) { free(pin.buf); return EXIT_DOMAIN_ERR; }
        double F = in_f64[0], T = in_f64[1], r = in_f64[2];
        const double *K_arr = in_f64 + 8;
        const double *C_mkt = K_arr + n_k;
        const double *w_arr = C_mkt + n_k;
        const double *v0_a = w_arr + n_k;
        const double *ka_a = v0_a + n_p;
        const double *th_a = ka_a + n_p;
        const double *sv_a = th_a + n_p;
        const double *rh_a = sv_a + n_p;
        if (!(F > 0.0 && T > 0.0)) { free(pin.buf); return EXIT_DOMAIN_ERR; }
        double sum_w_chk = 0.0;
        for (size_t m = 0; m < n_k; ++m) {
            if (!(K_arr[m] > 0.0 && w_arr[m] >= 0.0)) { free(pin.buf); return EXIT_DOMAIN_ERR; }
            sum_w_chk += w_arr[m];
        }
        if (!(sum_w_chk > 0.0)) { free(pin.buf); return EXIT_DOMAIN_ERR; }
        for (size_t p = 0; p < n_p; ++p) {
            if (!(v0_a[p] > 0.0 && ka_a[p] > 0.0 && th_a[p] > 0.0 &&
                  sv_a[p] > 0.0 && rh_a[p] > -1.0 && rh_a[p] < 1.0)) {
                free(pin.buf); return EXIT_DOMAIN_ERR;
            }
        }
        int summary_only = (hdr.flags & 1U) != 0U;
        uint64_t out_doubles_u64 = 4ULL * (uint64_t)n_p + (summary_only ? 0ULL : ((uint64_t)n_p * (uint64_t)n_k));
        if (out_doubles_u64 > (MAX_OUTPUT_BYTES - HEADER_BYTES) / sizeof(double)) {
            free(pin.buf); return EXIT_MMAP_FAIL;
        }
        size_t out_doubles = (size_t)out_doubles_u64;
        out_bytes = HEADER_BYTES + out_doubles * sizeof(double);
        out_buf = (uint8_t *)alloc_pretouched(out_bytes);
        if (!out_buf) { free(pin.buf); return EXIT_MMAP_FAIL; }
        double *out_f64 = (double *)(out_buf + HEADER_BYTES);
        double *sum_out = out_f64;
        double *prc_out = summary_only ? NULL : (out_f64 + 4U * n_p);

        double *k_log = (double *)alloc_pretouched(n_k * sizeof(double));
        double *s_scale = (double *)alloc_pretouched(n_k * sizeof(double));
        double *T_cos = (double *)alloc_pretouched(n_k * QUAD_N * sizeof(double));
        double *T_sin = (double *)alloc_pretouched(n_k * QUAD_N * sizeof(double));
        double *tmp_p = (double *)alloc_pretouched(n_k * sizeof(double));
        if (!k_log || !s_scale || !T_cos || !T_sin || !tmp_p) {
            free(k_log); free(s_scale); free(T_cos); free(T_sin); free(tmp_p);
            free(out_buf); free(pin.buf); return EXIT_MMAP_FAIL;
        }

        t0 = read_cntvct();
        double df = exp(-r * T);
        double sum_w = 0.0;
        for (size_t m = 0; m < n_k; ++m) {
            sum_w += w_arr[m];
            k_log[m] = log(F / K_arr[m]);
            s_scale[m] = df * sqrt(F * K_arr[m]);
            double *tc = T_cos + m * QUAD_N;
            double *ts = T_sin + m * QUAD_N;
            float64x2_t vkm = vdupq_n_f64(k_log[m]);
            for (int j = 0; j < QUAD_N; j += 4) {
                float64x2_t s0, c0, s1, c1;
                neon_sincos_4d(vmulq_f64(vld1q_f64(QUAD_U + j), vkm),
                               vmulq_f64(vld1q_f64(QUAD_U + j + 2), vkm),
                               &s0, &c0, &s1, &c1);
                vst1q_f64(tc + j, c0); vst1q_f64(tc + j + 2, c1);
                vst1q_f64(ts + j, s0); vst1q_f64(ts + j + 2, s1);
            }
        }
        double inv_sw = 1.0 / sum_w;

        double phi_re[QUAD_N] __attribute__((aligned(16)));
        double phi_im[QUAD_N] __attribute__((aligned(16)));
        double v_bar;
        for (size_t p = 0; p < n_p; ++p) {
            heston_stage_a_4node_simd(T, v0_a[p], ka_a[p], th_a[p], sv_a[p], rh_a[p], phi_re, phi_im, &v_bar);
            double *dst = summary_only ? tmp_p : (prc_out + p * n_k);
            heston_eval_strikes_4x_simd(F, T, df, K_arr, k_log, s_scale, T_cos, T_sin, n_k, phi_re, phi_im, v_bar, dst);

            /* Vectorized NEON RMSE + max_err (matched to ARM64!) */
            float64x2_t wsse_v = vdupq_n_f64(0.0);
            float64x2_t maxe_v = vdupq_n_f64(0.0);
            size_t m = 0;
            for (; m + 1 < n_k; m += 2) {
                float64x2_t pv = vld1q_f64(dst + m);
                float64x2_t e = vabsq_f64(vsubq_f64(pv, vld1q_f64(C_mkt + m)));
                maxe_v = vmaxq_f64(maxe_v, e);
                wsse_v = vfmaq_f64(wsse_v, vld1q_f64(w_arr + m), vmulq_f64(e, e));
            }
            double wsse = vaddvq_f64(wsse_v);
            double max_e = fmax(vgetq_lane_f64(maxe_v, 0), vgetq_lane_f64(maxe_v, 1));
            if (m < n_k) {
                double e = fabs(dst[m] - C_mkt[m]);
                if (e > max_e) max_e = e;
                wsse += w_arr[m] * e * e;
            }
            double feller = 2.0 * ka_a[p] * th_a[p] - sv_a[p] * sv_a[p];
            double fok = (feller > 0.0) ? 1.0 : 0.0;
            if (fok > 0.5) n_aux0++;
            sum_out[4 * p + 0] = sqrt(wsse * inv_sw);
            sum_out[4 * p + 1] = max_e;
            sum_out[4 * p + 2] = feller;
            sum_out[4 * p + 3] = fok;
        }
        t1 = read_cntvct();

        free(k_log); free(s_scale); free(T_cos); free(T_sin); free(tmp_p);
        if (!check_all_finite(out_f64, out_doubles)) {
            free(out_buf); free(pin.buf); return EXIT_NONFINITE_OUT;
        }
    } else if (hdr.mode == MODE_HESTON_CALIB) {
        size_t n_k = (size_t)hdr.n_strikes, n_s = (size_t)hdr.n_batch;
        size_t need = 8U + 3U * n_k + 5U * n_s;
        if (in_doubles != need || hdr.max_iter == 0) { free(pin.buf); return EXIT_BAD_HEADER; }
        if (!check_all_finite(in_f64, need)) { free(pin.buf); return EXIT_DOMAIN_ERR; }
        double F = in_f64[0], T = in_f64[1], r = in_f64[2];
        const double *K_arr = in_f64 + 8;
        const double *C_mkt = K_arr + n_k;
        const double *w_arr = C_mkt + n_k;
        const double *starts = w_arr + n_k;
        if (!(F > 0.0 && T > 0.0)) { free(pin.buf); return EXIT_DOMAIN_ERR; }
        double sum_w_chk = 0.0;
        for (size_t m = 0; m < n_k; ++m) {
            if (!(K_arr[m] > 0.0 && w_arr[m] >= 0.0)) { free(pin.buf); return EXIT_DOMAIN_ERR; }
            sum_w_chk += w_arr[m];
        }
        if (!(sum_w_chk > 0.0)) { free(pin.buf); return EXIT_DOMAIN_ERR; }
        for (size_t s = 0; s < n_s; ++s) {
            const double *st = starts + 5U * s;
            if (!(st[0] > 0.0 && st[1] > 0.0 && st[2] > 0.0 && st[3] > 0.0 && st[4] > -1.0 && st[4] < 1.0)) {
                free(pin.buf); return EXIT_DOMAIN_ERR;
            }
        }
        size_t out_per_s = 8U + n_k;
        out_bytes = HEADER_BYTES + n_s * out_per_s * sizeof(double);
        out_buf = (uint8_t *)alloc_pretouched(out_bytes);
        if (!out_buf) { free(pin.buf); return EXIT_MMAP_FAIL; }
        double *out_f64 = (double *)(out_buf + HEADER_BYTES);

        double *k_log = (double *)alloc_pretouched(n_k * sizeof(double));
        double *s_scale = (double *)alloc_pretouched(n_k * sizeof(double));
        double *T_cos = (double *)alloc_pretouched(n_k * QUAD_N * sizeof(double));
        double *T_sin = (double *)alloc_pretouched(n_k * QUAD_N * sizeof(double));
        double *work_p0 = (double *)alloc_pretouched(n_k * sizeof(double));
        double *work_pp = (double *)alloc_pretouched(n_k * sizeof(double));
        double *work_pm = (double *)alloc_pretouched(n_k * sizeof(double));
        double *work_J = (double *)alloc_pretouched(5U * n_k * sizeof(double));
        if (!k_log || !s_scale || !T_cos || !T_sin || !work_p0 || !work_pp || !work_pm || !work_J) {
            free(k_log); free(s_scale); free(T_cos); free(T_sin);
            free(work_p0); free(work_pp); free(work_pm); free(work_J);
            free(out_buf); free(pin.buf); return EXIT_MMAP_FAIL;
        }

        t0 = read_cntvct();
        double df = exp(-r * T);
        for (size_t m = 0; m < n_k; ++m) {
            k_log[m] = log(F / K_arr[m]);
            s_scale[m] = df * sqrt(F * K_arr[m]);
            double *tc = T_cos + m * QUAD_N;
            double *ts = T_sin + m * QUAD_N;
            float64x2_t vkm = vdupq_n_f64(k_log[m]);
            for (int j = 0; j < QUAD_N; j += 4) {
                float64x2_t s0, c0, s1, c1;
                neon_sincos_4d(vmulq_f64(vld1q_f64(QUAD_U + j), vkm),
                               vmulq_f64(vld1q_f64(QUAD_U + j + 2), vkm),
                               &s0, &c0, &s1, &c1);
                vst1q_f64(tc + j, c0); vst1q_f64(tc + j + 2, c1);
                vst1q_f64(ts + j, s0); vst1q_f64(ts + j + 2, s1);
            }
        }
        for (size_t s = 0; s < n_s; ++s) {
            double *os = out_f64 + s * out_per_s;
            rc = calib_heston_one_simd(
                F, T, df, K_arr, C_mkt, w_arr, k_log, s_scale, T_cos, T_sin, n_k,
                starts + 5U * s, hdr.max_iter, os, os + 8,
                work_p0, work_pp, work_pm, work_J
            );
            if (rc != EXIT_OK) {
                free(k_log); free(s_scale); free(T_cos); free(T_sin);
                free(work_p0); free(work_pp); free(work_pm); free(work_J);
                free(out_buf); free(pin.buf); return rc;
            }
        }
        t1 = read_cntvct();

        free(k_log); free(s_scale); free(T_cos); free(T_sin);
        free(work_p0); free(work_pp); free(work_pm); free(work_J);
        if (!check_all_finite(out_f64, n_s * out_per_s)) {
            free(out_buf); free(pin.buf); return EXIT_NONFINITE_OUT;
        }
    } else {
        /* MODE_ULP_PROBE */
        size_t n = (size_t)hdr.n_strikes;
        if (in_doubles != 2U * n) { free(pin.buf); return EXIT_BAD_HEADER; }
        if (!check_all_finite(in_f64, 2U * n)) { free(pin.buf); return EXIT_DOMAIN_ERR; }
        const double *xa = in_f64;
        const double *ya = in_f64 + n;
        out_bytes = HEADER_BYTES + 6U * n * sizeof(double);
        out_buf = (uint8_t *)alloc_pretouched(out_bytes);
        if (!out_buf) { free(pin.buf); return EXIT_MMAP_FAIL; }
        double *out_f64 = (double *)(out_buf + HEADER_BYTES);

        t0 = read_cntvct();
        for (size_t i = 0; i < n; i += 2) {
            float64x2_t vx = (i + 1 < n) ? vld1q_f64(xa + i) : vdupq_n_f64(xa[i]);
            float64x2_t vy = (i + 1 < n) ? vld1q_f64(ya + i) : vdupq_n_f64(ya[i]);
            float64x2_t ve = neon_exp_2d(vx);
            float64x2_t vl = neon_ln_2d(vx);
            float64x2_t vs, vc;
            neon_sincos_2d(vx, &vs, &vc);
            float64x2_t vat = neon_atan2_2d(vy, vx);
            float64x2_t vnc = neon_norm_cdf_2d(vx);

            double eb[2], lb[2], sb[2], cb[2], ab[2], nb[2];
            vst1q_f64(eb, ve); vst1q_f64(lb, vl); vst1q_f64(sb, vs);
            vst1q_f64(cb, vc); vst1q_f64(ab, vat); vst1q_f64(nb, vnc);
            for (size_t l = 0; l < 2 && (i + l) < n; ++l) {
                out_f64[6 * (i + l) + 0] = eb[l];
                out_f64[6 * (i + l) + 1] = lb[l];
                out_f64[6 * (i + l) + 2] = sb[l];
                out_f64[6 * (i + l) + 3] = cb[l];
                out_f64[6 * (i + l) + 4] = ab[l];
                out_f64[6 * (i + l) + 5] = nb[l];
            }
        }
        t1 = read_cntvct();
    }

    SmileOutHeader ohdr;
    ohdr.magic = MAGIC_OUT_U32;
    ohdr.version = PROTO_VERSION;
    ohdr.mode = hdr.mode;
    ohdr.status = 0U;
    ohdr.n_strikes = hdr.n_strikes;
    ohdr.n_batch = hdr.n_batch;
    ohdr.elapsed_ticks = t1 - t0;
    ohdr.cntfrq_hz = cntfrq;
    ohdr.n_aux0 = n_aux0;
    ohdr.n_aux1 = n_aux1;
    memcpy(out_buf, &ohdr, sizeof(ohdr));

    rc = write_safe_output(argv[2], out_buf, out_bytes, pin.st_dev, pin.st_ino);
    free(out_buf);
    free(pin.buf);
    return rc;
}
#else
#error "smile_c_simd.c requires AArch64 NEON"
#endif
