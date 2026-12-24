/* Matched Fair NEON-C SIMD baseline for smile-silicon.
 * Compiled with: clang -O3 -mcpu=native -Wall -Wextra -Werror -lm
 * Uses genuine <arm_neon.h> float64x2_t SIMD intrinsics AND vectorized NEON
 * Estrin exp_2d, ln_2d, sincos_2d, atan2_2d, and Cody norm_cdf_2d (NO scalar libm handicap!).
 */

#include "smile_io.h"
#include "smile_quadrature.h"

#if defined(__aarch64__)
#include <arm_neon.h>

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

    /* Split k = k1 + k2 so subnormals (-1074 <= k < -1022) & large k stay exact */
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

static inline void neon_sincos_2d(float64x2_t x, float64x2_t *out_s, float64x2_t *out_c) {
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

static inline float64x2_t neon_atan2_2d(float64x2_t y, float64x2_t x) {
    const float64x2_t zero = vdupq_n_f64(0.0);
    const float64x2_t one = vdupq_n_f64(1.0);
    const float64x2_t t_pi8 = vdupq_n_f64(0.41421356237309504880168872420970);
    const float64x2_t pi4 = vdupq_n_f64(0.78539816339744830961566084581988);
    const float64x2_t pi2 = vdupq_n_f64(1.57079632679489661923132169163975);
    const float64x2_t pi = vdupq_n_f64(3.14159265358979323846264338327950);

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
    a = vbslq_f64(vcltq_f64(x, zero), vsubq_f64(pi, a), a);
    a = vbslq_f64(vcltq_f64(y, zero), vnegq_f64(a), a);
    return a;
}

static inline float64x2_t neon_norm_cdf_2d(float64x2_t z) {
    const float64x2_t zero = vdupq_n_f64(0.0);
    const float64x2_t half = vdupq_n_f64(0.5);
    const float64x2_t one = vdupq_n_f64(1.0);
    const float64x2_t inv_sq2 = vdupq_n_f64(0.70710678118654752440084436210485);
    const float64x2_t inv_sqpi = vdupq_n_f64(0.56418958354775628694807945156077);

    float64x2_t x = vmulq_f64(vnegq_f64(z), inv_sq2);
    float64x2_t y = vabsq_f64(x);

    /* Region 1: y <= 0.46875 */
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

    /* Region 2: 0.46875 < y <= 4.0 */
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

    /* Region 3: y > 4.0 */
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
    /* 1-FMA Dekker exact square of z */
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

static inline float64x2_t bs76_call_2d(
    float64x2_t F, float64x2_t K, float64x2_t sqrtT, float64x2_t df, float64x2_t sigma
) {
    float64x2_t s = vmulq_f64(sigma, sqrtT);
    float64x2_t half_s2 = vmulq_f64(vdupq_n_f64(0.5), vmulq_f64(s, s));
    float64x2_t d1 = vdivq_f64(vaddq_f64(neon_ln_2d(vdivq_f64(F, K)), half_s2), s);
    float64x2_t d2 = vsubq_f64(d1, s);
    return vmulq_f64(df, vsubq_f64(vmulq_f64(F, neon_norm_cdf_2d(d1)),
                                   vmulq_f64(K, neon_norm_cdf_2d(d2))));
}

static inline float64x2_t sabr_hagan_iv_2d(
    float64x2_t F, float64x2_t K, float64x2_t T,
    float64x2_t alpha, float64x2_t beta, float64x2_t rho, float64x2_t nu
) {
    const float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t omb = vsubq_f64(one, beta);
    float64x2_t y = neon_ln_2d(vdivq_f64(F, K));
    float64x2_t fk = vmulq_f64(F, K);
    float64x2_t fk_pow = neon_exp_2d(vmulq_f64(vmulq_f64(vdupq_n_f64(0.5), omb), neon_ln_2d(fk)));
    float64x2_t fk_pow2 = vmulq_f64(fk_pow, fk_pow);
    float64x2_t y2 = vmulq_f64(y, y);
    float64x2_t omb2 = vmulq_f64(omb, omb);
    float64x2_t a_den = vfmaq_f64(
        vfmaq_f64(one, vmulq_f64(omb2, vdupq_n_f64(1.0 / 24.0)), y2),
        vmulq_f64(vmulq_f64(omb2, omb2), vdupq_n_f64(1.0 / 1920.0)),
        vmulq_f64(y2, y2)
    );

    float64x2_t z = vmulq_f64(vmulq_f64(vdivq_f64(nu, alpha), fk_pow), y);
    uint64x2_t m_small = vcltq_f64(vabsq_f64(z), vdupq_n_f64(1e-4));

    float64x2_t r2 = vmulq_f64(rho, rho);
    /* t3 = rho * (5*r2 - 3) / 8 */
    float64x2_t t3 = vmulq_f64(vmulq_f64(rho, vsubq_f64(vmulq_f64(vdupq_n_f64(5.0), r2), vdupq_n_f64(3.0))), vdupq_n_f64(0.125));
    float64x2_t t2 = vmulq_f64(vsubq_f64(vmulq_f64(vdupq_n_f64(3.0), r2), one), vdupq_n_f64(1.0 / 6.0));
    float64x2_t t1 = vmulq_f64(vdupq_n_f64(0.5), rho);
    float64x2_t den_small = vfmaq_f64(one, z, vfmaq_f64(t1, z, vfmaq_f64(t2, z, t3)));
    float64x2_t zx_small = vdivq_f64(one, den_small);

    float64x2_t sq = vsqrtq_f64(vfmaq_f64(vfmsq_f64(one, vmulq_f64(vdupq_n_f64(2.0), rho), z), z, z));
    float64x2_t arg = vdivq_f64(vsubq_f64(vaddq_f64(sq, z), rho), vsubq_f64(one, rho));
    float64x2_t xz = neon_ln_2d(arg);
    float64x2_t zx_reg = vdivq_f64(z, vbslq_f64(m_small, one, xz));
    float64x2_t z_over_x = vbslq_f64(m_small, zx_small, zx_reg);

    float64x2_t c1 = vdivq_f64(vmulq_f64(omb2, vmulq_f64(alpha, alpha)), vmulq_f64(vdupq_n_f64(24.0), fk_pow2));
    float64x2_t c2 = vdivq_f64(vmulq_f64(vmulq_f64(vdupq_n_f64(0.25), rho), vmulq_f64(beta, vmulq_f64(nu, alpha))), fk_pow);
    float64x2_t c3 = vmulq_f64(vmulq_f64(vsubq_f64(vdupq_n_f64(2.0), vmulq_f64(vdupq_n_f64(3.0), r2)), vdupq_n_f64(1.0 / 24.0)),
                               vmulq_f64(nu, nu));
    float64x2_t corr = vfmaq_f64(one, T, vaddq_f64(vaddq_f64(c1, c2), c3));
    return vmulq_f64(vmulq_f64(vdivq_f64(alpha, vmulq_f64(fk_pow, a_den)), z_over_x), corr);
}

static uint64_t eval_sabr_smile_simd(
    const double *K_arr, uint64_t n,
    double F, double T, double r, double alpha, double beta, double rho, double nu, double dk_fd,
    double *out4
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
        float64x2_t sm = sabr_hagan_iv_2d(vF, vsubq_f64(K, h), vT, va, vb, vr, vn);
        float64x2_t sp = sabr_hagan_iv_2d(vF, vaddq_f64(K, h), vT, va, vb, vr, vn);
        float64x2_t c0 = bs76_call_2d(vF, K, vsT, vdf, s0);
        float64x2_t cm = bs76_call_2d(vF, vsubq_f64(K, h), vsT, vdf, sm);
        float64x2_t cp = bs76_call_2d(vF, vaddq_f64(K, h), vsT, vdf, sp);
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
        float64x2_t sm = sabr_hagan_iv_2d(vF, vsubq_f64(K, h), vT, va, vb, vr, vn);
        float64x2_t sp = sabr_hagan_iv_2d(vF, vaddq_f64(K, h), vT, va, vb, vr, vn);
        float64x2_t c0 = bs76_call_2d(vF, K, vsT, vdf, s0);
        float64x2_t cm = bs76_call_2d(vF, vsubq_f64(K, h), vsT, vdf, sm);
        float64x2_t cp = bs76_call_2d(vF, vaddq_f64(K, h), vsT, vdf, sp);
        float64x2_t bl = vdivq_f64(vmulq_f64(verT, vsubq_f64(vaddq_f64(cp, cm), vmulq_f64(vtwo, c0))), vmulq_f64(h, h));
        double bl0 = vgetq_lane_f64(bl, 0);
        double fl = (bl0 < -1e-14) ? 1.0 : 0.0;
        if (fl > 0.5) n_arb++;
        out4[4 * i + 0] = vgetq_lane_f64(s0, 0);
        out4[4 * i + 1] = vgetq_lane_f64(c0, 0);
        out4[4 * i + 2] = bl0;
        out4[4 * i + 3] = fl;
    }
    return n_arb;
}

static void heston_stage_a_simd(
    double T, double v0, double kappa, double theta, double sigma_v, double rho,
    double *phi_re, double *phi_im, double *out_vbar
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

    for (int j = 0; j < QUAD_N; j += 2) {
        float64x2_t u = vld1q_f64(QUAD_U + j);
        float64x2_t u2p = vld1q_f64(QUAD_U2_P025 + j);
        float64x2_t wj = vld1q_f64(QUAD_W + j);

        float64x2_t bi = vmulq_f64(vnrs, u);
        float64x2_t qr = vfmsq_f64(vfmaq_f64(vbr2, vsv2, u2p), bi, bi);
        float64x2_t qi = vmulq_f64(v2br, bi);
        float64x2_t rq = vsqrtq_f64(vfmaq_f64(vmulq_f64(qr, qr), qi, qi));

        uint64x2_t m_pos = vcgeq_f64(qr, zero);
        float64x2_t dr_p = vsqrtq_f64(vmaxq_f64(zero, vmulq_f64(half, vaddq_f64(rq, qr))));
        float64x2_t di_p = vdivq_f64(qi, vmulq_f64(two, vbslq_f64(vceqq_f64(dr_p, zero), one, dr_p)));
        float64x2_t ad = vsqrtq_f64(vmaxq_f64(zero, vmulq_f64(half, vsubq_f64(rq, qr))));
        uint64x2_t qi_sgn = vandq_u64(vreinterpretq_u64_f64(qi), sign_bit);
        float64x2_t di_n = vreinterpretq_f64_u64(vorrq_u64(vreinterpretq_u64_f64(ad), qi_sgn));
        float64x2_t dr_n = vdivq_f64(vabsq_f64(qi), vmulq_f64(two, vbslq_f64(vceqq_f64(ad, zero), one, ad)));
        float64x2_t dr = vbslq_f64(m_pos, dr_p, dr_n);
        float64x2_t di = vbslq_f64(m_pos, di_p, di_n);

        float64x2_t bmd_r = vsubq_f64(vbr, dr), bmd_i = vsubq_f64(bi, di);
        float64x2_t bpd_r = vaddq_f64(vbr, dr), bpd_i = vaddq_f64(bi, di);
        float64x2_t bpd_n2 = vfmaq_f64(vmulq_f64(bpd_r, bpd_r), bpd_i, bpd_i);
        float64x2_t gr = vdivq_f64(vfmaq_f64(vmulq_f64(bmd_r, bpd_r), bmd_i, bpd_i), bpd_n2);
        float64x2_t gi = vdivq_f64(vfmsq_f64(vmulq_f64(bmd_i, bpd_r), bmd_r, bpd_i), bpd_n2);

        float64x2_t ed = neon_exp_2d(vmulq_f64(vnegT, dr));
        float64x2_t es, ec;
        neon_sincos_2d(vmulq_f64(vnegT, di), &es, &ec);
        float64x2_t er = vmulq_f64(ed, ec);
        float64x2_t ei = vmulq_f64(ed, es);

        float64x2_t gEr = vfmsq_f64(vmulq_f64(gr, er), gi, ei);
        float64x2_t gEi = vfmaq_f64(vmulq_f64(gr, ei), gi, er);
        float64x2_t num_r = vsubq_f64(one, gEr), num_i = vnegq_f64(gEi);
        float64x2_t den_r = vsubq_f64(one, gr), den_i = vnegq_f64(gi);
        float64x2_t den_n2 = vfmaq_f64(vmulq_f64(den_r, den_r), den_i, den_i);
        float64x2_t wr = vdivq_f64(vfmaq_f64(vmulq_f64(num_r, den_r), num_i, den_i), den_n2);
        float64x2_t wi = vdivq_f64(vfmsq_f64(vmulq_f64(num_i, den_r), num_r, den_i), den_n2);

        float64x2_t lnw_r = vmulq_f64(half, neon_ln_2d(vfmaq_f64(vmulq_f64(wr, wr), wi, wi)));
        float64x2_t lnw_i = neon_atan2_2d(wi, wr);

        float64x2_t oer = vsubq_f64(one, er), oei = vnegq_f64(ei);
        float64x2_t num_n2 = vfmaq_f64(vmulq_f64(num_r, num_r), num_i, num_i);
        float64x2_t q1_r = vdivq_f64(vfmaq_f64(vmulq_f64(oer, num_r), oei, num_i), num_n2);
        float64x2_t q1_i = vdivq_f64(vfmsq_f64(vmulq_f64(oei, num_r), oer, num_i), num_n2);
        float64x2_t Dr = vmulq_f64(vinv_sv2, vfmsq_f64(vmulq_f64(bmd_r, q1_r), bmd_i, q1_i));
        float64x2_t Di = vmulq_f64(vinv_sv2, vfmaq_f64(vmulq_f64(bmd_r, q1_i), bmd_i, q1_r));

        float64x2_t Cr = vmulq_f64(va_sv2, vfmsq_f64(vmulq_f64(bmd_r, vT), two, lnw_r));
        float64x2_t Ci = vmulq_f64(va_sv2, vfmsq_f64(vmulq_f64(bmd_i, vT), two, lnw_i));

        float64x2_t zr = vfmaq_f64(Cr, Dr, vv0);
        float64x2_t zi = vfmaq_f64(Ci, Di, vv0);
        float64x2_t ez = neon_exp_2d(zr);
        float64x2_t zs, zc;
        neon_sincos_2d(zi, &zs, &zc);
        float64x2_t pbs = neon_exp_2d(vmulq_f64(vnhvt, u2p));

        vst1q_f64(phi_re + j, vmulq_f64(wj, vsubq_f64(vmulq_f64(ez, zc), pbs)));
        vst1q_f64(phi_im + j, vmulq_f64(wj, vmulq_f64(ez, zs)));
    }
}

static void heston_eval_strikes_simd(
    double F, double T, double df,
    const double *K_arr, const double *k_log, const double *s_scale,
    const double *T_cos, const double *T_sin, uint64_t n_k,
    const double *phi_re, const double *phi_im, double v_bar,
    double *prices_out
) {
    double s_sqrtT = sqrt(v_bar * T);
    float64x2_t vF = vdupq_n_f64(F);
    float64x2_t vdf = vdupq_n_f64(df);
    float64x2_t vs = vdupq_n_f64(s_sqrtT);
    float64x2_t vhs2 = vdupq_n_f64(0.5 * s_sqrtT * s_sqrtT);
    float64x2_t vinvs = vdupq_n_f64(1.0 / s_sqrtT);

    uint64_t m = 0;
    for (; m + 1 < n_k; m += 2) {
        const double *tc0 = T_cos + m * QUAD_N;
        const double *ts0 = T_sin + m * QUAD_N;
        const double *tc1 = T_cos + (m + 1) * QUAD_N;
        const double *ts1 = T_sin + (m + 1) * QUAD_N;
        float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
        float64x2_t b0 = vdupq_n_f64(0.0), b1 = vdupq_n_f64(0.0);
        for (int j = 0; j < QUAD_N; j += 4) {
            float64x2_t pr0 = vld1q_f64(phi_re + j);
            float64x2_t pi0 = vld1q_f64(phi_im + j);
            float64x2_t pr1 = vld1q_f64(phi_re + j + 2);
            float64x2_t pi1 = vld1q_f64(phi_im + j + 2);
            a0 = vfmsq_f64(vfmaq_f64(a0, pr0, vld1q_f64(tc0 + j)), pi0, vld1q_f64(ts0 + j));
            a1 = vfmsq_f64(vfmaq_f64(a1, pr1, vld1q_f64(tc0 + j + 2)), pi1, vld1q_f64(ts0 + j + 2));
            b0 = vfmsq_f64(vfmaq_f64(b0, pr0, vld1q_f64(tc1 + j)), pi0, vld1q_f64(ts1 + j));
            b1 = vfmsq_f64(vfmaq_f64(b1, pr1, vld1q_f64(tc1 + j + 2)), pi1, vld1q_f64(ts1 + j + 2));
        }
        float64x2_t sum_ab = vpaddq_f64(vaddq_f64(a0, a1), vaddq_f64(b0, b1));
        float64x2_t vk = vld1q_f64(k_log + m);
        float64x2_t vK = vld1q_f64(K_arr + m);
        float64x2_t vscl = vld1q_f64(s_scale + m);
        float64x2_t d1 = vmulq_f64(vaddq_f64(vk, vhs2), vinvs);
        float64x2_t d2 = vsubq_f64(d1, vs);
        float64x2_t c_bs = vmulq_f64(vdf, vsubq_f64(vmulq_f64(vF, neon_norm_cdf_2d(d1)),
                                                    vmulq_f64(vK, neon_norm_cdf_2d(d2))));
        vst1q_f64(prices_out + m, vfmsq_f64(c_bs, vscl, sum_ab));
    }
    if (m < n_k) {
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

static int solve_3x3(double A[3][3], const double b[3], double x[3]) {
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

static int solve_5x5(double A[5][5], const double b[5], double x[5]) {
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

static void calib_sabr_one_simd(
    const double *K_arr, const double *iv_mkt, const double *w_arr, uint64_t n,
    double F, double T, double r, double beta,
    double alpha, double rho, double nu, double dk_fd, uint64_t max_iter,
    double *summary8, double *out_smile4
) {
    float64x2_t vF = vdupq_n_f64(F), vT = vdupq_n_f64(T), vb = vdupq_n_f64(beta);
    double lam = 1e-3;
    double sse = 0.0;
    for (uint64_t i = 0; i < n; i += 2) {
        float64x2_t K = (i + 1 < n) ? vld1q_f64(K_arr + i) : vdupq_n_f64(K_arr[i]);
        float64x2_t iv = (i + 1 < n) ? vld1q_f64(iv_mkt + i) : vdupq_n_f64(iv_mkt[i]);
        float64x2_t w = (i + 1 < n) ? vld1q_f64(w_arr + i) : vdupq_n_f64(w_arr[i]);
        float64x2_t d = vsubq_f64(sabr_hagan_iv_2d(vF, K, vT, vdupq_n_f64(alpha), vb, vdupq_n_f64(rho), vdupq_n_f64(nu)), iv);
        float64x2_t term = vmulq_f64(w, vmulq_f64(d, d));
        sse += vgetq_lane_f64(term, 0);
        if (i + 1 < n) sse += vgetq_lane_f64(term, 1);
    }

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

            float64x2_t res = vsubq_f64(sabr_hagan_iv_2d(vF, K, vT, va, vb, vr, vn), iv);
            float64x2_t j0 = vmulq_f64(vsubq_f64(sabr_hagan_iv_2d(vF, K, vT, vap, vb, vr, vn),
                                                 sabr_hagan_iv_2d(vF, K, vT, vam, vb, vr, vn)), inv_da);
            float64x2_t j1 = vmulq_f64(vsubq_f64(sabr_hagan_iv_2d(vF, K, vT, va, vb, vrp, vn),
                                                 sabr_hagan_iv_2d(vF, K, vT, va, vb, vrm, vn)), inv_dr);
            float64x2_t j2 = vmulq_f64(vsubq_f64(sabr_hagan_iv_2d(vF, K, vT, va, vb, vr, vnp),
                                                 sabr_hagan_iv_2d(vF, K, vT, va, vb, vr, vnm)), inv_dn);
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
        double new_sse = 0.0;
        for (uint64_t i = 0; i < n; i += 2) {
            float64x2_t K = (i + 1 < n) ? vld1q_f64(K_arr + i) : vdupq_n_f64(K_arr[i]);
            float64x2_t iv = (i + 1 < n) ? vld1q_f64(iv_mkt + i) : vdupq_n_f64(iv_mkt[i]);
            float64x2_t w = (i + 1 < n) ? vld1q_f64(w_arr + i) : vdupq_n_f64(w_arr[i]);
            float64x2_t d = vsubq_f64(sabr_hagan_iv_2d(vF, K, vT, vna, vb, vnr, vnn), iv);
            float64x2_t term = vmulq_f64(w, vmulq_f64(d, d));
            new_sse += vgetq_lane_f64(term, 0);
            if (i + 1 < n) new_sse += vgetq_lane_f64(term, 1);
        }
        if (new_sse < sse) {
            double rel_step = fmax(fabs(na - alpha) / fmax(alpha, 1e-4),
                                   fmax(fabs(nr - rho), fabs(nn - nu) / fmax(nu, 1e-4)));
            double dsse = sse - new_sse;
            alpha = na; rho = nr; nu = nn; sse = new_sse;
            lam = fmax(lam / 3.0, 1e-12);
            if (rel_step < 1e-10 || dsse < 1e-20) break;
        } else {
            lam = fmin(lam * 5.0, 1e12);
        }
    }

    uint64_t n_arb = eval_sabr_smile_simd(K_arr, n, F, T, r, alpha, beta, rho, nu, dk_fd, out_smile4);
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
    summary8[3] = sqrt(w_sse / (sum_w > 0.0 ? sum_w : 1.0));
    summary8[4] = max_err;
    summary8[5] = (double)it_done;
    summary8[6] = (double)n_arb;
    summary8[7] = 0.0;
}

static void calib_heston_one_simd(
    double F, double T, double df,
    const double *K_arr, const double *C_mkt, const double *w_arr,
    const double *k_log, const double *s_scale,
    const double *T_cos, const double *T_sin, uint64_t n_k,
    const double start5[5], uint64_t max_iter,
    double *summary8, double *prices_out,
    double *work_p0, double *work_pp, double *work_pm, double *work_J
) {
    static const double LO[5] = {1e-4, 0.05, 1e-4, 0.02, -0.995};
    static const double HI[5] = {4.0, 25.0, 4.0, 4.0, 0.995};
    static const double EPS[5] = {1e-5, 1e-4, 1e-5, 1e-4, 1e-4};

    double th[5];
    for (int d = 0; d < 5; ++d) th[d] = clamp_d(start5[d], LO[d], HI[d]);

    double phi_re[QUAD_N] __attribute__((aligned(16)));
    double phi_im[QUAD_N] __attribute__((aligned(16)));
    double v_bar;
    heston_stage_a_simd(T, th[0], th[1], th[2], th[3], th[4], phi_re, phi_im, &v_bar);
    heston_eval_strikes_simd(F, T, df, K_arr, k_log, s_scale, T_cos, T_sin, n_k, phi_re, phi_im, v_bar, work_p0);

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
            heston_stage_a_simd(T, tp[0], tp[1], tp[2], tp[3], tp[4], phi_re, phi_im, &v_bar);
            heston_eval_strikes_simd(F, T, df, K_arr, k_log, s_scale, T_cos, T_sin, n_k, phi_re, phi_im, v_bar, work_pp);
            heston_stage_a_simd(T, tm[0], tm[1], tm[2], tm[3], tm[4], phi_re, phi_im, &v_bar);
            heston_eval_strikes_simd(F, T, df, K_arr, k_log, s_scale, T_cos, T_sin, n_k, phi_re, phi_im, v_bar, work_pm);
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

        heston_stage_a_simd(T, cand[0], cand[1], cand[2], cand[3], cand[4], phi_re, phi_im, &v_bar);
        heston_eval_strikes_simd(F, T, df, K_arr, k_log, s_scale, T_cos, T_sin, n_k, phi_re, phi_im, v_bar, work_pp);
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

    memcpy(prices_out, work_p0, n_k * sizeof(double));
    double sum_w = 0.0;
    for (uint64_t m = 0; m < n_k; ++m) sum_w += w_arr[m];
    summary8[0] = th[0];
    summary8[1] = th[1];
    summary8[2] = th[2];
    summary8[3] = th[3];
    summary8[4] = th[4];
    summary8[5] = sqrt(sse / (sum_w > 0.0 ? sum_w : 1.0));
    summary8[6] = 2.0 * th[1] * th[2] - th[3] * th[3];
    summary8[7] = (double)it_done;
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
        out_buf = (uint8_t *)calloc(1, out_bytes);
        if (!out_buf) { free(pin.buf); return EXIT_MMAP_FAIL; }
        double *out_f64 = (double *)(out_buf + HEADER_BYTES);

        t0 = read_cntvct();
        n_aux0 = eval_sabr_smile_simd(K_arr, hdr.n_strikes, F, T, r, alpha, beta, rho, nu, dk_fd, out_f64);
        t1 = read_cntvct();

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
            for (uint64_t i = 0; i < hdr.n_strikes; ++i) {
                if (!(K_arr[i] > 0.0 && iv[i] > 0.0 && w[i] >= 0.0)) {
                    free(pin.buf); return EXIT_DOMAIN_ERR;
                }
            }
        }
        size_t out_per_b = 8U + 4U * (size_t)hdr.n_strikes;
        out_bytes = HEADER_BYTES + (size_t)hdr.n_batch * out_per_b * sizeof(double);
        out_buf = (uint8_t *)calloc(1, out_bytes);
        if (!out_buf) { free(pin.buf); return EXIT_MMAP_FAIL; }
        double *out_f64 = (double *)(out_buf + HEADER_BYTES);

        t0 = read_cntvct();
        for (uint64_t b = 0; b < hdr.n_batch; ++b) {
            const double *p = in_f64 + b * per_b;
            const double *K_arr = p + 8;
            const double *iv = K_arr + hdr.n_strikes;
            const double *w = iv + hdr.n_strikes;
            double *ob = out_f64 + b * out_per_b;
            calib_sabr_one_simd(
                K_arr, iv, w, hdr.n_strikes,
                p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], hdr.max_iter,
                ob, ob + 8
            );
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
        for (size_t m = 0; m < n_k; ++m) {
            if (!(K_arr[m] > 0.0 && w_arr[m] >= 0.0)) { free(pin.buf); return EXIT_DOMAIN_ERR; }
        }
        for (size_t p = 0; p < n_p; ++p) {
            if (!(v0_a[p] > 0.0 && ka_a[p] > 0.0 && th_a[p] > 0.0 &&
                  sv_a[p] > 0.0 && rh_a[p] > -1.0 && rh_a[p] < 1.0)) {
                free(pin.buf); return EXIT_DOMAIN_ERR;
            }
        }
        int summary_only = (hdr.flags & 1U) != 0U;
        size_t out_doubles = 4U * n_p + (summary_only ? 0U : (n_p * n_k));
        out_bytes = HEADER_BYTES + out_doubles * sizeof(double);
        out_buf = (uint8_t *)calloc(1, out_bytes);
        if (!out_buf) { free(pin.buf); return EXIT_MMAP_FAIL; }
        double *out_f64 = (double *)(out_buf + HEADER_BYTES);
        double *sum_out = out_f64;
        double *prc_out = summary_only ? NULL : (out_f64 + 4U * n_p);

        double *k_log = (double *)malloc(n_k * sizeof(double));
        double *s_scale = (double *)malloc(n_k * sizeof(double));
        double *T_cos = (double *)malloc(n_k * QUAD_N * sizeof(double));
        double *T_sin = (double *)malloc(n_k * QUAD_N * sizeof(double));
        double *tmp_p = (double *)malloc(n_k * sizeof(double));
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
            for (int j = 0; j < QUAD_N; j += 2) {
                float64x2_t s, c;
                neon_sincos_2d(vmulq_f64(vld1q_f64(QUAD_U + j), vkm), &s, &c);
                vst1q_f64(tc + j, c);
                vst1q_f64(ts + j, s);
            }
        }
        double inv_sw = (sum_w > 0.0) ? (1.0 / sum_w) : 1.0;

        double phi_re[QUAD_N] __attribute__((aligned(16)));
        double phi_im[QUAD_N] __attribute__((aligned(16)));
        double v_bar;
        for (size_t p = 0; p < n_p; ++p) {
            heston_stage_a_simd(T, v0_a[p], ka_a[p], th_a[p], sv_a[p], rh_a[p], phi_re, phi_im, &v_bar);
            double *dst = summary_only ? tmp_p : (prc_out + p * n_k);
            heston_eval_strikes_simd(F, T, df, K_arr, k_log, s_scale, T_cos, T_sin, n_k, phi_re, phi_im, v_bar, dst);
            double wsse = 0.0, max_e = 0.0;
            for (size_t m = 0; m < n_k; ++m) {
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
        for (size_t m = 0; m < n_k; ++m) {
            if (!(K_arr[m] > 0.0 && w_arr[m] >= 0.0)) { free(pin.buf); return EXIT_DOMAIN_ERR; }
        }
        for (size_t s = 0; s < n_s; ++s) {
            const double *st = starts + 5U * s;
            if (!(st[0] > 0.0 && st[1] > 0.0 && st[2] > 0.0 && st[3] > 0.0 && st[4] > -1.0 && st[4] < 1.0)) {
                free(pin.buf); return EXIT_DOMAIN_ERR;
            }
        }
        size_t out_per_s = 8U + n_k;
        out_bytes = HEADER_BYTES + n_s * out_per_s * sizeof(double);
        out_buf = (uint8_t *)calloc(1, out_bytes);
        if (!out_buf) { free(pin.buf); return EXIT_MMAP_FAIL; }
        double *out_f64 = (double *)(out_buf + HEADER_BYTES);

        double *k_log = (double *)malloc(n_k * sizeof(double));
        double *s_scale = (double *)malloc(n_k * sizeof(double));
        double *T_cos = (double *)malloc(n_k * QUAD_N * sizeof(double));
        double *T_sin = (double *)malloc(n_k * QUAD_N * sizeof(double));
        double *work_p0 = (double *)malloc(n_k * sizeof(double));
        double *work_pp = (double *)malloc(n_k * sizeof(double));
        double *work_pm = (double *)malloc(n_k * sizeof(double));
        double *work_J = (double *)malloc(5U * n_k * sizeof(double));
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
            for (int j = 0; j < QUAD_N; j += 2) {
                float64x2_t s, c;
                neon_sincos_2d(vmulq_f64(vld1q_f64(QUAD_U + j), vkm), &s, &c);
                vst1q_f64(tc + j, c);
                vst1q_f64(ts + j, s);
            }
        }
        for (size_t s = 0; s < n_s; ++s) {
            double *os = out_f64 + s * out_per_s;
            calib_heston_one_simd(
                F, T, df, K_arr, C_mkt, w_arr, k_log, s_scale, T_cos, T_sin, n_k,
                starts + 5U * s, hdr.max_iter, os, os + 8,
                work_p0, work_pp, work_pm, work_J
            );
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
        out_buf = (uint8_t *)calloc(1, out_bytes);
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
