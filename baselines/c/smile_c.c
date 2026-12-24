/* Matched Scalar-C baseline for smile-silicon.
 * Compiled with: clang -O3 -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror -lm
 * Implements exact same 5 modes, 160-pt 2-panel Kahl-Jäckel GL + BS-CV Heston Little Trap,
 * cancellation-free Hagan SABR + Breeden-Litzenberger arb diagnostic + LM calibration,
 * strict negative-vol/negative-price & zero-weight guards, and pre-touched buffers outside timer.
 */

#include "smile_io.h"
#include "smile_quadrature.h"

static const double INV_SQRT_2 = 0.70710678118654752440084436210485;

static inline int is_finite_le0(double x) {
    return is_finite_f64(x) && x <= 0.0;
}

static inline int is_finite_lt0(double x) {
    return is_finite_f64(x) && x < 0.0;
}

static inline double norm_cdf_scalar(double z) {
    return 0.5 * erfc(-z * INV_SQRT_2);
}

static inline double bs76_call_scalar(double F, double K, double T, double df, double sigma) {
    double s = sigma * sqrt(T);
    double d1 = (log(F / K) + 0.5 * s * s) / s;
    double d2 = d1 - s;
    return df * (F * norm_cdf_scalar(d1) - K * norm_cdf_scalar(d2));
}

static inline double sabr_hagan_iv_scalar(
    double F, double K, double T, double alpha, double beta, double rho, double nu
) {
    double omb = 1.0 - beta;
    double y = log(F / K);
    double fk = F * K;
    double fk_pow = (omb == 0.0) ? 1.0 : exp(0.5 * omb * log(fk));
    double fk_pow2 = fk_pow * fk_pow;
    double y2 = y * y;
    double omb2 = omb * omb;
    double a_den = 1.0 + (omb2 / 24.0) * y2 + (omb2 * omb2 / 1920.0) * (y2 * y2);

    double z = (nu / alpha) * fk_pow * y;
    double sq = sqrt(1.0 - 2.0 * rho * z + z * z);
    double omr = 1.0 - rho;
    double sqp1 = sq + 1.0;
    double wz = (2.0 * omr + z * (1.0 + (z - 2.0 * rho) / sqp1)) / (omr * sqp1);
    double w = z * wz;
    double z_over_x;
    if (fabs(w) < 0.15) {
        double two_pw = 2.0 + w;
        double s = w / two_pw;
        double s2 = s * s;
        double poly = 1.0 + s2 * ((1.0 / 3.0) + s2 * ((1.0 / 5.0) + s2 * ((1.0 / 7.0) + s2 * ((1.0 / 9.0) + s2 * (1.0 / 11.0)))));
        z_over_x = two_pw / (2.0 * wz * poly);
    } else {
        double arg = (sq + z - rho) / omr;
        z_over_x = z / log(arg);
    }

    double c1 = (omb2 * alpha * alpha) / (24.0 * fk_pow2);
    double c2 = (0.25 * rho * beta * nu * alpha) / fk_pow;
    double c3 = ((2.0 - 3.0 * rho * rho) / 24.0) * nu * nu;
    return (alpha / (fk_pow * a_den)) * z_over_x * (1.0 + T * (c1 + c2 + c3));
}

static int eval_sabr_smile_scalar(
    const double *K_arr, uint64_t n,
    double F, double T, double r, double alpha, double beta, double rho, double nu, double dk_fd,
    double *out4, uint64_t *out_n_arb
) {
    double df = exp(-r * T);
    double erT = exp(r * T);
    uint64_t n_arb = 0;
    for (uint64_t i = 0; i < n; ++i) {
        double K = K_arr[i];
        double h = dk_fd;
        double h_cap = 0.25 * K;
        if (h > h_cap) h = h_cap;

        double sig0 = sabr_hagan_iv_scalar(F, K, T, alpha, beta, rho, nu);
        if (is_finite_le0(sig0)) return EXIT_DOMAIN_ERR;
        double sigm = sabr_hagan_iv_scalar(F, K - h, T, alpha, beta, rho, nu);
        if (is_finite_le0(sigm)) return EXIT_DOMAIN_ERR;
        double sigp = sabr_hagan_iv_scalar(F, K + h, T, alpha, beta, rho, nu);
        if (is_finite_le0(sigp)) return EXIT_DOMAIN_ERR;

        double c0 = bs76_call_scalar(F, K, T, df, sig0);
        if (is_finite_lt0(c0)) return EXIT_DOMAIN_ERR;
        double cm = bs76_call_scalar(F, K - h, T, df, sigm);
        if (is_finite_lt0(cm)) return EXIT_DOMAIN_ERR;
        double cp = bs76_call_scalar(F, K + h, T, df, sigp);
        if (is_finite_lt0(cp)) return EXIT_DOMAIN_ERR;

        double bl_dens = erT * (cp - 2.0 * c0 + cm) / (h * h);
        double flag = (bl_dens < -1e-14) ? 1.0 : 0.0;
        if (flag > 0.5) n_arb++;

        out4[4 * i + 0] = sig0;
        out4[4 * i + 1] = c0;
        out4[4 * i + 2] = bl_dens;
        out4[4 * i + 3] = flag;
    }
    *out_n_arb = n_arb;
    return EXIT_OK;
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

static int calib_sabr_one_scalar(
    const double *K_arr, const double *iv_mkt, const double *w_arr, uint64_t n,
    double F, double T, double r, double beta,
    double alpha, double rho, double nu, double dk_fd, uint64_t max_iter,
    double *summary8, double *out_smile4
) {
    double lam = 1e-3;
    double sse = 0.0;
    for (uint64_t i = 0; i < n; ++i) {
        double d = sabr_hagan_iv_scalar(F, K_arr[i], T, alpha, beta, rho, nu) - iv_mkt[i];
        sse += w_arr[i] * d * d;
    }

    uint64_t it_done = 0;
    for (uint64_t it = 0; it < max_iter; ++it) {
        it_done = it + 1;
        double H[3][3] = {{0.0}};
        double g[3] = {0.0};
        double da = 1e-6 * (alpha > 1e-2 ? alpha : 1e-2);
        double dr = 1e-6;
        double dn = 1e-6 * (nu > 1e-2 ? nu : 1e-2);

        for (uint64_t i = 0; i < n; ++i) {
            double K = K_arr[i];
            double w = w_arr[i];
            double f0 = sabr_hagan_iv_scalar(F, K, T, alpha, beta, rho, nu);
            double res = f0 - iv_mkt[i];
            double j0 = (sabr_hagan_iv_scalar(F, K, T, alpha + da, beta, rho, nu) -
                         sabr_hagan_iv_scalar(F, K, T, alpha - da, beta, rho, nu)) / (2.0 * da);
            double rp = clamp_d(rho + dr, -0.9995, 0.9995);
            double rm = clamp_d(rho - dr, -0.9995, 0.9995);
            double j1 = (sabr_hagan_iv_scalar(F, K, T, alpha, beta, rp, nu) -
                         sabr_hagan_iv_scalar(F, K, T, alpha, beta, rm, nu)) / (rp - rm);
            double np_ = nu + dn;
            double nm_ = (nu - dn > 1e-7) ? (nu - dn) : 1e-7;
            double j2 = (sabr_hagan_iv_scalar(F, K, T, alpha, beta, rho, np_) -
                         sabr_hagan_iv_scalar(F, K, T, alpha, beta, rho, nm_)) / (np_ - nm_);
            double J[3] = {j0, j1, j2};
            for (int a = 0; a < 3; ++a) {
                g[a] += w * J[a] * res;
                for (int b = a; b < 3; ++b) H[a][b] += w * J[a] * J[b];
            }
        }
        H[1][0] = H[0][1]; H[2][0] = H[0][2]; H[2][1] = H[1][2];

        double A[3][3], neg_g[3], step[3];
        for (int a = 0; a < 3; ++a) {
            neg_g[a] = -g[a];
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

        double new_sse = 0.0;
        for (uint64_t i = 0; i < n; ++i) {
            double d = sabr_hagan_iv_scalar(F, K_arr[i], T, na, beta, nr, nn) - iv_mkt[i];
            new_sse += w_arr[i] * d * d;
        }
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
    int rc = eval_sabr_smile_scalar(K_arr, n, F, T, r, alpha, beta, rho, nu, dk_fd, out_smile4, &n_arb);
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

static void heston_stage_a_scalar(
    double T, double v0, double kappa, double theta, double sigma_v, double rho,
    double *phi_re, double *phi_im, double *out_vbar
) {
    double kt = kappa * T;
    double decay_ratio;
    if (kt < 1e-6) {
        decay_ratio = 1.0 - 0.5 * kt + (kt * kt) / 6.0;
    } else {
        decay_ratio = (1.0 - exp(-kt)) / kt;
    }
    double v_bar = theta + (v0 - theta) * decay_ratio;
    if (v_bar < 1e-12) v_bar = 1e-12;
    *out_vbar = v_bar;

    double sv2 = sigma_v * sigma_v;
    double inv_sv2 = 1.0 / sv2;
    double a_over_sv2 = (kappa * theta) * inv_sv2;
    double br = kappa - 0.5 * rho * sigma_v;
    double neg_rho_sv = -rho * sigma_v;
    double half_vbar_T = 0.5 * v_bar * T;

    for (int j = 0; j < QUAD_N; ++j) {
        double u = QUAD_U[j];
        double u2p = QUAD_U2_P025[j];
        double bi = neg_rho_sv * u;
        double qr = br * br - bi * bi + sv2 * u2p;
        double qi = 2.0 * br * bi;
        double rq = sqrt(qr * qr + qi * qi);
        double dr, di;
        if (qr >= 0.0) {
            dr = sqrt(0.5 * (rq + qr));
            di = (dr > 0.0) ? (qi / (2.0 * dr)) : 0.0;
        } else {
            double ad = sqrt(0.5 * (rq - qr));
            di = (qi < 0.0) ? -ad : ad;
            dr = (ad > 0.0) ? (fabs(qi) / (2.0 * ad)) : 0.0;
        }

        double bmd_r = br - dr, bmd_i = bi - di;
        double bpd_r = br + dr, bpd_i = bi + di;
        double bpd_n2 = bpd_r * bpd_r + bpd_i * bpd_i;
        double gr = (bmd_r * bpd_r + bmd_i * bpd_i) / bpd_n2;
        double gi = (bmd_i * bpd_r - bmd_r * bpd_i) / bpd_n2;

        double ed = exp(-dr * T);
        double ang = -di * T;
        double er = ed * cos(ang);
        double ei = ed * sin(ang);

        double gEr = gr * er - gi * ei;
        double gEi = gr * ei + gi * er;
        double num_r = 1.0 - gEr, num_i = -gEi;
        double den_r = 1.0 - gr, den_i = -gi;
        double den_n2 = den_r * den_r + den_i * den_i;
        double wr = (num_r * den_r + num_i * den_i) / den_n2;
        double wi = (num_i * den_r - num_r * den_i) / den_n2;

        double lnw_r = 0.5 * log(wr * wr + wi * wi);
        double lnw_i = atan2(wi, wr);

        double oer = 1.0 - er, oei = -ei;
        double num_n2 = num_r * num_r + num_i * num_i;
        double q1_r = (oer * num_r + oei * num_i) / num_n2;
        double q1_i = (oei * num_r - oer * num_i) / num_n2;
        double Dr = inv_sv2 * (bmd_r * q1_r - bmd_i * q1_i);
        double Di = inv_sv2 * (bmd_r * q1_i + bmd_i * q1_r);

        double Cr = a_over_sv2 * (bmd_r * T - 2.0 * lnw_r);
        double Ci = a_over_sv2 * (bmd_i * T - 2.0 * lnw_i);

        double zr = Cr + Dr * v0;
        double zi = Ci + Di * v0;
        double ez = exp(zr);
        double phr = ez * cos(zi);
        double phi = ez * sin(zi);
        double pbs = exp(-half_vbar_T * u2p);
        double wj = QUAD_W[j];
        phi_re[j] = wj * (phr - pbs);
        phi_im[j] = wj * phi;
    }
}

static void heston_eval_strikes_scalar(
    double F, double T, double df,
    const double *K_arr, const double *k_log, const double *s_scale,
    const double *T_cos, const double *T_sin, uint64_t n_k,
    const double *phi_re, const double *phi_im, double v_bar,
    double *prices_out
) {
    double sig_cv = sqrt(v_bar);
    double s_sqrtT = sig_cv * sqrt(T);
    double half_s2 = 0.5 * s_sqrtT * s_sqrtT;
    double inv_s = 1.0 / s_sqrtT;

    for (uint64_t m = 0; m < n_k; ++m) {
        const double *tc = T_cos + m * QUAD_N;
        const double *ts = T_sin + m * QUAD_N;
        double acc = 0.0;
        for (int j = 0; j < QUAD_N; ++j) {
            acc += phi_re[j] * tc[j] - phi_im[j] * ts[j];
        }
        double d1 = (k_log[m] + half_s2) * inv_s;
        double d2 = d1 - s_sqrtT;
        double c_bs = df * (F * norm_cdf_scalar(d1) - K_arr[m] * norm_cdf_scalar(d2));
        prices_out[m] = c_bs - s_scale[m] * acc;
    }
}

static int calib_heston_one_scalar(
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

    double phi_re[QUAD_N], phi_im[QUAD_N], v_bar;
    heston_stage_a_scalar(T, th[0], th[1], th[2], th[3], th[4], phi_re, phi_im, &v_bar);
    heston_eval_strikes_scalar(F, T, df, K_arr, k_log, s_scale, T_cos, T_sin, n_k, phi_re, phi_im, v_bar, work_p0);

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
            double denom = tp[d] - tm[d];
            heston_stage_a_scalar(T, tp[0], tp[1], tp[2], tp[3], tp[4], phi_re, phi_im, &v_bar);
            heston_eval_strikes_scalar(F, T, df, K_arr, k_log, s_scale, T_cos, T_sin, n_k, phi_re, phi_im, v_bar, work_pp);
            heston_stage_a_scalar(T, tm[0], tm[1], tm[2], tm[3], tm[4], phi_re, phi_im, &v_bar);
            heston_eval_strikes_scalar(F, T, df, K_arr, k_log, s_scale, T_cos, T_sin, n_k, phi_re, phi_im, v_bar, work_pm);
            double inv_d = 1.0 / denom;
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

        heston_stage_a_scalar(T, cand[0], cand[1], cand[2], cand[3], cand[4], phi_re, phi_im, &v_bar);
        heston_eval_strikes_scalar(F, T, df, K_arr, k_log, s_scale, T_cos, T_sin, n_k, phi_re, phi_im, v_bar, work_pp);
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
        rc = eval_sabr_smile_scalar(K_arr, hdr.n_strikes, F, T, r, alpha, beta, rho, nu, dk_fd, out_f64, &n_aux0);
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
            rc = calib_sabr_one_scalar(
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
            for (int j = 0; j < QUAD_N; ++j) {
                double ang = QUAD_U[j] * k_log[m];
                tc[j] = cos(ang);
                ts[j] = sin(ang);
            }
        }
        double inv_sw = 1.0 / sum_w;

        double phi_re[QUAD_N], phi_im[QUAD_N], v_bar;
        for (size_t p = 0; p < n_p; ++p) {
            heston_stage_a_scalar(T, v0_a[p], ka_a[p], th_a[p], sv_a[p], rh_a[p], phi_re, phi_im, &v_bar);
            double *dst = summary_only ? tmp_p : (prc_out + p * n_k);
            heston_eval_strikes_scalar(F, T, df, K_arr, k_log, s_scale, T_cos, T_sin, n_k, phi_re, phi_im, v_bar, dst);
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
            for (int j = 0; j < QUAD_N; ++j) {
                double ang = QUAD_U[j] * k_log[m];
                tc[j] = cos(ang);
                ts[j] = sin(ang);
            }
        }
        for (size_t s = 0; s < n_s; ++s) {
            double *os = out_f64 + s * out_per_s;
            rc = calib_heston_one_scalar(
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
        for (size_t i = 0; i < n; ++i) {
            double x = xa[i], y = ya[i];
            out_f64[6 * i + 0] = exp(x);
            out_f64[6 * i + 1] = log(x);
            out_f64[6 * i + 2] = sin(x);
            out_f64[6 * i + 3] = cos(x);
            out_f64[6 * i + 4] = atan2(y, x);
            out_f64[6 * i + 5] = norm_cdf_scalar(x);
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
