#pragma once
// Device-side Full Polarized GRRT for Kerr GRMHD (Stokes I, Q, U, V).
// Included by render.cu after PF, KP, pcv, GrmPt, grmhd_sample, synch_j, and spot_density_f.
// Matrix-free templated FP32/FP64 port of core/include/bhs/polarized_rt.hpp + Walker-Penrose screen initialization.

namespace pol {

namespace pm {

__device__ __forceinline__ float sqrt_(float x) { return sqrtf(x); }
__device__ __forceinline__ double sqrt_(double x) { return sqrt(x); }
__device__ __forceinline__ float rsqrt_(float x) { return rsqrtf(x); }
__device__ __forceinline__ double rsqrt_(double x) { return rsqrt(x); }
__device__ __forceinline__ float cbrt_(float x) { return cbrtf(x); }
__device__ __forceinline__ double cbrt_(double x) { return cbrt(x); }
__device__ __forceinline__ float exp_(float x) { return expf(x); }
__device__ __forceinline__ double exp_(double x) { return exp(x); }
__device__ __forceinline__ float expm1_(float x) { return expm1f(x); }
__device__ __forceinline__ double expm1_(double x) { return expm1(x); }
__device__ __forceinline__ float log_(float x) { return logf(x); }
__device__ __forceinline__ double log_(double x) { return log(x); }
__device__ __forceinline__ float log1p_(float x) { return log1pf(x); }
__device__ __forceinline__ double log1p_(double x) { return log1p(x); }
__device__ __forceinline__ float cos_(float x) { return cosf(x); }
__device__ __forceinline__ double cos_(double x) { return cos(x); }
__device__ __forceinline__ float sin_(float x) { return sinf(x); }
__device__ __forceinline__ double sin_(double x) { return sin(x); }
__device__ __forceinline__ void sincos_(float x, float* s, float* c) { sincosf(x, s, c); }
__device__ __forceinline__ void sincos_(double x, double* s, double* c) { sincos(x, s, c); }
__device__ __forceinline__ float atan2_(float y, float x) { return atan2f(y, x); }
__device__ __forceinline__ double atan2_(double y, double x) { return atan2(y, x); }
__device__ __forceinline__ float hypot_(float a, float b) { return hypotf(a, b); }
__device__ __forceinline__ double hypot_(double a, double b) { return hypot(a, b); }
__device__ __forceinline__ float fabs_(float x) { return fabsf(x); }
__device__ __forceinline__ double fabs_(double x) { return fabs(x); }
__device__ __forceinline__ float fmin_(float a, float b) { return fminf(a, b); }
__device__ __forceinline__ double fmin_(double a, double b) { return fmin(a, b); }
__device__ __forceinline__ float fmax_(float a, float b) { return fmaxf(a, b); }
__device__ __forceinline__ double fmax_(double a, double b) { return fmax(a, b); }

}  // namespace pm

namespace detail {

template <class F>
__device__ __forceinline__ void bessel_poly_large(F z, F& p0, F& p1) {
  const F u = F(2) / z;
  p0 = F(1.25331414) + u * (F(-0.07832358) + u * (F(0.02189568) + u * (F(-0.01062446) +
       u * (F(0.00587872) + u * (F(-0.00251540) + u * F(0.00053208))))));
  p1 = F(1.25331414) + u * (F(0.23498619) + u * (F(-0.03655620) + u * (F(0.01504268) +
       u * (F(-0.00780353) + u * (F(0.00325614) + u * F(-0.00068245))))));
}

template <class F>
__device__ __forceinline__ void bessel_k01_small(F z, F& k0, F& k1) {
  const F lz = pm::log_(F(0.5) * z);
  const F y = (z / F(3.75)) * (z / F(3.75));
  const F w = F(0.25) * z * z;
  const F i0 = F(1) + y * (F(3.5156229) + y * (F(3.0899424) + y * (F(1.2067492) +
               y * (F(0.2659732) + y * (F(0.0360768) + y * F(0.0045813))))));
  const F i1 = z * (F(0.5) + y * (F(0.87890594) + y * (F(0.51498869) + y * (F(0.15084934) +
               y * (F(0.02658733) + y * (F(0.00301532) + y * F(0.00032411)))))));
  k0 = -lz * i0 + (F(-0.57721566) + w * (F(0.42278420) + w * (F(0.23069756) + w * (F(0.03488590) +
       w * (F(0.00262698) + w * (F(0.00010750) + w * F(0.0000074)))))));
  k1 = lz * i1 + (F(1) / z) * (F(1) + w * (F(0.15443144) + w * (F(-0.67278579) + w * (F(-0.18156897) +
       w * (F(-0.01919402) + w * (F(-0.00110404) + w * F(-0.00004686)))))));
}

template <class F>
__device__ __forceinline__ F bessel_asymp_scaled(F nu, F z) {
  const F a = F(4) * nu * nu;
  const F inv8z = F(1) / (F(8) * z);
  return F(1) + (a - F(1)) * inv8z * (F(1) + (a - F(9)) * (F(0.5) * inv8z) * (F(1) + (a - F(25)) * (inv8z / F(3))));
}

template <class F>
__device__ __forceinline__ F phi1(F x) {
  if (pm::fabs_(x) <= F(1e-4)) {
    return F(1) - x * (F(0.5) - x * (F(1.0 / 6.0) - x * (F(1.0 / 24.0) - x / F(120.0))));
  }
  return -pm::expm1_(-x) / x;
}

template <class F>
__device__ __forceinline__ void exp_moments(F tau, F m[5]) {
  if (tau <= F(0.5)) {
    for (int n = 0; n <= 4; ++n) {
      F s = F(0), term = F(1);
      for (int k = 0; k <= 8; ++k) {
        s += term / F(n + k + 1);
        term *= -tau / F(k + 1);
      }
      m[n] = s;
    }
  } else {
    const F e = pm::exp_(-tau);
    const F inv = F(1) / tau;
    m[0] = (F(1) - e) * inv;
    for (int n = 1; n <= 4; ++n) {
      m[n] = (F(n) * m[n - 1] - e) * inv;
    }
  }
}

}  // namespace detail

template <class F>
__device__ __forceinline__ void K01_over_K2(F z, F& k0_k2, F& k1_k2) {
  if (!(z > F(0))) {
    k0_k2 = F(0);
    k1_k2 = F(0);
    return;
  }
  if (z <= F(2)) {
    F k0 = F(0), k1 = F(0);
    detail::bessel_k01_small<F>(z, k0, k1);
    const F k2 = k0 + F(2) * k1 / z;
    k0_k2 = k0 / k2;
    k1_k2 = k1 / k2;
    return;
  }
  if (z <= F(500)) {
    F p0 = F(0), p1 = F(0);
    detail::bessel_poly_large<F>(z, p0, p1);
    const F p2 = p0 + F(2) * p1 / z;
    k0_k2 = p0 / p2;
    k1_k2 = p1 / p2;
    return;
  }
  const F a2 = detail::bessel_asymp_scaled<F>(F(2), z);
  k0_k2 = detail::bessel_asymp_scaled<F>(F(0), z) / a2;
  k1_k2 = detail::bessel_asymp_scaled<F>(F(1), z) / a2;
}

template <class F>
struct PolCoeffsT {
  F jI = F(0), jQ = F(0), jU = F(0), jV = F(0);
  F aI = F(0), aQ = F(0), aU = F(0), aV = F(0);
  F rQ = F(0), rV = F(0), rU = F(0);
};

template <class F>
__device__ __forceinline__ PolCoeffsT<F> coeffs_aligned(F ne, F Theta_e, F B, F cos_thB, F nu, int emis_model) {
  PolCoeffsT<F> out{};
  if (!(ne > F(0)) || !(Theta_e > F(0)) || !(B > F(0)) || !(nu > F(0))) return out;

  const F cth = pm::fmin_(F(1), pm::fmax_(F(-1), cos_thB));
  const F sth = pm::sqrt_(pm::fmax_(F(0), F(1) - cth * cth));
  const F nuB_GHz = F(synch::kE / (2.0 * M_PI * synch::kMe * synch::kC) * 1e-9) * B;
  const F nuB = nuB_GHz * F(1e9);
  const F nu_GHz = nu * F(1e-9);
  const F z = F(1) / Theta_e;

  if (sth > F(0)) {
    const F jI = synch_j<F>(emis_model, ne, Theta_e, nuB, sth, nu);
    if (jI > F(0) && isfinite(jI)) {
      const F nu_c = F(1.5) * nuB * sth * Theta_e * Theta_e;
      const F x = nu / nu_c;
      if (x > F(0)) {
        const F c = pm::cbrt_(x);
        const F inv_c = F(1) / c;
        const F inv_c2 = inv_c * inv_c;
        const F ii_norm = F(1) + F(1.92) * inv_c + F(0.9977) * inv_c2;
        const F iq_norm = F(1) + F(0.932) * inv_c + F(0.4998) * inv_c2;
        const F iv_norm = inv_c + F(1.855) * inv_c2 + F(0.9428) * inv_c2 * inv_c;

        out.jI = jI;
        out.jQ = (ii_norm > F(0)) ? -jI * (iq_norm / ii_norm) : F(0);
        out.jV = (ii_norm > F(0)) ? jI * (cth / (Theta_e * sth)) * (iv_norm / ii_norm) : F(0);

        const F jp = pm::hypot_(out.jQ, out.jV);
        const F jmax = F(0.99) * jI;
        if (jp > jmax && jp > F(0)) {
          const F scale = jmax / jp;
          out.jQ *= scale;
          out.jV *= scale;
        }

        const F xp = F(synch::kH / (synch::kMe * synch::kC * synch::kC)) * nu / Theta_e;
        if (xp <= F(80) && xp > F(0)) {
          constexpr F kBnuPref = F(2.0 * synch::kH / (synch::kC * synch::kC) * 1e27);
          const F Bnu = kBnuPref * (nu_GHz * nu_GHz * nu_GHz) / pm::expm1_(xp);
          if (Bnu > F(0)) {
            out.aI = out.jI / Bnu;
            out.aQ = out.jQ / Bnu;
            out.aV = out.jV / Bnu;
          }
        }
      }
    }
  }

  const F Xf = Theta_e * pm::sqrt_(F(1.4142135623730951 * 1000.0) * sth * nuB / nu);
  const bhs::pol::FaradayFits<F> fit = bhs::pol::faraday_fits<F>(Xf);  // bhs/faraday_fits.hpp, the same code as the core

  F r0 = F(0), r1 = F(0);
  K01_over_K2<F>(z, r0, r1);

  constexpr F kReC_GHz = F((synch::kE * synch::kE) / (synch::kMe * synch::kC) * 1e-9);
  out.rV = (F(2) * ne * kReC_GHz * nuB_GHz * cth / (nu_GHz * nu_GHz)) * r0 * fit.g;
  out.rQ = -(ne * kReC_GHz * (nuB_GHz * nuB_GHz) * sth * sth / (nu_GHz * nu_GHz * nu_GHz)) * (r1 + F(6) * Theta_e) * fit.f;
  return out;
}

template <class F>
__device__ __forceinline__ void rotate_stokes_basis(F two_chi, F& Q, F& U) {
  F s, c;
  pm::sincos_(two_chi, &s, &c);
  const F q = c * Q - s * U;
  const F u = s * Q + c * U;
  Q = q;
  U = u;
}

template <class F>
__device__ __forceinline__ PolCoeffsT<F> rotate_coeffs(const PolCoeffsT<F>& c_aligned, F chi) {
  PolCoeffsT<F> c = c_aligned;
  const F two_chi = F(2) * chi;
  rotate_stokes_basis<F>(two_chi, c.jQ, c.jU);
  rotate_stokes_basis<F>(two_chi, c.aQ, c.aU);
  rotate_stokes_basis<F>(two_chi, c.rQ, c.rU);
  return c;
}

// Matrix-free right multiplication M <- M * R(kQ, kU, kV), leaving column 0 invariant and updating rows in-place.
template <class F>
__device__ __forceinline__ void apply_faraday_right(F M[16], F kQ, F kU, F kV, F c, F sinc, F c2) {
  for (int i = 0; i < 4; ++i) {
    F& m1 = M[4 * i + 1];
    F& m2 = M[4 * i + 2];
    F& m3 = M[4 * i + 3];
    const F v1 = m1, v2 = m2, v3 = m3;
    const F dot_vk = c2 * (v1 * kQ + v2 * kU + v3 * kV);
    m1 = c * v1 + sinc * (v2 * kV - v3 * kU) + dot_vk * kQ;
    m2 = c * v2 + sinc * (v3 * kQ - v1 * kV) + dot_vk * kU;
    m3 = c * v3 + sinc * (v1 * kU - v2 * kQ) + dot_vk * kV;
  }
}

// Matrix-free absorption/emission update: S_obs += g3 * M_cum * E_abs; M_cum <- M_cum * O.
// Formulated in dimensionless optical depths t* = a* * ds and emission increments q* = j* * ds
// so float32 never forms ds^2 or ds^3 overflow.
template <class F>
__device__ __forceinline__ void abs_emis_right(F M_cum[16], F S_obs[4], F g3, const PolCoeffsT<F>& c_rot, F ds) {
  if (ds == F(0)) return;
  const F tauI = c_rot.aI * ds;
  const F tQ = c_rot.aQ * ds, tU = c_rot.aU * ds, tV = c_rot.aV * ds;
  const F tauP2 = tQ * tQ + tU * tU + tV * tV;
  const F tauP = pm::sqrt_(tauP2);

  const F qI = c_rot.jI * ds;
  const F qQ = c_rot.jQ * ds, qU = c_rot.jU * ds, qV = c_rot.jV * ds;

  F eI, c_avg, beta, gamma, d0, d1, d2;
  F E_abs[4];

  if (tauP <= F(1e-4) || tauP <= F(1e-30) * pm::fabs_(tauI)) {
    eI = pm::exp_(-tauI);
    const F sinhc = F(1) + tauP2 / F(6) + (tauP2 * tauP2) / F(120);
    const F coshm1c = F(0.5) + tauP2 / F(24) + (tauP2 * tauP2) / F(720);

    c_avg = eI * (F(1) + coshm1c * tauP2);
    beta = eI * sinhc;
    gamma = eI * coshm1c;
    d0 = tQ; d1 = tU; d2 = tV;

    F m[5];
    detail::exp_moments<F>(tauI, m);
    const F tq = tQ * qQ + tU * qU + tV * qV;
    const F w0 = m[0];
    const F w_avg = m[0] + F(0.5) * m[2] * tauP2 + (m[4] / F(24)) * tauP2 * tauP2;
    const F w_diff = m[1] + (m[3] / F(6)) * tauP2;
    const F w_2 = F(0.5) * m[2] + (m[4] / F(24)) * tauP2;

    E_abs[0] = w_avg * qI - w_diff * tq;
    const F fac = w_2 * tq - w_diff * qI;
    E_abs[1] = w0 * qQ + fac * tQ;
    E_abs[2] = w0 * qU + fac * tU;
    E_abs[3] = w0 * qV + fac * tV;
  } else {
    const F inv_tP = F(1) / tauP;
    d0 = tQ * inv_tP;
    d1 = tU * inv_tP;
    d2 = tV * inv_tP;

    const F tau_p = tauI + tauP;
    const F tau_m = tauI - tauP;
    eI = pm::exp_(-tauI);
    const F ep = pm::exp_(-tau_p);
    const F em = pm::exp_(-tau_m);

    c_avg = F(0.5) * (em + ep);
    beta = F(0.5) * (em - ep);
    gamma = c_avg - eI;

    const F w0 = detail::phi1<F>(tauI);
    const F wp = detail::phi1<F>(tau_p);
    const F wm = detail::phi1<F>(tau_m);
    const F w_avg = F(0.5) * (wm + wp);
    const F w_diff = F(0.5) * (wm - wp);

    const F dq = d0 * qQ + d1 * qU + d2 * qV;
    E_abs[0] = w_avg * qI - w_diff * dq;
    const F fac = (w_avg - w0) * dq - w_diff * qI;
    E_abs[1] = w0 * qQ + fac * d0;
    E_abs[2] = w0 * qU + fac * d1;
    E_abs[3] = w0 * qV + fac * d2;
  }

  for (int i = 0; i < 4; ++i) {
    const F m0 = M_cum[4 * i + 0];
    const F m1 = M_cum[4 * i + 1];
    const F m2 = M_cum[4 * i + 2];
    const F m3 = M_cum[4 * i + 3];
    S_obs[i] += g3 * (m0 * E_abs[0] + m1 * E_abs[1] + m2 * E_abs[2] + m3 * E_abs[3]);

    const F p_dot = m1 * d0 + m2 * d1 + m3 * d2;
    const F adj = gamma * p_dot - beta * m0;
    M_cum[4 * i + 0] = c_avg * m0 - beta * p_dot;
    M_cum[4 * i + 1] = eI * m1 + adj * d0;
    M_cum[4 * i + 2] = eI * m2 + adj * d1;
    M_cum[4 * i + 3] = eI * m3 + adj * d2;
  }
}

template <class F>
__device__ __forceinline__ void strang_step(F M_cum[16], F S_obs[4], F g3, const PolCoeffsT<F>& c_rot, F ds) {
  const F ds_half = F(0.5) * ds;
  const F kQ = c_rot.rQ * ds_half;
  const F kU = c_rot.rU * ds_half;
  const F kV = c_rot.rV * ds_half;
  const F phi2 = kQ * kQ + kU * kU + kV * kV;

  F c = F(1), sinc = F(1), c2 = F(0.5);
  if (phi2 < F(1e-8)) {
    c = F(1) - F(0.5) * phi2 + (phi2 * phi2) / F(24);
    sinc = F(1) - phi2 / F(6) + (phi2 * phi2) / F(120);
    c2 = F(0.5) - phi2 / F(24) + (phi2 * phi2) / F(720);
  } else {
    const F phi = pm::sqrt_(phi2);
    F sph;
    pm::sincos_(phi, &sph, &c);
    sinc = sph / phi;
    const F s_half = pm::sin_(F(0.5) * phi);
    c2 = F(2) * s_half * s_half / phi2;
  }

  apply_faraday_right<F>(M_cum, kQ, kU, kV, c, sinc, c2);
  abs_emis_right<F>(M_cum, S_obs, g3, c_rot, ds);
  apply_faraday_right<F>(M_cum, kQ, kU, kV, c, sinc, c2);
}

template <class F>
struct WPConstT {
  F k1 = F(0), k2 = F(0);
};

template <class F>
__device__ __forceinline__ F ks_dot(const F gks[7], const F u[4], const F v[4]) {
  return gks[0] * u[0] * v[0]
       + gks[1] * (u[0] * v[1] + u[1] * v[0])
       + gks[2] * (u[0] * v[3] + u[3] * v[0])
       + gks[3] * u[1] * v[1]
       + gks[4] * (u[1] * v[3] + u[3] * v[1])
       + gks[5] * u[2] * v[2]
       + gks[6] * u[3] * v[3];
}

__device__ __forceinline__ WPConstT<double> wp_const_d(double a, double r, double mu, const double k_bl[4], const double f_bl[4]) {
  const double s2 = fmax(0.0, 1.0 - mu * mu);
  const double s = sqrt(s2);
  const double A = (k_bl[0] * f_bl[1] - k_bl[1] * f_bl[0])
                 + a * s2 * (k_bl[1] * f_bl[3] - k_bl[3] * f_bl[1]);
  const double B = s * ((r * r + a * a) * (k_bl[3] * f_bl[2] - k_bl[2] * f_bl[3])
                        - a * (k_bl[0] * f_bl[2] - k_bl[2] * f_bl[0]));
  return WPConstT<double>{r * A - a * mu * B, -(r * B + a * mu * A)};
}

// Closed-form dual Walker-Penrose reconstruction solving both (e1, e2) polarizations
// simultaneously from the sparse 3x3 adjugate with no temporary 4x4 or 3x4 stack arrays.
template <class F>
__device__ __forceinline__ void wp_reconstruct_pair(F a, F r, F mu, const F k_bl[4],
                                                    const WPConstT<F>& wp1, const WPConstT<F>& wp2,
                                                    F f1_bl[4], F f2_bl[4]) {
  const F s2 = pm::fmax_(F(0), F(1) - mu * mu);
  const F s = pm::sqrt_(s2);
  const F rr = r * r + a * a;
  const F Sig = r * r + a * a * mu * mu;
  const F Del = rr - F(2) * r;
  const F invSig = F(1) / Sig;

  const F A1 = (r * wp1.k1 - a * mu * wp1.k2) * invSig;
  const F B1 = -(r * wp1.k2 + a * mu * wp1.k1) * invSig;
  const F A2 = (r * wp2.k1 - a * mu * wp2.k2) * invSig;
  const F B2 = -(r * wp2.k2 + a * mu * wp2.k1) * invSig;

  const F g11 = Sig / Del;
  const F g22 = Sig;
  const F g33 = (rr + F(2) * a * a * r * s2 * invSig) * s2;
  const F g30 = F(-2) * a * r * s2 * invSig;

  const F k_r = g11 * k_bl[1];
  const F k_th = g22 * k_bl[2];
  const F k_ph = g30 * k_bl[0] + g33 * k_bl[3];

  const F m00 = k_bl[0] - a * s2 * k_bl[3];
  const F m02 = a * s2 * k_bl[1];
  const F m11 = s * (rr * k_bl[3] - a * k_bl[0]);
  const F m12 = -s * rr * k_bl[2];

  const F c11 = m11 * k_ph - m12 * k_th;
  const F c12 = m02 * k_th;
  const F c21 = m12 * k_r;
  const F c22 = m00 * k_ph - m02 * k_r;
  const F c31 = -m11 * k_r;
  const F c32 = -m00 * k_th;
  const F det = m00 * c11 - m02 * m11 * k_r;

  f1_bl[0] = F(0);
  f2_bl[0] = F(0);
  constexpr F kDetMin = F(sizeof(F) == 4 ? 1e-24 : 1e-30);
  if (pm::fabs_(det) > kDetMin) {
    const F inv_det = F(1) / det;
    f1_bl[1] = (c11 * A1 + c12 * B1) * inv_det;
    f1_bl[2] = (c21 * A1 + c22 * B1) * inv_det;
    f1_bl[3] = (c31 * A1 + c32 * B1) * inv_det;
    f2_bl[1] = (c11 * A2 + c12 * B2) * inv_det;
    f2_bl[2] = (c21 * A2 + c22 * B2) * inv_det;
    f2_bl[3] = (c31 * A2 + c32 * B2) * inv_det;
  } else {
    auto fallback = [&](F fb[4], int alt) {
      if (pm::fabs_(k_th) >= pm::fabs_(k_ph) && pm::fabs_(k_th) > F(1e-24)) {
        fb[1] = alt ? F(1) : F(0);
        fb[3] = alt ? F(0) : F(1);
        fb[2] = -(alt ? k_r : k_ph) / k_th;
      } else if (pm::fabs_(k_ph) > F(1e-24)) {
        fb[1] = alt ? F(1) : F(0);
        fb[2] = alt ? F(0) : F(1);
        fb[3] = -(alt ? k_r : k_th) / k_ph;
      } else {
        fb[1] = F(0);
        fb[2] = alt ? F(0) : F(1);
        fb[3] = alt ? F(1) : F(0);
      }
    };
    fallback(f1_bl, 0);
    fallback(f2_bl, 1);
  }

  auto normalize_f = [&](F fb[4]) {
    const F n2 = g11 * fb[1] * fb[1] + g22 * fb[2] * fb[2] + g33 * fb[3] * fb[3];
    if (n2 > F(0)) {
      const F inv_n = pm::rsqrt_(n2);
      fb[1] *= inv_n;
      fb[2] *= inv_n;
      fb[3] *= inv_n;
    }
  };
  normalize_f(f1_bl);
  normalize_f(f2_bl);
}

template <class F>
__device__ __forceinline__ void bl_to_ks_vec(F rr, F a, F Del, const F v_bl[4], F v_ks[4]) {
  (void)rr;
  const F invD = F(1) / Del;
  const F vr = v_bl[1];
  v_ks[0] = v_bl[0] + (v_bl[1] * F(2) * (invD)) * (v_bl[0] * F(0) + F(1));
  (void)v_ks[0];
}

template <class F>
__device__ __forceinline__ void bl_to_ks_vec_r(F a, F r, F Del, const F v_bl[4], F v_ks[4]) {
  const F invD = F(1) / Del;
  const F vt = v_bl[0], vr = v_bl[1], vth = v_bl[2], vph = v_bl[3];
  v_ks[0] = vt + (F(2) * r * invD) * vr;
  v_ks[1] = vr;
  v_ks[2] = vth;
  v_ks[3] = vph + (a * invD) * vr;
}

template <class F>
__device__ __forceinline__ F fluid_frame_chi(const F gks[7], const F k_ks[4], const F u_ks[4],
                                             const F b_ks[4], const F e1_ks[4], const F e2_ks[4],
                                             F& cos_thB) {
  const F ku = ks_dot<F>(gks, k_ks, u_ks);
  if (pm::fabs_(ku) < F(1e-24)) {
    cos_thB = F(0);
    return F(0);
  }

  F n[4];
  const F inv_ku = F(1) / ku;
  for (int i = 0; i < 4; ++i) n[i] = -k_ks[i] * inv_ku - u_ks[i];
  const F nn = ks_dot<F>(gks, n, n);
  if (!(nn > F(0))) {
    cos_thB = F(0);
    return F(0);
  }
  const F inv_n = pm::rsqrt_(nn);
  for (int i = 0; i < 4; ++i) n[i] *= inv_n;

  const F uu = ks_dot<F>(gks, u_ks, u_ks);
  const F inv_uu = (pm::fabs_(uu) > F(1e-24)) ? (F(1) / uu) : F(-1);

  auto project_basis = [&](const F e_in[4], F e_out[4]) {
    const F eu = ks_dot<F>(gks, e_in, u_ks);
    const F c = eu * inv_ku;
    for (int i = 0; i < 4; ++i) e_out[i] = e_in[i] - c * k_ks[i];
    const F ru = ks_dot<F>(gks, e_out, u_ks) * inv_uu;
    const F rn = ks_dot<F>(gks, e_out, n);
    for (int i = 0; i < 4; ++i) e_out[i] -= ru * u_ks[i] + rn * n[i];
  };

  F e1[4], e2[4];
  project_basis(e1_ks, e1);
  const F n1 = ks_dot<F>(gks, e1, e1);
  if (!(n1 > F(0))) { cos_thB = F(0); return F(0); }
  const F inv_e1 = pm::rsqrt_(n1);
  for (int i = 0; i < 4; ++i) e1[i] *= inv_e1;

  project_basis(e2_ks, e2);
  const F e21 = ks_dot<F>(gks, e2, e1);
  for (int i = 0; i < 4; ++i) e2[i] -= e21 * e1[i];
  const F n2 = ks_dot<F>(gks, e2, e2);
  if (!(n2 > F(0))) { cos_thB = F(0); return F(0); }
  const F inv_e2 = pm::rsqrt_(n2);
  for (int i = 0; i < 4; ++i) e2[i] *= inv_e2;

  const F bu = ks_dot<F>(gks, b_ks, u_ks) * inv_uu;
  F bp[4];
  for (int i = 0; i < 4; ++i) bp[i] = b_ks[i] - bu * u_ks[i];
  const F b2 = ks_dot<F>(gks, bp, bp);
  if (!(b2 > F(0))) { cos_thB = F(0); return F(0); }
  const F inv_b = pm::rsqrt_(b2);
  for (int i = 0; i < 4; ++i) bp[i] *= inv_b;

  cos_thB = pm::fmin_(F(1), pm::fmax_(F(-1), ks_dot<F>(gks, bp, n)));
  const F b_e1 = ks_dot<F>(gks, bp, e1);
  const F b_e2 = ks_dot<F>(gks, bp, e2);
  return pm::atan2_(b_e2, b_e1);
}

// Polarized GRRT volume accumulator for GRMHD (model == 2) in backward-ray matrix-free Mueller form:
//   S_obs += M_cum * (g^3 * E_step),   M_cum <- M_cum * M_step.
template <class F = double>
struct VolAccPol {
  static constexpr bool kActive = true;
  const KP& p;
  F dop, eobs = F(1), L = F(0), trans = F(1);
  float T = 0.f, tref = 0.f, T_half = -1.f;
  bool slow = false;
  float3 I = make_float3(0.f, 0.f, 0.f);
  double Irad = 0.0;
  F Qc = F(0);
  float null_err = 0.f;
  int nsub;

  double3 nz_cam = make_double3(1.0, 0.0, 0.0);
  WPConstT<F> wp1{}, wp2{};
  F ne_scale = F(0), b_scale = F(0);
  F M_cum[16]{};
  F S_obs[4]{};

  __device__ VolAccPol(const KP& pp, double d, const double3& nz)
      : p(pp), dop(F(d)), nsub(pp.v_sub), slow(pp.slow != 0), nz_cam(nz),
        ne_scale(F(pp.g_rho_unit / (synch::kMp + synch::kMe))),
        b_scale(F(pp.g_b_unit)) {
    for (int i = 0; i < 16; ++i) M_cum[i] = (i % 5 == 0) ? F(1) : F(0);
    for (int i = 0; i < 4; ++i) S_obs[i] = F(0);
  }

  __device__ void begin(double L_, double Q_) {
    const double Lg = p.nodoppler ? 0.0 : L_;
    L = F(Lg);
    Qc = F(Q_);
    const double a = p.a, r = p.dist, mu = cos(p.theta), s = sin(p.theta);
    const double Sig = r * r + a * a * mu * mu, Del = bk::delta_d(r, a);
    const double rr = r * r + a * a, A = rr * rr - a * a * Del * s * s;
    const double alpha = sqrt(Sig * Del / A), omega = 2.0 * a * r / A, varpi = sqrt(A / Sig) * s;
    const double rsd = sqrt(Sig / Del), sS = sqrt(Sig);
    const double E_loc = 1.0 / (alpha + omega * varpi * nz_cam.z);
    eobs = F((1.0 - omega * Lg) / alpha);
    tref = float((r + 2.0 * log(fmax(r / 2.0 - 1.0, 1e-9))) - (10.0 + 2.0 * log(4.0)));

    // Screen North (e1) and East (e2) orthonormal to photon direction nz_cam in ZAMO:
    //   e1 = normalize(up - dot(up, n) * n), e2 = normalize(cross(n, e1)).
    double ux = p.up[0], uy = p.up[1], uz = p.up[2];
    double un = ux * nz_cam.x + uy * nz_cam.y + uz * nz_cam.z;
    double3 e1 = make_double3(ux - un * nz_cam.x, uy - un * nz_cam.y, uz - un * nz_cam.z);
    double n1 = e1.x * e1.x + e1.y * e1.y + e1.z * e1.z;
    if (n1 < 1e-18) {
      e1 = make_double3(0.0, 0.0, 1.0);
      un = nz_cam.z;
      e1 = make_double3(-un * nz_cam.x, -un * nz_cam.y, 1.0 - un * nz_cam.z);
      n1 = e1.x * e1.x + e1.y * e1.y + e1.z * e1.z;
    }
    const double inv1 = rsqrt(fmax(1e-30, n1));
    e1 = make_double3(e1.x * inv1, e1.y * inv1, e1.z * inv1);

    // Cross product in (e_r, e_theta, e_phi) so (e1 = North, e2 = East, n = +k_hat) is right-handed.
    double3 e2 = make_double3(
        nz_cam.y * e1.z - nz_cam.z * e1.y,
        nz_cam.z * e1.x - nz_cam.x * e1.z,
        nz_cam.x * e1.y - nz_cam.y * e1.x);
    const double inv2 = rsqrt(fmax(1e-30, e2.x * e2.x + e2.y * e2.y + e2.z * e2.z));
    e2 = make_double3(e2.x * inv2, e2.y * inv2, e2.z * inv2);

    const double k_bl[4] = {
      E_loc / alpha,
      E_loc * nz_cam.x / rsd,
      E_loc * nz_cam.y / sS,
      E_loc * (omega / alpha + nz_cam.z / varpi)
    };
    const double f1_bl[4] = {0.0, e1.x / rsd, e1.y / sS, e1.z / varpi};
    const double f2_bl[4] = {0.0, e2.x / rsd, e2.y / sS, e2.z / varpi};

    const WPConstT<double> w1 = wp_const_d(a, r, mu, k_bl, f1_bl);
    const WPConstT<double> w2 = wp_const_d(a, r, mu, k_bl, f2_bl);
    wp1 = WPConstT<F>{F(w1.k1), F(w1.k2)};
    wp2 = WPConstT<F>{F(w2.k1), F(w2.k2)};
  }

  __device__ float mu_s() const { return 0.f; }
  __device__ float sigma(float) const { return 1.f; }
  __device__ float cap(float r) const {
    return r < p.f.g_rcap ? fminf(p.f.g_step * r, 2.f) / (r * r + p.f.a * p.f.a) : 1e30f;
  }
  __device__ bool opaque() const { return trans < F(1e-3); }

  __device__ void add(float rf, float muf, float phif, float dM, float y1 = 0.f, float y3 = 0.f) {
    GrmPt o;
    float gkf[7];
    if (!grmhd_sample(p, rf, muf, phif + p.f.phi, o, gkf)) return;
    if (!(o.rho > 0.f)) return;
    const F scut = pcv<F>(p.g_scut, p.f.g_scut);
    if (scut > F(0) && F(o.absb) * F(o.absb) > scut * F(o.rho)) return;

    constexpr F kMuCap = F(1) - F(sizeof(F) == 4 ? 1e-6 : 1e-12);
    const F r = F(rf);
    const F mu = pm::fmin_(kMuCap, pm::fmax_(-kMuCap, F(muf)));
    const F a = pcv<F>(p.a, p.f.a);
    const F Lp = L;
    const F Qc_f = Qc;
    const F s2 = pm::fmax_(F(sizeof(F) == 4 ? 1e-7 : 1e-12), F(1) - mu * mu);
    const F rr = r * r + a * a;
    const F Del = rr - F(2) * r;
    if (!(Del > F(sizeof(F) == 4 ? 1e-6 : 1e-9))) return;

    const F Sig = r * r + a * a * mu * mu;
    const F A = rr * rr - a * a * Del * s2;
    const F Rr = (rr - a * Lp) * (rr - a * Lp) - Del * ((Lp - a) * (Lp - a) + Qc_f);
    const F Mm = s2 * (Qc_f + a * a * mu * mu) - Lp * Lp * mu * mu;
    const F srR = pm::sqrt_(pm::fmax_(Rr, F(0)));
    const F kr_bl = (y1 > 0.f ? F(-1) : F(1)) * srR / Sig;
    const F k_th = (y3 >= 0.f ? F(1) : F(-1)) * pm::sqrt_(pm::fmax_(Mm, F(0)) / s2);

    const F k_bl[4] = {
      (A - F(2) * a * r * Lp) / (Sig * Del),
      kr_bl,
      k_th / Sig,
      (F(2) * a * r + (Del - a * a * s2) * Lp / s2) / (Sig * Del)
    };

    const F prBL = (y1 > 0.f ? F(-1) : F(1)) * srR / Del;
    const F pr = prBL + (F(2) * r - a * Lp) / Del;
    const F pt = F(-1), pth = k_th, pp = Lp;

    const F E = -(pt * F(o.u[0]) + pr * F(o.u[1]) + pth * F(o.u[2]) + pp * F(o.u[3]));
    if (!(E > F(1e-6))) return;

    const F g = eobs * dop / E;
    const F thI = F(o.thI);
    F thE;
    if (p.el_model == 2) thE = pcv<F>(p.g_ce, p.f.g_ce) * thI;
    else if (p.el_model == 1) {
      const F b2 = F(o.beta) * F(o.beta);
      const F R = (pcv<F>(p.g_rhigh, p.f.g_rhigh) * b2 + F(1)) / (F(1) + b2);
      thE = thI * pcv<F>(p.g_te_c, p.f.g_te_c) / (F(2) + R);
    } else if (p.el_model == 3) {
      const F b2 = F(o.beta) * F(o.beta);
      const F tite = (pcv<F>(p.g_rhigh, p.f.g_rhigh) * b2 + F(1)) / (F(1) + b2);
      thE = thI * F(synch::kMp / synch::kMe) / (F(1) + tite);
    } else {
      thE = thI * F(synch::kMp / synch::kMe) / (F(1) + pcv<F>(p.ti_te, p.f.ti_te));
    }
    if (thE < pcv<F>(p.the_min, p.f.the_min)) return;

    F f1_bl[4], f2_bl[4];
    wp_reconstruct_pair<F>(a, r, mu, k_bl, wp1, wp2, f1_bl, f2_bl);

    F k_ks[4], f1_ks[4], f2_ks[4];
    bl_to_ks_vec_r<F>(a, r, Del, k_bl, k_ks);
    bl_to_ks_vec_r<F>(a, r, Del, f1_bl, f1_ks);
    bl_to_ks_vec_r<F>(a, r, Del, f2_bl, f2_ks);

    F gks[7], u_ks[4], b_ks[4];
    for (int i = 0; i < 7; ++i) gks[i] = F(gkf[i]);
    for (int i = 0; i < 4; ++i) { u_ks[i] = F(o.u[i]); b_ks[i] = F(o.b[i]); }

    F cos_thB = F(0);
    const F chi = fluid_frame_chi<F>(gks, k_ks, u_ks, b_ks, f1_ks, f2_ks, cos_thB);

    const F ne = F(o.rho) * (F(1) + F(spot_density_f(p, rf, phif + p.f.phi, muf))) * ne_scale;
    const F Bg = F(o.absb) * b_scale;
    const F nu_em = pcv<F>(p.nu_obs, p.f.nu_obs) / g;

    const PolCoeffsT<F> c_al = coeffs_aligned<F>(ne, thE, Bg, cos_thB, nu_em, p.emis);
    const PolCoeffsT<F> c_rot = rotate_coeffs<F>(c_al, chi);

    // Radiative transfer ODE in fluid frame uses ds_cgs = E * Sig * dM * mcm.
    const F ds = E * Sig * F(dM) * pcv<F>(p.mcm, p.f.mcm);
    const F g3 = g * g * g;
    strang_step<F>(M_cum, S_obs, g3, c_rot, ds);

    trans = M_cum[0];
    Irad = double(S_obs[0]);
  }
};

}  // namespace pol
