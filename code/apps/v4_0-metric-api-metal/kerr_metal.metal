// Kerr ray tracer and post-processing in Metal Shading Language (Apple Silicon).
// Ported from apps/v0_6b-kerr-cuda/kerr_cuda.cuh and render.cu, with support for:
//   kPrec == 1: native float (FP32)
//   kPrec == 2: mixed (state in double-float df64, derivatives in float)
//   kPrec == 0: double emulated via double-float (df64, ~48 bits of mantissa)
#include <metal_stdlib>
#include "metal_shared.hpp"

using namespace metal;

constant int kPrec [[function_constant(0)]];
constant int kModel [[function_constant(1)]];
constant bool kFil [[function_constant(2)]];  // pipeline with the 3D filaments

// ------------------------------------------------------------------ double-float (df64)
struct df64 {
  float hi;
  float lo;
};

inline df64 df_make(float a) { return df64{a, 0.0f}; }
inline df64 df_make(float2 v) { return df64{v.x, v.y}; }
inline float to_f(float a) { return a; }
inline float to_f(df64 a) { return a.hi + a.lo; }

inline df64 quick_two_sum(float a, float b) {
  float s = a + b;
  float e = b - (s - a);
  return df64{s, e};
}

inline df64 two_sum(float a, float b) {
  float s = a + b;
  float v = s - a;
  float e = (a - (s - v)) + (b - v);
  return df64{s, e};
}

inline df64 two_prod(float a, float b) {
  float p = a * b;
  float e = fma(a, b, -p);
  return df64{p, e};
}

inline df64 df_add(df64 a, df64 b) {
  df64 s = two_sum(a.hi, b.hi);
  df64 t = two_sum(a.lo, b.lo);
  s.lo += t.hi;
  s = quick_two_sum(s.hi, s.lo);
  s.lo += t.lo;
  return quick_two_sum(s.hi, s.lo);
}

inline df64 df_sub(df64 a, df64 b) {
  return df_add(a, df64{-b.hi, -b.lo});
}

inline df64 df_mul(df64 a, df64 b) {
  df64 p = two_prod(a.hi, b.hi);
  p.lo += a.hi * b.lo + a.lo * b.hi;
  return quick_two_sum(p.hi, p.lo);
}

inline df64 df_div(df64 a, df64 b) {
  float q1 = a.hi / b.hi;
  df64 r = df_sub(a, df_mul(df_make(q1), b));
  float q2 = r.hi / b.hi;
  r = df_sub(r, df_mul(df_make(q2), b));
  float q3 = r.hi / b.hi;
  df64 out = quick_two_sum(q1, q2);
  return df_add(out, df_make(q3));
}

inline df64 df_neg(df64 a) { return df64{-a.hi, -a.lo}; }
inline df64 df_abs(df64 a) { return a.hi < 0.0f ? df_neg(a) : a; }

inline df64 df_sqrt(df64 a) {
  if (a.hi <= 0.0f) return df64{0.0f, 0.0f};
  float x = 1.0f / sqrt(a.hi);
  float ax = a.hi * x;
  df64 ax2 = two_prod(ax, ax);
  float d = df_sub(a, ax2).hi;
  return two_sum(ax, 0.5f * d * x);
}

inline bool df_lt(df64 a, df64 b) { return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo); }
inline bool df_gt(df64 a, df64 b) { return a.hi > b.hi || (a.hi == b.hi && a.lo > b.lo); }
inline df64 df_fmax(df64 a, df64 b) { return df_lt(a, b) ? b : a; }
inline df64 df_fmin(df64 a, df64 b) { return df_gt(a, b) ? b : a; }
inline df64 df_copysign(df64 a, df64 b) {
  df64 aa = df_abs(a);
  return b.hi < 0.0f ? df_neg(aa) : aa;
}

// Uniform wrappers for <S, F> templates
inline float t_add(float a, float b) { return a + b; }
inline float t_sub(float a, float b) { return a - b; }
inline float t_mul(float a, float b) { return a * b; }
inline float t_div(float a, float b) { return a / b; }
inline float t_neg(float a) { return -a; }
inline float t_abs(float a) { return fabs(a); }
inline float t_sqrt(float a) { return sqrt(a); }
inline float t_fmax(float a, float b) { return fmax(a, b); }
inline float t_fmin(float a, float b) { return fmin(a, b); }
inline float t_copysign(float a, float b) { return copysign(a, b); }
inline bool t_lt(float a, float b) { return a < b; }
inline bool t_gt(float a, float b) { return a > b; }
template <typename T> inline T t_from(float x);
template <> inline float t_from<float>(float x) { return x; }
template <> inline df64 t_from<df64>(float x) { return df_make(x); }
template <typename T> inline T t_from_df(df64 x);
template <> inline float t_from_df<float>(df64 x) { return x.hi + x.lo; }
template <> inline df64 t_from_df<df64>(df64 x) { return x; }

inline df64 t_add(df64 a, df64 b) { return df_add(a, b); }
inline df64 t_sub(df64 a, df64 b) { return df_sub(a, b); }
inline df64 t_mul(df64 a, df64 b) { return df_mul(a, b); }
inline df64 t_div(df64 a, df64 b) { return df_div(a, b); }
inline df64 t_neg(df64 a) { return df_neg(a); }
inline df64 t_abs(df64 a) { return df_abs(a); }
inline df64 t_sqrt(df64 a) { return df_sqrt(a); }
inline df64 t_fmax(df64 a, df64 b) { return df_fmax(a, b); }
inline df64 t_fmin(df64 a, df64 b) { return df_fmin(a, b); }
inline df64 t_copysign(df64 a, df64 b) { return df_copysign(a, b); }
inline bool t_lt(df64 a, df64 b) { return df_lt(a, b); }
inline bool t_gt(df64 a, df64 b) { return df_gt(a, b); }

// ------------------------------------------------------------------ Physical constants
constant float kT0 = 500.0f;
constant float kT1 = 100000.0f;
constant int kLutN = 1024;
constant int kTurbOct = 3;
constant float kTurbVar = 0.0584f;
constant float kSynchE = 4.80320471e-10f;
constant float kSynchMe = 9.1093837015e-28f;
constant float kSynchMp = 1.67262192369e-24f;
constant float kSynchC = 2.99792458e10f;
constant float kSynchKb = 1.380649e-16f;
constant float kSynchH = 6.62607015e-27f;

// ------------------------------------------------------------------ Kerr physics
// Delta = r^2 - 2 r + a^2 + q2 - Lambda r^4/3 (q2: Kerr-Newman charge^2, Lambda: Schwarzschild-de Sitter), the extra terms only for the metric tags that have them
template <int M>
inline df64 delta_df(df64 r, df64 a, df64 q2, df64 lam) {
  df64 d = df_add(df_sub(df_mul(r, r), df_mul(df_make(2.0f), r)), df_mul(a, a));
  if (M >= 1) d = df_add(d, q2);
  if (M == 2) { df64 r2 = df_mul(r, r); d = df_sub(d, df_div(df_mul(df_mul(lam, r2), r2), df_make(3.0f))); }
  return d;
}
inline df64 delta_df(df64 r, df64 a) {
  return df_add(df_sub(df_mul(r, r), df_mul(df_make(2.0f), r)), df_mul(a, a));
}

struct InitDF {
  df64 L, Q, pr, ptheta, E_loc;
};

template <int M>
inline InitDF init_from_zamo_df(df64 a, df64 r, df64 s, df64 mu, df64 nr, df64 nth, df64 nph, df64 q2, df64 lam) {
  df64 r2 = df_mul(r, r);
  df64 a2 = df_mul(a, a);
  df64 mu2 = df_mul(mu, mu);
  df64 s2 = df_mul(s, s);
  df64 Sigma = df_add(r2, df_mul(a2, mu2));
  df64 Delta = delta_df<M>(r, a, q2, lam);
  df64 rr = df_add(r2, a2);
  df64 A = df_sub(df_mul(rr, rr), df_mul(df_mul(a2, Delta), s2));
  df64 alpha = df_sqrt(df_div(df_mul(Sigma, Delta), A));
  df64 omega = M == 0 ? df_div(df_mul(df_make(2.0f), df_mul(a, r)), A) : df_div(df_mul(a, df_sub(df_mul(df_make(2.0f), r), q2)), A);
  df64 varpi = df_mul(df_sqrt(df_div(A, Sigma)), s);
  InitDF o;
  o.E_loc = df_div(df_make(1.0f), df_add(alpha, df_mul(omega, df_mul(varpi, nph))));
  o.L = df_mul(varpi, df_mul(o.E_loc, nph));
  o.pr = df_mul(o.E_loc, df_mul(nr, df_sqrt(df_div(Sigma, Delta))));
  o.ptheta = df_mul(o.E_loc, df_mul(nth, df_sqrt(Sigma)));
  df64 L2 = df_mul(o.L, o.L);
  df64 sig_safe = df_fmax(df_make(1e-14f), s2);
  o.Q = df_add(df_mul(o.ptheta, o.ptheta), df_mul(mu2, df_sub(df_div(L2, sig_safe), a2)));
  return o;
}

template <typename T, int M>
struct Cn {
  T a, a2, L, Q, K, aL, q2, lam;  // q2 = charge^2 (0 in Kerr), lam = Lambda (0 outside SdS)
};

template <typename T, int M>
inline T Rf(T r, thread const Cn<T, M>& c) {
  T r2 = t_mul(r, r);
  T A = t_sub(t_add(r2, c.a2), c.aL);
  T del = t_add(t_sub(r2, t_mul(t_from<T>(2.0f), r)), c.a2);
  if (M >= 1) del = t_add(del, c.q2);
  if (M == 2) del = t_sub(del, t_div(t_mul(t_mul(c.lam, r2), r2), t_from<T>(3.0f)));
  return t_sub(t_mul(A, A), t_mul(del, c.K));
}

template <typename T, int M>
inline T dRf(T r, thread const Cn<T, M>& c) {
  T r2 = t_mul(r, r);
  T term1 = t_mul(t_mul(t_from<T>(4.0f), r), t_sub(t_add(r2, c.a2), c.aL));
  T Dp = t_sub(t_mul(t_from<T>(2.0f), r), t_from<T>(2.0f));
  if (M == 2) Dp = t_sub(Dp, t_div(t_mul(t_mul(t_from<T>(4.0f), c.lam), t_mul(r, r2)), t_from<T>(3.0f)));
  T term2 = t_mul(Dp, c.K);
  return t_sub(term1, term2);
}

template <typename T, int M>
inline T Mf(T mu, T sig, thread const Cn<T, M>& c) {
  T mu2 = t_mul(mu, mu);
  T L2 = t_mul(c.L, c.L);
  return t_sub(t_mul(sig, t_add(c.Q, t_mul(c.a2, mu2))), t_mul(L2, mu2));
}

template <typename T, int M>
inline T dMf(T mu, thread const Cn<T, M>& c) {
  T L2 = t_mul(c.L, c.L);
  T c1 = t_mul(t_from<T>(2.0f), t_sub(t_sub(c.a2, c.Q), L2));
  T mu3 = t_mul(t_mul(mu, mu), mu);
  return t_sub(t_mul(c1, mu), t_mul(t_mul(t_from<T>(4.0f), c.a2), mu3));
}

template <typename T, int M>
inline T dphif(T r, T om, thread const Cn<T, M>& c) {
  om = t_fmax(t_from<T>(1e-14f), om);
  T r2 = t_mul(r, r);
  T num = t_sub(t_add(r2, c.a2), c.aL);
  T den = t_add(t_sub(r2, t_mul(t_from<T>(2.0f), r)), c.a2);
  if (M >= 1) den = t_add(den, c.q2);  // v2.7: the Kerr-Newman/SdS Delta also in the phi equation
  if (M == 2) den = t_sub(den, t_div(t_mul(t_mul(c.lam, r2), r2), t_from<T>(3.0f)));
  return t_add(t_sub(t_div(c.L, om), c.a), t_div(t_mul(c.a, num), den));
}

template <typename T, int M>
inline void deriv(thread const T* s, thread T* d, thread const Cn<T, M>& c) {
  d[0] = s[1];
  d[1] = t_mul(t_from<T>(0.5f), dRf(s[0], c));
  d[2] = s[3];
  d[3] = t_mul(t_from<T>(0.5f), dMf(s[2], c));
  d[4] = t_neg(dphif(s[0], s[5], c));
  d[5] = t_mul(t_from<T>(-2.0f), t_mul(s[2], s[3]));
}

template <typename S, typename F, int M>
inline F dp45_step(thread const Cn<F, M>& c, thread const S* y, S h, thread S* yn,
                   thread F* k1, thread F* k7, F atol, F rtol, F atol_phi) {
  F k2[6], k3[6], k4[6], k5[6], k6[6], tf[6];
  S t[6];
  const F hf = t_from<F>(to_f(h));
  for (int i = 0; i < 6; ++i) tf[i] = t_from<F>(to_f(y[i]));
  deriv(tf, k1, c);

  auto stage = [&](int i, F sum) {
    S inc = t_from<S>(to_f(t_mul(hf, sum)));
    t[i] = t_add(y[i], inc);
    tf[i] = t_from<F>(to_f(t[i]));
  };

  for (int i = 0; i < 6; ++i) stage(i, t_mul(t_from<F>(1.0f / 5.0f), k1[i]));
  deriv(tf, k2, c);

  for (int i = 0; i < 6; ++i) stage(i, t_add(t_mul(t_from<F>(3.0f / 40.0f), k1[i]), t_mul(t_from<F>(9.0f / 40.0f), k2[i])));
  deriv(tf, k3, c);

  for (int i = 0; i < 6; ++i) {
    F s = t_add(t_mul(t_from<F>(44.0f / 45.0f), k1[i]), t_mul(t_from<F>(-56.0f / 15.0f), k2[i]));
    stage(i, t_add(s, t_mul(t_from<F>(32.0f / 9.0f), k3[i])));
  }
  deriv(tf, k4, c);

  for (int i = 0; i < 6; ++i) {
    F s = t_add(t_mul(t_from<F>(19372.0f / 6561.0f), k1[i]), t_mul(t_from<F>(-25360.0f / 2187.0f), k2[i]));
    s = t_add(s, t_mul(t_from<F>(64448.0f / 6561.0f), k3[i]));
    stage(i, t_add(s, t_mul(t_from<F>(-212.0f / 729.0f), k4[i])));
  }
  deriv(tf, k5, c);

  for (int i = 0; i < 6; ++i) {
    F s = t_add(t_mul(t_from<F>(9017.0f / 3168.0f), k1[i]), t_mul(t_from<F>(-355.0f / 33.0f), k2[i]));
    s = t_add(s, t_mul(t_from<F>(46732.0f / 5247.0f), k3[i]));
    s = t_add(s, t_mul(t_from<F>(49.0f / 176.0f), k4[i]));
    stage(i, t_add(s, t_mul(t_from<F>(-5103.0f / 18656.0f), k5[i])));
  }
  deriv(tf, k6, c);

  for (int i = 0; i < 6; ++i) {
    F s = t_add(t_mul(t_from<F>(35.0f / 384.0f), k1[i]), t_mul(t_from<F>(500.0f / 1113.0f), k3[i]));
    s = t_add(s, t_mul(t_from<F>(125.0f / 192.0f), k4[i]));
    s = t_add(s, t_mul(t_from<F>(-2187.0f / 6784.0f), k5[i]));
    s = t_add(s, t_mul(t_from<F>(11.0f / 84.0f), k6[i]));
    yn[i] = t_add(y[i], t_from<S>(to_f(t_mul(hf, s))));
    tf[i] = t_from<F>(to_f(yn[i]));
  }
  deriv(tf, k7, c);

  float err = 0.0f;
  for (int i = 0; i < 6; ++i) {
    F e = t_mul(t_from<F>(71.0f / 57600.0f), k1[i]);
    e = t_add(e, t_mul(t_from<F>(-71.0f / 16695.0f), k3[i]));
    e = t_add(e, t_mul(t_from<F>(71.0f / 1920.0f), k4[i]));
    e = t_add(e, t_mul(t_from<F>(-17253.0f / 339200.0f), k5[i]));
    e = t_add(e, t_mul(t_from<F>(22.0f / 525.0f), k6[i]));
    e = t_add(e, t_mul(t_from<F>(-1.0f / 40.0f), k7[i]));
    float ef = fabs(to_f(t_mul(hf, e)));
    float ym = fmax(fabs(to_f(y[i])), fabs(to_f(yn[i])));
    float w = (i == 5) ? (1e-30f + 0.05f * ym) : ((i == 4 ? to_f(atol_phi) : to_f(atol)) + to_f(rtol) * ym);
    err = fmax(err, ef / w);
  }
  return t_from<F>(err);
}

inline float step_factor_f(float err) {
  if (err <= 0.0f) return 5.0f;
  return fmin(5.0f, fmax(0.2f, 0.9f * pow(err, -0.2f)));
}

// ------------------------------------------------------------------ O1: analytic escape tail (port of v4_0 kerr_cuda.cuh, notes/physics/30)
// An outgoing E = 1 ray has no radial turning point left, so Mino time and the radial part of phi from r_t to infinity are
// 8-point Gauss-Legendre integrals in u = 1/r; mu and the angular phi then advance by that Mino time with the angular equations alone.
// Nodes/weights as (hi, lo) float pairs so the df64 path keeps ~14 digits.
constant float kGlXh[4] = {1.834346354e-01f, 5.255324244e-01f, 7.966665030e-01f, 9.602898359e-01f};
constant float kGlXl[4] = {7.094877574e-09f, -1.453359211e-08f, -2.553894873e-08f, 2.056766490e-08f};
constant float kGlWh[4] = {3.626837730e-01f, 3.137066364e-01f, 2.223810405e-01f, 1.012285352e-01f};
constant float kGlWl[4] = {1.033759034e-08f, 9.449053984e-09f, -6.000536512e-09f, 1.115052828e-09f};
template <typename T> inline T t_c(float hi, float lo);
template <> inline float t_c<float>(float hi, float lo) { return hi + lo; }
template <> inline df64 t_c<df64>(float hi, float lo) { return df64{hi, lo}; }

template <typename F, int M>
inline void tail_deriv(thread const F* s, thread F* d, thread const Cn<F, M>& c) {
  d[0] = s[1];
  d[1] = t_mul(t_from<F>(0.5f), dMf(s[0], c));
  d[2] = t_neg(t_div(c.L, t_fmax(t_from<F>(1e-14f), s[3])));
  d[3] = t_mul(t_from<F>(-2.0f), t_mul(s[0], s[1]));
}

template <typename S, typename F, int M>
inline void escape_tail(thread const Cn<S, M>& cS, thread const Cn<F, M>& c, thread S* y, float atol, float rtol, float atol_phi) {
  const S one = t_from<S>(1.0f), two = t_from<S>(2.0f), c05 = t_from<S>(0.5f);
  const S ut = t_div(one, y[0]);
  S Tm = t_from<S>(0.0f), Phr = t_from<S>(0.0f);
  for (int k = 0; k < 8; ++k) {
    const int i = k < 4 ? k : k - 4;
    S x = t_c<S>(kGlXh[i], kGlXl[i]);
    if (k < 4) x = t_neg(x);
    const S w = t_c<S>(kGlWh[i], kGlWl[i]);
    const S u = t_mul(t_mul(c05, ut), t_add(x, one)), u2 = t_mul(u, u);
    const S A = t_add(one, t_mul(t_sub(cS.a2, cS.aL), u2));
    const S D = t_add(t_sub(one, t_mul(two, u)), t_mul(t_add(cS.a2, cS.q2), u2));
    const S P = t_sub(t_mul(A, A), t_mul(t_mul(cS.K, u2), D));
    const S inv = t_div(one, t_sqrt(t_fmax(P, t_from<S>(1e-30f))));
    Tm = t_add(Tm, t_mul(w, inv));
    const S num = t_mul(t_mul(cS.a, u), t_sub(two, t_mul(t_add(cS.q2, cS.aL), u)));
    Phr = t_add(Phr, t_mul(w, t_mul(t_div(num, D), inv)));
  }
  const S hu = t_mul(c05, ut);
  Tm = t_mul(Tm, hu);
  Phr = t_mul(Phr, hu);
  y[4] = t_sub(y[4], Phr);

  // angular part over the Mino time Tm: z = (mu, dmu/dtau, phi, sigma); DP45, same tolerances and pole cap as the main loop
  S z[4] = {y[2], y[3], y[4], y[5]};
  S tau = t_from<S>(0.0f), h = Tm;
  for (int it = 0; it < 4000; ++it) {
    if (to_f(z[3]) < 0.2f) {
      F zf0 = t_from<F>(to_f(z[0])), zf3 = t_from<F>(to_f(z[3]));
      float curv = fabs(to_f(t_add(t_mul(t_from<F>(2.0f), Mf(zf0, zf3, c)), t_mul(zf0, dMf(zf0, c)))));
      float hlim = 0.5f * sqrt(fmax(to_f(z[3]), 1e-30f) / fmax(curv, 1e-12f));
      if (hlim < to_f(h)) h = t_from<S>(hlim);
    }
    const S rem = t_sub(Tm, tau);
    const bool last = to_f(h) >= to_f(rem);
    if (last) h = rem;
    const F hf = t_from<F>(to_f(h));
    S t[4], zn[4];
    F tf[4], k1[4], k2[4], k3[4], k4[4], k5[4], k6[4], k7[4];
    for (int i = 0; i < 4; ++i) tf[i] = t_from<F>(to_f(z[i]));
    tail_deriv(tf, k1, c);
    auto stage = [&](int i, F sum) {
      t[i] = t_add(z[i], t_from<S>(to_f(t_mul(hf, sum))));
      tf[i] = t_from<F>(to_f(t[i]));
    };
    for (int i = 0; i < 4; ++i) stage(i, t_mul(t_from<F>(1.0f / 5.0f), k1[i]));
    tail_deriv(tf, k2, c);
    for (int i = 0; i < 4; ++i) stage(i, t_add(t_mul(t_from<F>(3.0f / 40.0f), k1[i]), t_mul(t_from<F>(9.0f / 40.0f), k2[i])));
    tail_deriv(tf, k3, c);
    for (int i = 0; i < 4; ++i) {
      F q = t_add(t_mul(t_from<F>(44.0f / 45.0f), k1[i]), t_mul(t_from<F>(-56.0f / 15.0f), k2[i]));
      stage(i, t_add(q, t_mul(t_from<F>(32.0f / 9.0f), k3[i])));
    }
    tail_deriv(tf, k4, c);
    for (int i = 0; i < 4; ++i) {
      F q = t_add(t_mul(t_from<F>(19372.0f / 6561.0f), k1[i]), t_mul(t_from<F>(-25360.0f / 2187.0f), k2[i]));
      q = t_add(q, t_mul(t_from<F>(64448.0f / 6561.0f), k3[i]));
      stage(i, t_add(q, t_mul(t_from<F>(-212.0f / 729.0f), k4[i])));
    }
    tail_deriv(tf, k5, c);
    for (int i = 0; i < 4; ++i) {
      F q = t_add(t_mul(t_from<F>(9017.0f / 3168.0f), k1[i]), t_mul(t_from<F>(-355.0f / 33.0f), k2[i]));
      q = t_add(q, t_mul(t_from<F>(46732.0f / 5247.0f), k3[i]));
      q = t_add(q, t_mul(t_from<F>(49.0f / 176.0f), k4[i]));
      stage(i, t_add(q, t_mul(t_from<F>(-5103.0f / 18656.0f), k5[i])));
    }
    tail_deriv(tf, k6, c);
    for (int i = 0; i < 4; ++i) {
      F q = t_add(t_mul(t_from<F>(35.0f / 384.0f), k1[i]), t_mul(t_from<F>(500.0f / 1113.0f), k3[i]));
      q = t_add(q, t_mul(t_from<F>(125.0f / 192.0f), k4[i]));
      q = t_add(q, t_mul(t_from<F>(-2187.0f / 6784.0f), k5[i]));
      q = t_add(q, t_mul(t_from<F>(11.0f / 84.0f), k6[i]));
      zn[i] = t_add(z[i], t_from<S>(to_f(t_mul(hf, q))));
      tf[i] = t_from<F>(to_f(zn[i]));
    }
    tail_deriv(tf, k7, c);
    float err = 0.0f;
    for (int i = 0; i < 4; ++i) {
      F e = t_mul(t_from<F>(71.0f / 57600.0f), k1[i]);
      e = t_add(e, t_mul(t_from<F>(-71.0f / 16695.0f), k3[i]));
      e = t_add(e, t_mul(t_from<F>(71.0f / 1920.0f), k4[i]));
      e = t_add(e, t_mul(t_from<F>(-17253.0f / 339200.0f), k5[i]));
      e = t_add(e, t_mul(t_from<F>(22.0f / 525.0f), k6[i]));
      e = t_add(e, t_mul(t_from<F>(-1.0f / 40.0f), k7[i]));
      const float ef = fabs(to_f(t_mul(hf, e)));
      const float ym = fmax(fabs(to_f(z[i])), fabs(to_f(zn[i])));
      const float wgt = (i == 3) ? (1e-30f + 0.05f * ym) : ((i == 2 ? atol_phi : atol) + rtol * ym);
      err = fmax(err, ef / wgt);
    }
    if (!(err <= 1.0f)) {  // also rejects NaN
      const float f = isfinite(err) ? fmax(0.2f, 0.9f * pow(err, -0.2f)) : 0.2f;
      h = t_mul(h, t_from<S>(f));
      continue;
    }
    tau = t_add(tau, h);
    // same reprojection as the main loop: mu/sigma consistency and dmu/dtau onto M(mu)
    if (to_f(zn[3]) < 0.5f) zn[0] = t_copysign(t_sqrt(t_fmax(t_sub(one, zn[3]), t_from<S>(0.0f))), zn[0]);
    else zn[3] = t_sub(one, t_mul(zn[0], zn[0]));
    zn[1] = t_copysign(t_sqrt(t_fmax(Mf(zn[0], zn[3], cS), t_from<S>(0.0f))), zn[1]);
    for (int i = 0; i < 4; ++i) z[i] = zn[i];
    if (last) break;
    h = t_mul(h, t_from<S>(step_factor_f(err)));
  }
  y[2] = z[0]; y[3] = z[1]; y[4] = z[2]; y[5] = z[3];
}

// ------------------------------------------------------------------ Common helpers (LUT, noise, Lorentz, camera)
inline float3 lut_lookup(device const float* d, float T) {
  if (T <= kT0) return float3(0.0f);
  float x = log(fmin(T, kT1) / kT0) / log(kT1 / kT0) * float(kLutN - 1);
  int i = min(kLutN - 2, int(x));
  float f = x - float(i);
  return float3((1.0f - f) * d[3 * i] + f * d[3 * i + 3],
                (1.0f - f) * d[3 * i + 1] + f * d[3 * i + 4],
                (1.0f - f) * d[3 * i + 2] + f * d[3 * i + 5]);
}

inline uint hash3(uint a, uint b, uint c) {
  uint h = a * 0x9E3779B1u ^ b * 0x85EBCA6Bu ^ c * 0xC2B2AE35u;
  h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
  return h;
}

inline float vnoise_f(float x, float y, float z) {
  float fxf = floor(x), fyf = floor(y), fzf = floor(z);
  int xi = int(fxf), yi = int(fyf), zi = int(fzf);
  float fx = x - fxf, fy = y - fyf, fz = z - fzf;
  float sx = fx * fx * (3.0f - 2.0f * fx);
  float sy = fy * fy * (3.0f - 2.0f * fy);
  float sz = fz * fz * (3.0f - 2.0f * fz);
  float r = 0.0f;
  for (int dz = 0; dz < 2; ++dz)
    for (int dy = 0; dy < 2; ++dy)
      for (int dx = 0; dx < 2; ++dx) {
        float hv = float(hash3(uint(xi + dx), uint(yi + dy), uint(zi + dz)) & 0xFFFFFFu) * (1.0f / 16777216.0f);
        r += hv * (dx ? sx : 1.0f - sx) * (dy ? sy : 1.0f - sy) * (dz ? sz : 1.0f - sz);
      }
  return r;
}

inline float fbm_f(float x, float y, float z) {
  float s = 0.0f, wsum = 0.0f, w = 1.0f, f = 1.0f;
  for (int k = 0; k < kTurbOct; ++k) {
    s += w * (2.0f * vnoise_f(f * x + 17.31f * k, f * y + 5.77f * k, f * z + 11.13f * k) - 1.0f);
    wsum += w; w *= 0.5f; f *= 2.0f;
  }
  return s / wsum;
}

inline float turb_density_f(constant MetalKP& p, float r, float phi, float mu, float h, float omega, float t) {
  if (p.turb_amp <= 0.0f) return 1.0f;
  float ang = phi - omega * t;
  float sn = sin(ang), cs = cos(ang);
  float inv = 1.0f / (p.turb_scale * h);
  float n = fbm_f(cs * inv, sn * inv, (log(r) + 1.7f * mu) * inv);
  float a = p.turb_amp;
  return exp(a * n - 0.5f * a * a * kTurbVar);
}

inline float spot_factor_f(constant MetalKP& p, float r, float phi, float mu, float t) {
  if (p.spot_amp <= 0.0f) return 1.0f;
  float rh = p.spot_r, z = r * mu;
  float ph = p.spot_ph + p.spot_om * (t - p.disk_time);
  float amp = p.spot_amp;
  if (p.fl_boost != 0.0f) {
    float d = (t - p.fl_t) / p.fl_w;
    amp *= 1.0f + p.fl_boost * exp(-0.5f * d * d);
  }
  float d2 = r * r + rh * rh - 2.0f * r * rh * cos(phi - ph) + z * z;
  float s = p.spot_size;
  return pow(1.0f + amp * exp(-0.5f * d2 / (s * s)), 0.25f);
}

inline float spot_density_f(constant MetalKP& p, float r, float phi, float mu) {
  if (p.spot_amp <= 0.0f) return 0.0f;
  const float rh = p.spot_r, z = r * mu;
  const float d2 = r * r + rh * rh - 2.0f * r * rh * cos(phi - p.spot_ph) + z * z;
  const float s = p.spot_size;
  return p.spot_amp * exp(-0.5f * d2 / (s * s));
}

// circular-orbit Omega and u^t in Kerr-Newman (port of circ_kn)
inline void circ_kn_f(float r, float a, float q2, thread float& Om, thread float& ut) {
  const float N = 2.0f * r - q2, r2 = r * r, dN = 2.0f * (q2 - r) / (r2 * r);
  const float gtt = -1.0f + N / r2, gtp = -a * N / r2, gpp = r2 + a * a + a * a * N / r2, dgtt = dN, dgtp = -a * dN, dgpp = 2.0f * r + a * a * dN;
  Om = (-dgtp + sqrt(fmax(0.0f, dgtp * dgtp - dgtt * dgpp))) / dgpp;
  ut = 1.0f / sqrt(-gtt - 2.0f * Om * gtp - Om * Om * gpp);
}
inline float redshift_f(float a, float r, float L, float r_obs, float th_obs, float q2 = 0.0f) {
  float s = sin(th_obs), mu = cos(th_obs);
  float Sigma = r_obs * r_obs + a * a * mu * mu;
  float Delta = r_obs * r_obs - 2.0f * r_obs + a * a + q2;
  float rr = r_obs * r_obs + a * a;
  float A = rr * rr - a * a * Delta * s * s;
  float alpha = sqrt(Sigma * Delta / A), omega = q2 == 0.0f ? 2.0f * a * r_obs / A : a * (2.0f * r_obs - q2) / A;
  float E_obs = (1.0f - omega * L) / alpha;
  if (q2 != 0.0f) { float Om, ut; circ_kn_f(r, a, q2, Om, ut); return E_obs / (ut * (1.0f - Om * L)); }
  float rs = sqrt(r), r32 = r * rs, r34 = rs * sqrt(rs);
  float ut = (r32 + a) / (r34 * sqrt(r32 - 3.0f * rs + 2.0f * a));
  float Omega = 1.0f / (r32 + a);
  return E_obs / (ut * (1.0f - Omega * L));
}

inline float disk_temp_f(float r, float rin, float fnorm) {
  if (r <= rin) return 0.0f;
  float f = pow(r, -3.0f) * (1.0f - sqrt(rin / r));
  return pow(f / fnorm, 0.25f);
}

inline float nt_temp_f(constant MetalKP& p, device const float* nt_tab, float r) {
  if (r <= p.nt_rin) return 0.0f;
  if (r >= p.nt_rout) return nt_tab[p.nt_n - 1] * pow(r / p.nt_rout, -0.75f);
  float lmin = log(p.nt_rin), lmax = log(p.nt_rout);
  float x = (log(r) - lmin) / (lmax - lmin) * float(p.nt_n - 1);
  int i = min(p.nt_n - 2, int(x));
  float f = x - float(i);
  return (1.0f - f) * nt_tab[i] + f * nt_tab[i + 1];
}

inline float emitter_mu_f(float a, float r, float L, float Q) {
  float rs = sqrt(r), r32 = r * rs, r34 = rs * sqrt(rs);
  float ut = (r32 + a) / (r34 * sqrt(r32 - 3.0f * rs + 2.0f * a));
  float Omega = 1.0f / (r32 + a);
  float e_emit = ut * (1.0f - Omega * L);
  return fmin(1.0f, sqrt(fmax(Q, 0.0f)) / (r * fabs(e_emit)));
}

inline float ss_f(float a, float b, float x) {
  float t = fmin(1.0f, fmax(0.0f, (x - a) / (b - a)));
  return t * t * (3.0f - 2.0f * t);
}
// thin-disk surface pattern: same bounded two-phase shear advection as the CUDA kernel (core/include/bhs/shear.hpp and thin_pattern_f in
// v4_0-metric-api/interfaces.cuh; keep the three in step)
inline float thin_noise_f(constant MetalKP& p, float base, float lr, float r, float tem, float seed) {
  const float psi = base - tem / (r * sqrt(r) + p.a), cs = cos(psi), sn = sin(psi);
  if (p.tex_amp > 0.0f) {  // v2.4 filaments: fbm of tex_oct octaves, radial frequency tex_fr >> azimuthal tex_fphi
    float s = 0.0f, ws = 0.0f, w = 1.0f, f = 1.0f;
    for (int o = 0; o < p.tex_oct; ++o) {
      s += w * (2.0f * vnoise_f(f * p.tex_fphi * cs + 17.3f * float(o), f * p.tex_fphi * sn + 5.7f * float(o), f * p.tex_fr * lr + 11.1f * float(o) + seed) - 1.0f);
      ws += w; w *= 0.62f; f *= 2.0f;
    }
    return s / ws;
  }
  return 0.55f * vnoise_f(3.0f * cs, 3.0f * sn, 9.0f * lr + seed) + 0.45f * vnoise_f(9.0f * cs, 9.0f * sn, 28.0f * lr + seed);
}
inline float shear_seed_f(int k, int copy) { return 137.31f * float(2 * (((k % 64) + 64) % 64) + (copy == 0 ? 1 : 0)); }
inline float thin_pattern_f(constant MetalKP& p, float base, float lr, float r) {
  const float cyc = 28.0f, q = p.disk_time / cyc, ph0 = q - floor(q), ph1 = ph0 < 0.5f ? ph0 + 0.5f : ph0 - 0.5f;
  const float u = fabs(2.0f * ph0 - 1.0f), w1 = u * u * (3.0f - 2.0f * u);
  float n = thin_noise_f(p, base, lr, r, (ph1 - 0.5f) * cyc, shear_seed_f(int(floor(q + 0.5f)), 1));
  if (w1 < 1.0f) {  // contrast-preserving cross-fade of two independent copies
    const float n0 = thin_noise_f(p, base, lr, r, (ph0 - 0.5f) * cyc, shear_seed_f(int(floor(q)), 0)), mean = p.tex_amp > 0.0f ? 0.0f : 0.5f, w0 = 1.0f - w1;
    n = mean + (w0 * (n0 - mean) + w1 * (n - mean)) / sqrt(w0 * w0 + w1 * w1);
  }
  return p.tex_amp > 0.0f ? exp(p.tex_amp * n) : 0.55f + (1.15f - 0.55f) * n;
}

// v2.6 disk structure (aesthetic): logarithmic spiral arms rotating as a rigid pattern, radial rings with gaps (port of disk_struct_f in render.cu)
inline float disk_struct_f(constant MetalKP& p, float r, float phd, float tem) {
  float f = 1.0f;
  if (p.arm_amp > 0.0f) {
    const float psi = phd - p.arm_om * tem - log(r) * p.arm_cot;
    f *= fmax(0.0f, 1.0f + p.arm_amp * cos(float(p.arm_m) * psi));
  }
  if (p.ring_amp > 0.0f) {
    const float lr = log(r), fr = p.ring_freq;
    const float n = 0.7f * vnoise_f(fr * lr, 3.1f, 7.7f) + 0.3f * vnoise_f(2.3f * fr * lr, 9.3f, 1.9f);
    f *= exp(p.ring_amp * (2.0f * n - 1.0f));
    const float g = p.ring_gap;
    if (g > 0.0f && n < g) { const float s = n / g; f *= s * s; }
  }
  return f;
}
inline float disk_hmod_f(constant MetalKP& p, float r, float phd, float tem) {
  if (p.hv_amp <= 0.0f) return 1.0f;
  const float ang = phd - tem / (r * sqrt(r) + p.a), sn = sin(ang), cs = cos(ang), s = p.hv_scale;
  return exp(p.hv_amp * vnoise_f(cs * s + 21.7f, sn * s + 3.3f, log(r) * s * 1.5f));
}

inline float limb_eddington_f(float mu) { return (1.0f + 2.06f * mu) / (1.0f + 2.06f * 2.0f / 3.0f); }

inline void observer_to_zamo_f(float3 np, float3 beta, thread float3& n, thread float& dop) {
  float b2 = dot(beta, beta);
  if (b2 < 1e-30f) { n = np; dop = 1.0f; return; }
  float gamma = 1.0f / sqrt(1.0f - b2);
  float bn = dot(beta, np);
  float E = gamma * (1.0f + bn);
  float k = ((gamma - 1.0f) * bn / b2) + gamma;
  n = normalize(np + k * beta);
  dop = 1.0f / E;
}

inline float3 camera_ray_f(constant MetalKP& p, float x, float y) {
  float inv = rsqrt(1.0f + x * x + y * y);
  float3 fwd = float3(p.fwd[0], p.fwd[1], p.fwd[2]);
  float3 right = float3(p.right[0], p.right[1], p.right[2]);
  float3 up = float3(p.up[0], p.up[1], p.up[2]);
  return -(fwd + x * right + y * up) * inv;
}

// ------------------------------------------------------------------ Synchrotron, Torus and GRMHD
inline float k2_f(float z) {
  float K0, K1;
  if (z <= 2.0f) {
    float lz = log(0.5f * z), y = (z / 3.75f) * (z / 3.75f), w = z * z * 0.25f;
    float i0 = 1.0f + y * (3.5156229f + y * (3.0899424f + y * (1.2067492f + y * (0.2659732f + y * (0.0360768f + y * 0.0045813f)))));
    float i1 = z * (0.5f + y * (0.87890594f + y * (0.51498869f + y * (0.15084934f + y * (0.02658733f + y * (0.00301532f + y * 0.00032411f))))));
    K0 = -lz * i0 + (-0.57721566f + w * (0.42278420f + w * (0.23069756f + w * (0.03488590f + w * (0.00262698f + w * (0.00010750f + w * 0.0000074f))))));
    K1 = lz * i1 + (1.0f / z) * (1.0f + w * (0.15443144f + w * (-0.67278579f + w * (-0.18156897f + w * (-0.01919402f + w * (-0.00110404f + w * -0.00004686f))))));
  } else {
    float u = 2.0f / z, e = exp(-z) / sqrt(z);
    K0 = e * (1.25331414f + u * (-0.07832358f + u * (0.02189568f + u * (-0.01062446f + u * (0.00587872f + u * (-0.00251540f + u * 0.00053208f))))));
    K1 = e * (1.25331414f + u * (0.23498619f + u * (-0.03655620f + u * (0.01504268f + u * (-0.00780353f + u * (0.00325614f + u * -0.00068245f))))));
  }
  return K0 + 2.0f * K1 / z;
}

inline float synch_j_f(int emis, float ne, float thE, float nuB, float sinB, float nu_em) {
  if (emis == 1) {
    float nu_s = (2.0f / 9.0f) * nuB * sinB * thE * thE;
    float X = nu_em / nu_s;
    float c = pow(X, 1.0f / 3.0f);
    if (!(c < 80.0f)) return 0.0f;
    float sX = sqrt(X);
    float t = sX + 1.8877486253633869f * pow(sX, 1.0f / 3.0f);
    return ne * (kSynchE * kSynchE * 1.41421356237f * M_PI_F / (3.0f * kSynchC)) * nu_s / k2_f(1.0f / thE) * t * t * exp(-c);
  }
  float x = nu_em / (1.5f * nuB * sinB * thE * thE);
  float cx = pow(x, 1.0f / 3.0f);
  float II = 2.5651f * (1.0f + 1.92f / cx + 0.9977f / (cx * cx)) * exp(-1.8899f * cx);
  return ne * (kSynchE * kSynchE / (2.0f * 1.73205080757f * kSynchC)) * nu_em / (thE * thE) * II;
}

inline float expm1_f(float x) {
  return fabs(x) < 1e-4f ? (x + 0.5f * x * x) : (exp(x) - 1.0f);
}

struct TorusPt { float rho, thE, B, sinB, j, alpha, g, e_emit; };

inline bool torus_emit_f(constant MetalKP& p, float r, float mu, float L, float eobs_dop, thread TorusPt& o) {
  float a = p.a, s2 = 1.0f - mu * mu;
  if (s2 < 1e-8f || r < p.t_rin * 0.7f) return false;
  float Sig = r * r + a * a * mu * mu;
  float gtt = -(1.0f - 2.0f * r / Sig), gtp = -2.0f * a * r * s2 / Sig, gpp = (r * r + a * a + 2.0f * a * a * r * s2 / Sig) * s2;
  float det = gtt * gpp - gtp * gtp, itt = gpp / det, itp = -gtp / det, ipp = gtt / det;
  float ell = p.t_ell;
  float D = itt - 2.0f * ell * itp + ell * ell * ipp;
  if (D >= 0.0f) return false;
  float ut_abs = 1.0f / sqrt(-D), h = p.t_utin / ut_abs;
  if (h <= 1.0f) return false;
  float rho = pow((h - 1.0f) / (p.t_hmax - 1.0f), 1.0f / (p.t_gamma - 1.0f));
  if (rho < 1e-8f) return false;
  o.rho = rho;
  float thI = ((p.t_gamma - 1.0f) / p.t_gamma) * (h - 1.0f);
  float thE = p.th_e_max > 0.0f ? p.th_e_max * (h - 1.0f) / (p.t_hmax - 1.0f) : thI * (kSynchMp / kSynchMe / p.ti_te);
  o.thE = thE;
  if (thE < p.the_min) return false;
  float ne = p.ne0 * rho;
  float Pn = kSynchMp * thI + kSynchMe * thE;
  float B = sqrt((8.0f * M_PI_F * kSynchC * kSynchC / p.pbeta) * ne * Pn);
  o.B = B;
  float ut_low = -ut_abs, ut_up = ut_low * (itt - ell * itp), uphi_up = ut_low * (itp - ell * ipp), Om = uphi_up / ut_up;
  float e_emit = fabs(ut_up * (1.0f - Om * L));
  o.e_emit = e_emit;
  float g = eobs_dop / e_emit;
  o.g = g;
  float Delta = r * r - 2.0f * r + a * a, A = (r * r + a * a) * (r * r + a * a) - a * a * Delta * s2;
  float alz = sqrt(Sig * Delta / A), omz = 2.0f * a * r / A, varpi = sqrt(A / Sig * s2);
  float nphi = (L / varpi) * alz / (1.0f - omz * L), v = varpi * (Om - omz) / alz;
  float cB = (nphi - v) / (1.0f - v * nphi);
  float sinB = sqrt(fmax(0.0f, 1.0f - cB * cB));
  o.sinB = sinB;
  if (sinB <= 0.0f) { o.j = 0.0f; o.alpha = 0.0f; return true; }
  float nu_em = p.nu_obs / g;
  float nuB = (kSynchE / (2.0f * M_PI_F * kSynchMe * kSynchC)) * B;
  float jF = synch_j_f(p.emis, ne, thE, nuB, sinB, nu_em);
  o.j = jF;
  float xp = (kSynchH / (kSynchMe * kSynchC * kSynchC)) * nu_em / thE;
  float nus = nu_em * 1e-10f;
  float Bn = (2.0f * kSynchH * 1e30f / (kSynchC * kSynchC)) * nus * nus * nus / expm1_f(xp);
  o.alpha = xp > 80.0f ? 0.0f : (jF / Bn);
  return true;
}

inline float3 radio_rgb_f(constant MetalKP& p, float I) {
  float Tb = I * kSynchC * kSynchC / (2.0f * kSynchKb * p.nu_obs * p.nu_obs);
  float x = fmin(1.0f, fmax(0.0f, (log10(fmax(Tb, 1.0f)) - p.tb_lo) / (p.tb_hi - p.tb_lo)));
  float r = fmin(1.0f, 2.0f * x), g = fmin(1.0f, fmax(0.0f, 2.0f * x - 0.5f)), b = fmin(1.0f, fmax(0.0f, 2.0f * x - 1.0f));
  return float3(pow(r, 2.2f), pow(g, 2.2f), pow(b, 2.2f));
}

// E1/E2: the same "afmhot" false colour for the bolometric intensity of the spherical inflow / jet cones, log10 I in [lo, hi] (code units, M = 1)
inline float3 sph_rgb_f(constant MetalKP& p, float I, bool cones) {
  const float lo = cones ? p.c_lo : p.s_lo, hi = cones ? p.c_hi : p.s_hi;
  const float x = fmin(1.0f, fmax(0.0f, (log10(fmax(I, 1e-30f)) - lo) / (hi - lo)));
  const float r = fmin(1.0f, 2.0f * x), g = fmin(1.0f, fmax(0.0f, 2.0f * x - 0.5f)), b = fmin(1.0f, fmax(0.0f, 2.0f * x - 1.0f));
  return float3(pow(r, 2.2f), pow(g, 2.2f), pow(b, 2.2f));
}

// v4.0 parametric RIAF (port of riaf_emit<float>): n_e = ne0 (r/6)^-pn exp(-z^2/2H^2) (H = hr r), Theta_e = theta_e_max (r/6)^-pt, B from the plasma beta, fluid on circular
// orbits at xi Omega_K, toroidal field; ISCO (rin) < r < riaf_rout.
inline bool riaf_emit_f(constant MetalKP& p, float r, float mu, float L, float eobs_dop, thread TorusPt& o) {
  const float a = p.a, s2 = 1.0f - mu * mu;
  if (s2 < 1e-8f || r < p.rin || r > p.r_rout) return false;
  const float Sig = r * r + a * a * mu * mu;
  const float gtt = -(1.0f - 2.0f * r / Sig), gtp = -2.0f * a * r * s2 / Sig, gpp = (r * r + a * a + 2.0f * a * a * r * s2 / Sig) * s2;
  const float Om = p.r_xi / (r * sqrt(r) + a);
  const float den = -(gtt + 2.0f * gtp * Om + gpp * Om * Om);
  if (den <= 0.0f) return false;
  const float ut_up = 1.0f / sqrt(den);
  const float x = r / 6.0f, z = r * mu, H = p.r_hr * r;
  const float rho = pow(x, -p.r_pn) * exp(-0.5f * z * z / (H * H));
  if (rho < 1e-8f) return false;
  o.rho = rho;
  const float thE = p.th_e_max * pow(x, -p.r_pt);
  o.thE = thE;
  if (thE < p.the_min) return false;
  const float thI = thE * (p.ti_te * kSynchMe / kSynchMp);
  const float ne = p.ne0 * rho;
  const float Pn = kSynchMp * thI + kSynchMe * thE;
  const float B = sqrt((8.0f * M_PI_F * kSynchC * kSynchC / p.pbeta) * ne * Pn);
  o.B = B;
  const float e_emit = fabs(ut_up * (1.0f - Om * L));
  o.e_emit = e_emit;
  const float g = eobs_dop / e_emit;
  o.g = g;
  const float Delta = r * r - 2.0f * r + a * a, A = (r * r + a * a) * (r * r + a * a) - a * a * Delta * s2;
  const float alz = sqrt(Sig * Delta / A), omz = 2.0f * a * r / A, varpi = sqrt(A / Sig * s2);
  const float nphi = (L / varpi) * alz / (1.0f - omz * L), v = varpi * (Om - omz) / alz;
  const float cB = (nphi - v) / (1.0f - v * nphi);
  const float sinB = sqrt(fmax(0.0f, 1.0f - cB * cB));
  o.sinB = sinB;
  if (sinB <= 0.0f) { o.j = 0.0f; o.alpha = 0.0f; return true; }
  const float nu_em = p.nu_obs / g;
  const float nuB = (kSynchE / (2.0f * M_PI_F * kSynchMe * kSynchC)) * B;
  const float jF = synch_j_f(p.emis, ne, thE, nuB, sinB, nu_em);
  o.j = jF;
  const float xp = (kSynchH / (kSynchMe * kSynchC * kSynchC)) * nu_em / thE;
  const float nus = nu_em * 1e-10f;
  const float Bn = (2.0f * kSynchH * 1e30f / (kSynchC * kSynchC)) * nus * nus * nus / expm1_f(xp);
  o.alpha = xp > 80.0f ? 0.0f : (jF / Bn);
  return true;
}

// FMKS and GRMHD sampling
inline float f_theta(constant MetalKP& p, float X1, float X2, thread float* dth2) {
  float hs = p.g_hslope, pa = p.g_palpha, xt = p.g_pxt, pn = p.g_pnorm;
  float tg = 3.14159265f * X2 + 0.5f * (1.0f - hs) * sin(6.2831853f * X2), y = 2.0f * X2 - 1.0f;
  float yr = pow(fabs(y) / xt, pa);
  float tj = pn * y * (1.0f + yr / (pa + 1.0f)) + 1.57079633f, w = exp(p.g_ms * (p.g_startx1 - X1));
  if (dth2) {
    float dg = 3.14159265f + (1.0f - hs) * 3.14159265f * cos(6.2831853f * X2), dj = 2.0f * pn * (1.0f + yr);
    *dth2 = dg + w * (dj - dg);
  }
  return tg + w * (tj - tg);
}

inline bool f_inv_theta_exact(constant MetalKP& p, float X1, float th, thread float& X2) {
  float lo = 0.0f, hi = 1.0f, x = th * 0.31830989f;
  for (int it = 0; it < 40; ++it) {
    float d;
    float f = f_theta(p, X1, x, &d) - th;
    if (fabs(f) < 2e-7f || hi - lo < 1e-7f) break;
    if (f > 0.0f) hi = x; else lo = x;
    float xn = x - f / d;
    if (!(xn > lo && xn < hi)) xn = 0.5f * (lo + hi);
    x = xn;
  }
  X2 = x;
  return true;
}

inline bool f_inv_theta(constant MetalKP& p, float X1, float th, thread float& X2, texture2d<float, access::sample> g_theta_lut) {
  if (!p.has_theta_lut) return f_inv_theta_exact(p, X1, th, X2);
  constexpr sampler lut_smp(coord::normalized, address::clamp_to_edge, filter::linear);
  float s1 = (X1 - p.g_startx1) / (float(p.g_n1) * p.g_dx1);
  float x = g_theta_lut.sample(lut_smp, float2(s1, th * 0.31830989f)).x;
  for (int it = 0; it < 2; ++it) {
    float d;
    float f = f_theta(p, X1, x, &d) - th;
    x = fmin(1.0f, fmax(0.0f, x - f / fmax(d, 1e-6f)));
  }
  X2 = x;
  return true;
}

struct GrmPt { float rho, thI, absb, beta; float u[4], b[4]; };

inline bool grmhd_sample(constant MetalKP& p, float r, float mu, float phi_bl, thread GrmPt& o,
                         texture3d<float, access::sample> g_tex0, texture3d<float, access::sample> g_tex1,
                         texture3d<float, access::sample> g_tex2, texture2d<float, access::sample> g_theta_lut,
                         texture3d<float, access::sample> g_tex2_0, texture3d<float, access::sample> g_tex2_1,
                         texture3d<float, access::sample> g_tex2_2) {
  float X1 = log(r), s1 = (X1 - p.g_startx1) / (float(p.g_n1) * p.g_dx1);
  if (s1 <= 0.0f || s1 >= 1.0f) return false;
  float X2;
  f_inv_theta(p, X1, acos(fmin(1.0f, fmax(-1.0f, mu))), X2, g_theta_lut);
  float a = p.a, phi = phi_bl;
  if (a != 0.0f) {
    float rp = 1.0f + sqrt(fmax(0.0f, 1.0f - a * a)), rm = 1.0f - sqrt(fmax(0.0f, 1.0f - a * a));
    if (r > rp) phi += a / (rp - rm) * log((r - rp) / (r - rm));
  }
  float s3 = phi * 0.15915494f; s3 -= floor(s3);
  constexpr sampler grm_smp(coord::normalized, s_address::repeat, t_address::clamp_to_edge, r_address::clamp_to_edge, filter::linear);
  float4 t0, t1, t2;
  if (p.g_blend) {
    const float tau = p.g_tau, om_dt = (p.g_pat * p.g_dtM) / (r * sqrt(r) + a) * 0.15915494f;
    float sa = s3 - tau * om_dt, sb = s3 + (1.0f - tau) * om_dt;
    sa -= floor(sa); sb -= floor(sb);
    const float4 a0 = g_tex0.sample(grm_smp, float3(sa, X2, s1));
    const float4 a1 = g_tex1.sample(grm_smp, float3(sa, X2, s1));
    const float4 a2 = g_tex2.sample(grm_smp, float3(sa, X2, s1));
    const float4 b0 = g_tex2_0.sample(grm_smp, float3(sb, X2, s1));
    const float4 b1 = g_tex2_1.sample(grm_smp, float3(sb, X2, s1));
    const float4 b2 = g_tex2_2.sample(grm_smp, float3(sb, X2, s1));
    t0 = mix(a0, b0, tau);
    t1 = mix(a1, b1, tau);
    t2 = mix(a2, b2, tau);
  } else {
    t0 = g_tex0.sample(grm_smp, float3(s3, X2, s1));
    t1 = g_tex1.sample(grm_smp, float3(s3, X2, s1));
    t2 = g_tex2.sample(grm_smp, float3(s3, X2, s1));
  }
  o.rho = t0.x; o.thI = t0.y; o.absb = t0.z; o.beta = t0.w;
  float th = acos(fmin(1.0f, fmax(-1.0f, mu))), s2 = sin(th) * sin(th), rho2 = r * r + a * a * mu * mu, z = 2.0f * r / rho2;
  float gtt = -1.0f + z, gtr = z, gtp = -a * s2 * z, grr = 1.0f + z, grp = -a * s2 * (1.0f + z), gthth = rho2, gpp = s2 * (rho2 + a * a * s2 * (1.0f + z));
  float ur = t1.y, uth = t1.z, uph = t1.w, ut = t1.x;
  float C = grr * ur * ur + gthth * uth * uth + gpp * uph * uph + 2.0f * grp * ur * uph + 1.0f, Bc = 2.0f * (gtr * ur + gtp * uph);
  for (int it = 0; it < 3; ++it) { float f = gtt * ut * ut + Bc * ut + C, df = 2.0f * gtt * ut + Bc; if (fabs(df) > 1e-12f) ut -= f / df; }
  o.u[0] = ut; o.u[1] = ur; o.u[2] = uth; o.u[3] = uph;
  float bt = t2.x, br = t2.y, bth = t2.z, bp = t2.w;
  float ub = gtt * ut * bt + gtr * (ut * br + ur * bt) + gtp * (ut * bp + uph * bt) + grr * ur * br + gthth * uth * bth + grp * (ur * bp + uph * br) + gpp * uph * bp;
  bt += ub * ut; br += ub * ur; bth += ub * uth; bp += ub * uph;
  float nb = gtt * bt * bt + 2.0f * gtr * bt * br + 2.0f * gtp * bt * bp + grr * br * br + gthth * bth * bth + 2.0f * grp * br * bp + gpp * bp * bp;
  float inv = nb > 1e-30f ? rsqrt(nb) : 0.0f;
  o.b[0] = bt * inv; o.b[1] = br * inv; o.b[2] = bth * inv; o.b[3] = bp * inv;
  return true;
}


// ------------------------------------------------------------------ Wormhole ds^2 = -dt^2 + dl^2 + r(l)^2 dOmega^2 (port of wh_trace: float equivalent of bhs::wh::trace)
inline float wh_r(constant MetalKP& p, float l) {
  const float rho = p.wh_rho;
  if (p.wh_ellis) return sqrt(rho * rho + l * l);
  const float al = fabs(l), a = p.wh_a;
  if (al <= a) return rho;
  const float M = p.wh_M, x = 2.0f * (al - a) / (3.14159265f * M);
  return rho + M * (x * atan(x) - 0.5f * log(1.0f + x * x));
}
inline float wh_drdl(constant MetalKP& p, float l) {
  if (p.wh_ellis) return l / sqrt(p.wh_rho * p.wh_rho + l * l);
  const float al = fabs(l), a = p.wh_a;
  if (al <= a) return 0.0f;
  const float x = 2.0f * (al - a) / (3.14159265f * p.wh_M);
  return copysign(0.63661977f * atan(x), l);
}
// viewing ray from the camera at rest at l_c with cos(alpha) = initial p_l; returns the final side (+1/-1) and the angle psi swept in the plane (with flat tail)
inline void wh_trace_exact(constant MetalKP& p, float cos_alpha, float sin_alpha, thread int& side, thread float& psi_out) {
  const float lc = p.wh_lc, lmax = p.wh_lmax, rho = p.wh_rho;
  const float B = wh_r(p, lc) * sin_alpha, B2 = B * B;
  float l = lc, pl = cos_alpha, psi = 0.0f;
  side = 0; psi_out = 0.0f;
  for (int it = 0; it < 40000; ++it) {
    const float r = wh_r(p, l);
    if (fabs(l) > lmax) { side = l > 0.0f ? 1 : -1; psi_out = psi + asin(fmin(1.0f, B / r)); return; }
    const float h = 0.02f * fmin(r, 5.0f * rho + 0.2f * fabs(l)) + 1e-9f;
    float k1[3], k2[3], k3[3], k4[3];
    {
      const float rr = wh_r(p, l); k1[0] = pl; k1[1] = B2 * wh_drdl(p, l) / (rr * rr * rr); k1[2] = B / (rr * rr);
    }
    {
      const float ll = l + 0.5f * h * k1[0], pp = pl + 0.5f * h * k1[1], rr = wh_r(p, ll); k2[0] = pp; k2[1] = B2 * wh_drdl(p, ll) / (rr * rr * rr); k2[2] = B / (rr * rr);
    }
    {
      const float ll = l + 0.5f * h * k2[0], pp = pl + 0.5f * h * k2[1], rr = wh_r(p, ll); k3[0] = pp; k3[1] = B2 * wh_drdl(p, ll) / (rr * rr * rr); k3[2] = B / (rr * rr);
    }
    {
      const float ll = l + h * k3[0], pp = pl + h * k3[1], rr = wh_r(p, ll); k4[0] = pp; k4[1] = B2 * wh_drdl(p, ll) / (rr * rr * rr); k4[2] = B / (rr * rr);
    }
    l += h / 6.0f * (k1[0] + 2.0f * k2[0] + 2.0f * k3[0] + k4[0]);
    pl += h / 6.0f * (k1[1] + 2.0f * k2[1] + 2.0f * k3[1] + k4[1]);
    psi += h / 6.0f * (k1[2] + 2.0f * k2[2] + 2.0f * k3[2] + k4[2]);
  }
  side = l > 0.0f ? 1 : -1; psi_out = psi;  // did not terminate: ray trapped near the turning radius
}

inline void wh_trace(constant MetalKP& p, float cos_alpha, float sin_alpha, thread int& side, thread float& psi_out,
                     device const float2* wh_lut) {
  if (p.has_wh_lut && sin_alpha >= 0.0f) {
    // Symmetric lookup in alpha in [0, pi] so mirror frames (l = +4 vs l = -4) are bit-identical
    // and psi(alpha) is smooth at alpha = 0, pi (unlike cos_alpha, where d(psi)/d(cos_alpha) diverges).
    const float ca_sym = p.wh_lc < 0.0f ? -cos_alpha : cos_alpha;
    const float alpha = atan2(sin_alpha == 0.0f ? 0.0f : sin_alpha, ca_sym);
    const float u = alpha * 0.3183098861837907f;
    const float pos = u * 4096.0f - 0.5f;
    const int i0 = clamp(int(floor(pos)), 0, 4095);
    const int i1 = min(i0 + 1, 4095);
    const float f = clamp(pos - float(i0), 0.0f, 1.0f);
    const float2 a = wh_lut[i0], b = wh_lut[i1];
    // Adjacent texels with opposite side or high curvature (|v.y| < 1.0) fall back to exact RK4.
    if (fabs(a.y) > 0.99999f && fabs(b.y) > 0.99999f && a.y == b.y) {
      const int s_abs = a.y > 0.0f ? 1 : -1;
      side = p.wh_lc < 0.0f ? -s_abs : s_abs;
      psi_out = mix(a.x, b.x, f);
      return;
    }
  }
  wh_trace_exact(p, cos_alpha, sin_alpha, side, psi_out);
}


// ------------------------------------------------------------------ E4 X-ray lamppost (port of lp_log10e, xray_rgb, redshift_plunge)
// log10 eps_E(r) (maximum 0) from the table on the ln r grid; below the first radius the first value, beyond the last the power-law slope of the last segment
inline float lp_log10e_f(constant MetalKP& p, device const float* lp_tab, float r) {
  const float x = log(r);
  if (x <= p.lp_lmin) return lp_tab[0];
  if (x >= p.lp_lmax) return lp_tab[p.lp_n - 1] + p.lp_slope * (x - p.lp_lmax) * 0.43429448190325176f;
  const float u = (x - p.lp_lmin) / (p.lp_lmax - p.lp_lmin) * float(p.lp_n - 1);
  const int i = min(p.lp_n - 2, int(u));
  const float f = u - float(i);
  return (1.0f - f) * lp_tab[i] + f * lp_tab[i + 1];
}
// "afmhot" false colour of log10 of the bolometric reflected intensity
inline float3 xray_rgb_f(float lI, float lo, float hi) {
  const float x = fmin(1.0f, fmax(0.0f, (lI - lo) / (hi - lo)));
  const float r = fmin(1.0f, 2.0f * x), g = fmin(1.0f, fmax(0.0f, 2.0f * x - 0.5f)), b = fmin(1.0f, fmax(0.0f, 2.0f * x - 1.0f));
  return float3(pow(r, 2.2f), pow(g, 2.2f), pow(b, 2.2f));
}
// plunging region: g = E_obs / E_gas of the camera photon (E = 1, L, Q) at a gas that falls on the geodesic with the E and L of the ISCO
inline float redshift_plunge_f(constant MetalKP& p, float r, float L, float Q, float vr) {
  const float a = p.a, s = sin(p.theta), mu = cos(p.theta);
  const float Sigma = p.dist * p.dist + a * a * mu * mu, Delta = p.dist * p.dist - 2.0f * p.dist + a * a, rr = p.dist * p.dist + a * a;
  const float A = rr * rr - a * a * Delta * s * s, alpha = sqrt(Sigma * Delta / A), omega = 2.0f * a * p.dist / A;
  const float E_obs = (1.0f - omega * L) / alpha;
  const float D = r * r - 2.0f * r + a * a, E = p.lp_E, Lg = p.lp_L;
  const float ut = ((r * r + a * a + 2.0f * a * a / r) * E - 2.0f * a * Lg / r) / D, uph = ((1.0f - 2.0f / r) * Lg + 2.0f * a * E / r) / D;
  const float Ag = E * (r * r + a * a) - a * Lg, Bg = Lg - a * E;
  const float ur = -sqrt(fmax(0.0f, (Ag * Ag - D * (r * r + Bg * Bg)) / (r * r * r * r)));
  const float R = (r * r + a * a - a * L) * (r * r + a * a - a * L) - D * (Q + (L - a) * (L - a));
  const float pr = (vr > 0.0f ? -1.0f : 1.0f) * sqrt(fmax(R, 0.0f)) / D;
  return E_obs / (ut - L * uph - pr * ur);
}

// ------------------------------------------------------------------ 3D disk filaments (interstellar3d): port of render.cu disk_filaments_noise / _eval;
// the radial clocks are bhs::shear::radial_copy (core/include/bhs/shear.hpp). Keep the three in step: tests/metal_features.py compares the images with CUDA.
constant float kFilMinDepth = 1e-4f;  // see add_filaments (render.cu)
constant int kShearCopies = 3;
constant float kShearBandSpacing = 0.25f, kShearLifeRad = 3.0f;
struct ShearCopy { float weight, age, seed; };
inline ShearCopy radial_copy_f(float lnr, float t, float a, int band, int c) {
  const float x = lnr / kShearBandSpacing, x0 = floor(x), f = x - x0, hi = f * f * (3.0f - 2.0f * f);
  const int j = int(x0) + band;
  const float rj = exp(float(j) * kShearBandSpacing), life = kShearLifeRad * (rj * rj / exp(0.5f * float(j) * kShearBandSpacing) + a);  // kShearLifeRad / Omega(rj)
  const float offset = float(j) * 0.6180339887498949f, q = t / life + (offset - floor(offset)) + float(c) / float(kShearCopies);
  const float born = floor(q), phase = q - born, s = sin(3.141592653589793f * phase);
  const int life_id = ((int(born) % 32) + 32) % 32, id = (life_id * kShearCopies + c) * 2 + (((j % 2) + 2) % 2);
  return ShearCopy{(band == 0 ? 1.0f - hi : hi) * s * s, (phase - 0.5f) * life, 17.31f * float(id + 1)};
}
// the filament noise has no error-free transformations (unlike df64) and no NaN tests, so fast math is safe for it, and only for it
#pragma METAL fp math_mode(fast)
inline uint hash_mix(uint h) {  // the finaliser of hash3
  h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
  return h;
}
inline float vnoise_fil(float x, float y, float z) {  // same lattice, written as in render.cu: per-axis hash products computed once, FMA interpolation
  const float fxf = floor(x), fyf = floor(y), fzf = floor(z);
  const float fx = x - fxf, fy = y - fyf, fz = z - fzf;
  const float sx = fx * fx * (3.0f - 2.0f * fx), sy = fy * fy * (3.0f - 2.0f * fy), sz = fz * fz * (3.0f - 2.0f * fz);
  const uint a0 = uint(int(fxf)) * 0x9E3779B1u, a1 = a0 + 0x9E3779B1u, b0 = uint(int(fyf)) * 0x85EBCA6Bu, b1 = b0 + 0x85EBCA6Bu;
  const uint c0 = uint(int(fzf)) * 0xC2B2AE35u, c1 = c0 + 0xC2B2AE35u;
  const uint4 h0 = uint4(a0, a1, a0, a1) ^ uint4(b0, b0, b1, b1);
  uint4 l = h0 ^ c0, u = h0 ^ c1;
  l ^= l >> 15; l *= 0x2C1B3C6Du; l ^= l >> 12; l *= 0x297A2D39u; l ^= l >> 15;
  u ^= u >> 15; u *= 0x2C1B3C6Du; u ^= u >> 12; u *= 0x297A2D39u; u ^= u >> 15;
  const float4 vl = float4(l & 0xFFFFFFu) * (1.0f / 16777216.0f), vu = float4(u & 0xFFFFFFu) * (1.0f / 16777216.0f);
  const float4 v = fma(float4(sz), vu - vl, vl);
  const float2 e = fma(float2(sx), v.yw - v.xz, v.xz);
  return fma(sy, e.y - e.x, e.x);
}

__attribute__((noinline)) float fbm_fil(float x, float y, float z) {  // not inlined: one copy of the noise for the 6 calls (as in render.cu)
  float s = 0.0f, wsum = 0.0f, w = 1.0f, f = 1.0f;
  for (int k = 0; k < kTurbOct; ++k) {
    s += w * (2.0f * vnoise_fil(f * x + 17.31f * k, f * y + 5.77f * k, f * z + 11.13f * k) - 1.0f);
    wsum += w; w *= 0.5f; f *= 2.0f;
  }
  return s / wsum;
}
#pragma METAL fp math_mode(safe)

struct FilNoise { float fil1, fil2, clump, dust; };  // the raw noises (fbm, zero mean) of one copy
inline FilNoise disk_filaments_noise(float r, float phd, float tem_win, float r32, float af, float mu, float seed) {
  const float ph_k = phd - tem_win / (r32 + af), lr = log(r);
  const float sc = sin(ph_k), cc = cos(ph_k);
  const float wx = fbm_fil(4.2f * lr + 0.6f * cc + seed, 1.6f * cc, 1.6f * sc + 3.0f * mu);
  const float wy = fbm_fil(4.2f * lr - 0.6f * sc + seed, 1.6f * sc, 1.6f * cc - 3.0f * mu);
  FilNoise n;
  n.fil1 = fbm_fil(14.0f * lr + 1.4f * cc + 2.1f * wx + seed, 2.2f * cc + 0.8f * sc + 1.5f * wy, 2.2f * sc + 6.0f * mu + 1.1f * wx);
  n.fil2 = fbm_fil(28.0f * lr - 1.1f * sc + 1.6f * wy + seed, 3.4f * cc + 1.2f * wx, 3.4f * sc + 10.0f * mu);
  n.clump = fbm_fil(3.5f * lr + 0.8f * wx + seed, 1.4f * cc, 1.4f * sc);
  n.dust = fbm_fil(5.0f * lr + wx + seed, 2.0f * cc, 2.0f * sc + 4.0f * mu);
  return n;
}
inline void disk_filaments_eval(constant MetalKP& p, float r, float rout, float phd, float tem, float r32, float af, float mu, float z, float H, float w,
                                thread float& alpha, thread float& T_fil, thread float& alpha_dust) {
  const float lr = log(r);
  FilNoise n = {0.0f, 0.0f, 0.0f, 0.0f};
  float sum_w2 = 0.0f;
  for (int band = 0; band < 2; ++band)
    for (int c = 0; c < kShearCopies; ++c) {
      const ShearCopy k = radial_copy_f(lr, tem, af, band, c);
      if (k.weight < 1e-3f) continue;
      const FilNoise m = disk_filaments_noise(r, phd, k.age, r32, af, mu, k.seed);
      n.fil1 += k.weight * m.fil1; n.fil2 += k.weight * m.fil2; n.clump += k.weight * m.clump; n.dust += k.weight * m.dust;
      sum_w2 += k.weight * k.weight;
    }
  const float norm = rsqrt(sum_w2);  // zero-mean noises: keeps their variance
  n.fil1 *= norm; n.fil2 *= norm; n.clump *= norm; n.dust *= norm;
  const float ridge = pow(fmax(0.0f, 1.0f - fabs(n.fil1)), 2.2f) * (0.55f + 0.65f * pow(fmax(0.0f, 1.0f - fabs(n.fil2)), 1.8f));
  const float clump = 0.35f + 0.85f * fmax(0.0f, 0.5f + 0.5f * n.clump);
  const float dust_n = fmax(0.0f, -n.fil1) * (0.4f + 0.6f * fmax(0.0f, -n.dust));
  alpha *= (0.12f + p.disk_filaments * 3.2f * ridge * clump);
  T_fil = 0.72f + 0.55f * fmin(1.2f, ridge);
  const float dust_r = fmin(1.0f, fmax(0.0f, (r - 0.42f * rout) / (0.40f * rout)));
  alpha_dust = p.disk_filaments * 2.1f * dust_r * dust_n * w * p.v_tau / (2.50662827f * H) * exp(-0.5f * z * z / (H * H));
}

// ------------------------------------------------------------------ Volumetric accumulator
struct NoVol {
  static constant bool kActive = false;
  int nsub = 1;
  bool slow = false;
  float T = 0.0f;
  void begin(float, float) {}
  float sigma(float) const { return 1.0f; }
  float mu_s() const { return 0.0f; }
  float cap(float) const { return 1e30f; }
  bool opaque() const { return false; }
  void add(float, float, float, float, float, float) {}
};

struct VolAcc {
  static constant bool kActive = true;
  constant MetalKP& p;
  device const float* lut;
  device const float* nt_tab;
  texture3d<float, access::sample> g_tex0, g_tex1, g_tex2, g_tex2_0, g_tex2_1, g_tex2_2, d_tex0, d_tex1;
  texture2d<float, access::sample> g_theta_lut;
  float dop, eobs = 1.0f, L = 0.0f, trans = 1.0f;
  float T = 0.0f, tref = 0.0f, T_half = -1.0f;
  bool slow = false;
  float3 I = float3(0.0f);
  float Irad = 0.0f;
  float Qc = 0.0f, null_err = 0.0f;
  int nsub;
  // gridless debris (set by kernel_trace only): xyz + 1/(2 radius^2), covariant 4-velocity, cell -> range of cell_indices
  device const float4* part_pos = nullptr;
  device const float4* part_vel = nullptr;
  device const int* cell_start = nullptr;
  device const int* cell_end = nullptr;
  device const int* cell_indices = nullptr;

  inline int mdl() const { return kModel >= 0 ? kModel : p.model; }

  VolAcc(constant MetalKP& pp, device const float* l, device const float* nt,
         texture3d<float, access::sample> gt0, texture3d<float, access::sample> gt1,
         texture3d<float, access::sample> gt2, texture2d<float, access::sample> gtl,
         texture3d<float, access::sample> gt2_0, texture3d<float, access::sample> gt2_1,
         texture3d<float, access::sample> gt2_2,
         texture3d<float, access::sample> dt0, texture3d<float, access::sample> dt1, float d)
      : p(pp), lut(l), nt_tab(nt), g_tex0(gt0), g_tex1(gt1), g_tex2(gt2),
        g_tex2_0(gt2_0), g_tex2_1(gt2_1), g_tex2_2(gt2_2), d_tex0(dt0), d_tex1(dt1), g_theta_lut(gtl),
        dop(d), slow(pp.slow != 0), nsub(pp.v_sub) {}

  VolAcc(constant MetalKP& pp, device const float* l, device const float* nt,
         texture3d<float, access::sample> gt0, texture3d<float, access::sample> gt1,
         texture3d<float, access::sample> gt2, texture2d<float, access::sample> gtl,
         texture3d<float, access::sample> gt2_0, texture3d<float, access::sample> gt2_1,
         texture3d<float, access::sample> gt2_2, float d)
      : p(pp), lut(l), nt_tab(nt), g_tex0(gt0), g_tex1(gt1), g_tex2(gt2),
        g_tex2_0(gt2_0), g_tex2_1(gt2_1), g_tex2_2(gt2_2), d_tex0(gt0), d_tex1(gt1), g_theta_lut(gtl),
        dop(d), slow(pp.slow != 0), nsub(pp.v_sub) {}

  void begin(float L_, float Q_) {
    float Lg = p.nodoppler ? 0.0f : L_;
    L = Lg;
    float s = p.theta_sin_df.x, mu = p.theta_cos_df.x;
    float Sigma = p.dist * p.dist + p.a * p.a * mu * mu, Delta = p.dist * p.dist - 2.0f * p.dist + p.a * p.a;
    float rr = p.dist * p.dist + p.a * p.a, A = rr * rr - p.a * p.a * Delta * s * s;
    eobs = (1.0f - 2.0f * p.a * p.dist / A * Lg) / sqrt(Sigma * Delta / A);
    Qc = Q_;
    tref = (p.dist + 2.0f * log(p.dist / 2.0f - 1.0f)) - (10.0f + 2.0f * log(4.0f));
  }

  float mu_s() const { return mdl() == 5 ? p.c_mu : 0.0f; }  // E2: the emitting surface is |mu| = mu_s (0: the equatorial layer)
  float sigma(float r) const {
    return mdl() == 5 ? p.c_wmu : mdl() >= 1 ? 1.0f : (p.v_flare == 0.0f ? p.v_hr : p.v_hr * pow(r * 0.1f, p.v_flare));
  }

  float cap(float r) const {
    if (mdl() == 2) return r < p.g_rcap ? fmin(p.g_step * r, 2.0f) / (r * r + p.a * p.a) : 1e30f;
    if (mdl() == 6) return (p.has_debris && r < 1.05f * exp(p.d_l0 + p.d_dl)) ? 0.01f * r / (r * r + p.a * p.a) : 1e30f;
    if (mdl() == 5) return r < 1.05f * p.c_rout ? 0.1f * r / (r * r + p.a * p.a) : 1e30f;
    if (mdl() == 4) return r < 1.05f * p.s_rout ? 0.1f * r / (r * r + p.a * p.a) : 1e30f;  // ds ~ r/10 (j ~ r^-alpha: smooth on the scale r)
    if (mdl() == 3) return r < 1.5f * p.r_rout ? fmin(0.5f, 0.25f * p.r_hr * r) / (r * r + p.a * p.a) : 1e30f;  // ds ~ a quarter of the local scale height
    return (mdl() == 1 && r < 4.0f * p.t_rmax) ? p.t_step / (r * r + p.a * p.a) : 1e30f;
  }

  bool opaque() const { return trans < 1e-3f; }

  void add_torus(float rf, float muf, float dM) {
    TorusPt o;
    const bool ok = mdl() == 3 ? riaf_emit_f(p, rf, muf, L, eobs * dop, o) : torus_emit_f(p, rf, muf, L, eobs * dop, o);
    if (!ok || o.j <= 0.0f) return;
    float Sig = rf * rf + p.a * p.a * muf * muf;
    float ds = o.e_emit * Sig * dM * p.mcm;
    float dtau = o.alpha * ds, g = o.g;
    float frac = dtau > 1e-6f ? -expm1_f(-dtau) / dtau : 1.0f;
    Irad += trans * g * g * g * o.j * ds * frac;
    trans *= exp(-dtau);
    if (T_half < 0.0f && trans < 0.5f) T_half = T;
  }

  void add_grmhd(float rf, float muf, float phif, float dM, float y1, float y3) {
    GrmPt o;
    if (!grmhd_sample(p, rf, muf, phif + p.phi, o, g_tex0, g_tex1, g_tex2, g_theta_lut, g_tex2_0, g_tex2_1, g_tex2_2)) return;  // the ray's phi is relative to the camera: add its azimuth (the snapshot is not axisymmetric)
    if (!(o.rho > 0.0f)) return;
    if (p.g_scut > 0.0f && o.absb * o.absb > p.g_scut * o.rho) return;  // E3: sigma = b^2/rho above the cut (jet funnel, density at the floor): no emission
    float r = rf, mu = muf, a = p.a, Lp = L;
    float s = sqrt(fmax(1e-12f, 1.0f - mu * mu)), Delta = r * r - 2.0f * r + a * a;
    float Rr = (r * r + a * a - a * Lp) * (r * r + a * a - a * Lp) - Delta * ((Lp - a) * (Lp - a) + Qc);
    float Mm = (1.0f - mu * mu) * (Qc + a * a * mu * mu) - Lp * Lp * mu * mu;
    float prBL = (y1 > 0.0f ? -1.0f : 1.0f) * sqrt(fmax(Rr, 0.0f)) / Delta;
    float pth = (y3 >= 0.0f ? 1.0f : -1.0f) * sqrt(fmax(Mm, 0.0f) / fmax(1.0f - mu * mu, 1e-12f));
    float pt = -1.0f, pr = prBL + (2.0f * r - a * Lp) / Delta, pp = Lp;
    if (p.rcheck) {
      float S = r * r + a * a * mu * mu, s2 = s * s;
      float gtt_i = -(1.0f + 2.0f * r / S), gtr_i = 2.0f * r / S, grr_i = Delta / S, grp_i = a / S, gthth_i = 1.0f / S, gpp_i = 1.0f / (S * s2);
      float nul = gtt_i * pt * pt + 2.0f * gtr_i * pt * pr + grr_i * pr * pr + 2.0f * grp_i * pr * pp + gthth_i * pth * pth + gpp_i * pp * pp;
      null_err = fmax(null_err, fabs(nul));
    }
    float E = -(pt * o.u[0] + pr * o.u[1] + pth * o.u[2] + pp * o.u[3]);
    if (!(E > 1e-6f)) return;
    float pb = pt * o.b[0] + pr * o.b[1] + pth * o.b[2] + pp * o.b[3];
    float cB = fmin(1.0f, fmax(-1.0f, pb / E)), sinB = sqrt(fmax(0.0f, 1.0f - cB * cB));
    float g = eobs * dop / E, thI = o.thI;
    if (p.grmhd_optical) {  // port of the p.grmhd_optical branch of add_grmhd (render.cu): grey opacity ~ rho^2, black body at a temperature from theta_i
      if (o.rho < 0.02f) return;
      const float Sig = r * r + a * a * mu * mu;
      const float dtau = p.v_tau * o.rho * o.rho * E * Sig * dM;
      const float Tobs = g * p.tpeak * pow(fmax(thI / 0.0025f, 0.0f), 0.35f);
      const float3 c = lut_lookup(lut, Tobs);
      const float wgt = trans * (-expm1_f(-dtau)) * p.exposure;
      I += wgt * c;
      trans *= exp(-dtau);
      return;
    }
    float thE;
    if (p.el_model == 2) thE = p.g_ce * thI;
    else if (p.el_model == 1) {  // R_high, EHT convention (ipole; EHT GRRT formula list eq. 8): Theta_e = (m_p/m_e)(ge-1)(gp-1)/((gp-1) + (ge-1) R) u/rho
      float b2 = o.beta * o.beta;
      float R = (p.g_rhigh * b2 + 1.0f) / (1.0f + b2);
      thE = thI * p.g_te_c / (2.0f + R);
    } else if (p.el_model == 3) {  // R_high with the old single-temperature split
      float b2 = o.beta * o.beta;
      float tite = (p.g_rhigh * b2 + 1.0f) / (1.0f + b2);
      thE = thI * (kSynchMp / kSynchMe) / (1.0f + tite);
    } else thE = thI * (kSynchMp / kSynchMe) / (1.0f + p.ti_te);
    if (thE < p.the_min || sinB <= 0.0f) return;
    float ne = o.rho * (1.0f + spot_density_f(p, rf, phif + p.phi, muf)) * (p.g_rho_unit / (kSynchMp + kSynchMe)), Bg = o.absb * p.g_b_unit;
    float nuB = (kSynchE / (2.0f * M_PI_F * kSynchMe * kSynchC)) * Bg, nu_em = p.nu_obs / g;
    float j = synch_j_f(p.emis, ne, thE, nuB, sinB, nu_em);
    if (!(j > 0.0f)) return;
    float xp = (kSynchH / (kSynchMe * kSynchC * kSynchC)) * nu_em / thE;
    float nus = nu_em * 1e-10f;
    float Bn = (2.0f * kSynchH * 1e30f / (kSynchC * kSynchC)) * nus * nus * nus / expm1_f(xp);
    float alpha = xp > 80.0f ? 0.0f : (j / Bn);
    float Sig = r * r + a * a * mu * mu;
    float ds = E * Sig * dM * p.mcm;
    float dtau = alpha * ds, frac = dtau > 1e-6f ? -expm1_f(-dtau) / dtau : 1.0f;
    Irad += trans * g * g * g * j * ds * frac;
    trans *= exp(-dtau);
  }

  // photon energy in the frame of gas falling freely from infinity (u_t = -1, u_phi = u_theta = 0), E = -k.u; shared by E1 and E2 (photon: k_t = -1, k_phi = L, k_r = -+sqrt(R)/Delta from the sign of y1)
  float infall_E(float r, float mu, float y1) const {
    const float a = p.a, a2 = a * a, s2 = fmax(1.0f - mu * mu, 0.0f), Sig = r * r + a2 * mu * mu, Delta = r * r - 2.0f * r + a2;
    const float rr = r * r + a2, A = rr * rr - a2 * Delta * s2;
    const float ut = A / (Sig * Delta), uph = 2.0f * a * r / (Sig * Delta), ur = -sqrt(2.0f * r * rr) / Sig;
    const float Rr = (rr - a * L) * (rr - a * L) - Delta * ((L - a) * (L - a) + Qc);
    const float kr = (y1 > 0.0f ? -1.0f : 1.0f) * sqrt(fmax(Rr, 0.0f)) / Delta;
    return ut - kr * ur - L * uph;
  }
  // E2 dual-cone jet walls (Papoutsis et al. 2023): j = r^-alpha [G(theta - theta_c) + G(theta - (pi - theta_c))], G(x) = exp(-(x/w)^2), free fall, I += g^3 j ds
  void add_cones(float r, float mu, float dM, float y1) {
    const float a = p.a, Delta = r * r - 2.0f * r + a * a;
    if (!(Delta > 0.0f) || r > p.c_rout) return;
    const float th = acos(fmin(1.0f, fmax(-1.0f, mu))), w = p.c_w, tc = p.c_th;
    const float x1 = (th - tc) / w, x2 = (th - (3.14159265f - tc)) / w;
    const float G = exp(-x1 * x1) + exp(-x2 * x2);
    if (G < 1e-12f) return;
    const float E = infall_E(r, mu, y1);
    if (!(E > 1e-12f) || !isfinite(E)) return;
    const float j = pow(r, -p.c_alpha) * G, g = eobs * dop / E;
    const float Sig = r * r + a * a * mu * mu, ds = E * Sig * dM;
    Irad += g * g * g * j * ds;
  }
  // E1 spherical inflow (Narayan, Johnson & Gammie 2019): bolometric, optically thin, I += g^4 j ds
  void add_sph(float r, float mu, float dM, float y1) {
    if (r < p.s_rin || r > p.s_rout) return;
    const float a = p.a, a2 = a * a, Sig = r * r + a2 * mu * mu, Delta = r * r - 2.0f * r + a2;
    if (!(Delta > 0.0f)) return;
    float E;
    if (p.s_flow == 0) {
      E = infall_E(r, mu, y1);
    } else {
      const float mgtt = 1.0f - 2.0f * r / Sig;
      if (!(mgtt > 1e-6f)) return;
      E = 1.0f / sqrt(mgtt);
    }
    if (!(E > 1e-12f) || !isfinite(E)) return;
    const float j = p.s_nar ? 1.0f / (157.91367f * r * r * r * r * sqrt(fmax(1.0f - 2.0f / r, 1e-30f))) : pow(r, -p.s_alpha) * (1.0f / 157.91367f);  // 16 pi^2 = 157.91367
    const float g = eobs * dop / E;
    const float ds = E * Sig * dM;  // proper length in the gas frame (affine dlambda = Sigma dMino, nu_gas = E)
    Irad += g * g * g * g * j * ds;
  }

  // gridless debris: sum of the Gaussian kernels of the particles listed in the sample's cell, each with its own 4-velocity (port of eval_debris_gridless, render.cu)
  float eval_debris_gridless(float r, float mu, float ph_world, float dM, float y1, float y3) {
    const float a = p.a, Lp = L;
    const float u_r = (log(r) - p.d_l0) / p.d_dl;
    const float u_m = (mu + p.d_mumax) / (2.0f * p.d_mumax);
    if (u_r < 0.0f || u_r >= 1.0f || u_m < 0.0f || u_m >= 1.0f) return 0.0f;
    float ph = ph_world * 0.15915494f; ph -= floor(ph);
    const int ib = min(p.d_nr - 1, max(0, int(u_r * float(p.d_nr))));
    const int jb = min(p.d_nth - 1, max(0, int(u_m * float(p.d_nth))));
    const int kb = min(p.d_nph - 1, max(0, int(ph * float(p.d_nph))));
    const int cid = (kb * p.d_nth + jb) * p.d_nr + ib;
    const int s_idx = cell_start[cid], e_idx = cell_end[cid];
    if (s_idx >= e_idx) return 0.0f;
    const float s2 = fmax(1e-12f, 1.0f - mu * mu), sin_th = sqrt(s2), Delta = r * r - 2.0f * r + a * a;
    if (!(Delta > 0.0f)) return 0.0f;
    const float sp = sin(ph_world), cp = cos(ph_world);
    const float rx = r * sin_th * cp, ry = r * sin_th * sp, rz = r * mu;
    const float Rr = (r * r + a * a - a * Lp) * (r * r + a * a - a * Lp) - Delta * ((Lp - a) * (Lp - a) + Qc);
    const float Mm = (1.0f - mu * mu) * (Qc + a * a * mu * mu) - Lp * Lp * mu * mu;
    const float krr = (y1 > 0.0f ? -1.0f : 1.0f) * sqrt(fmax(Rr, 0.0f)) / Delta;
    const float kth = (y3 >= 0.0f ? 1.0f : -1.0f) * sqrt(fmax(Mm, 0.0f) / s2);
    const float Sig = r * r + a * a * mu * mu, rr = r * r + a * a, Aa = rr * rr - a * a * Delta * s2;
    const float gtt = -Aa / (Sig * Delta), gtp = -2.0f * a * r / (Sig * Delta), gpp = (Delta - a * a * s2) / (Sig * Delta * s2), grr = Delta / Sig, gthth = 1.0f / Sig;
    const float kt = -1.0f, kp = Lp;
    float acc = 0.0f;
    for (int idx = s_idx; idx < e_idx; ++idx) {
      const int pid = cell_indices[idx];
      const float4 pos = part_pos[pid];
      const float dx = rx - pos.x, dy = ry - pos.y, dz = rz - pos.z;
      const float arg = (dx * dx + dy * dy + dz * dz) * pos.w;
      if (arg >= 4.5f) continue;
      const float4 u = part_vel[pid];
      const float E = -(gtt * kt * u.x + gtp * (kt * u.w + kp * u.x) + gpp * kp * u.w + grr * krr * u.y + gthth * kth * u.z);
      if (!(E > 1e-6f) || !isfinite(E)) continue;
      const float norm = pos.w * sqrt(pos.w) * 0.17958712f;
      const float n_dens = norm * exp(-arg);
      const float g = eobs * dop / E, j = p.d_gain * n_dens, ds = E * Sig * dM;
      acc += g * g * g * j * ds;
    }
    return acc;
  }

  // Level A, debris: density and mean covariant 4-velocity (u_t, u_r, u_theta, u_phi) of the particle cloud at (r, mu, phi) from the grid textures; optically thin, I += g^3 j ds
  void add_debris(float rf, float muf, float phif, float dM, float y1, float y3) {
    if (!p.has_debris || p.d_nr <= 1 || p.d_nth <= 1 || p.d_nph <= 0) return;
    const float r = rf, mu = muf, a = p.a, Lp = L;
    if (p.d_gridless) {
      const float acc = eval_debris_gridless(r, mu, phif + p.phi, dM, y1, y3);
      if (acc > 0.0f) {
        if (mdl() == 0 && p.d_overlay) I += trans * acc * p.exposure * float3(1.35f, 0.88f, 0.42f);
        else Irad += acc;
      }
      return;
    }
    const float fi = (log(r) - p.d_l0) / p.d_dl * float(p.d_nr - 1);
    const float fj = (mu + p.d_mumax) / (2.0f * p.d_mumax) * float(p.d_nth - 1);
    if (fi < 0.0f || fi > float(p.d_nr - 1) || fj < 0.0f || fj > float(p.d_nth - 1)) return;
    float ph = (phif + p.phi) * 0.15915494f; ph -= floor(ph);
    const float fk = ph * float(p.d_nph);
    const float sx = (fi + 0.5f) / float(p.d_nr), sy = (fj + 0.5f) / float(p.d_nth), sz = (fk + 0.5f) / float(p.d_nph);
    constexpr sampler dsmp(coord::normalized, s_address::clamp_to_edge, t_address::clamp_to_edge, r_address::repeat, filter::linear);
    const float4 A = d_tex0.sample(dsmp, float3(sx, sy, sz)), B = d_tex1.sample(dsmp, float3(sx, sy, sz));
    if (!(A.x > 1e-7f)) return;
    const float inv = 1.0f / A.x, ut = A.y * inv, ur = A.z * inv, uth = A.w * inv, uph = B.x * inv;
    const float s2 = fmax(1e-12f, 1.0f - mu * mu), Delta = r * r - 2.0f * r + a * a;
    if (!(Delta > 0.0f)) return;
    const float Rr = (r * r + a * a - a * Lp) * (r * r + a * a - a * Lp) - Delta * ((Lp - a) * (Lp - a) + Qc), Mm = (1.0f - mu * mu) * (Qc + a * a * mu * mu) - Lp * Lp * mu * mu;
    const float krr = (y1 > 0.0f ? -1.0f : 1.0f) * sqrt(fmax(Rr, 0.0f)) / Delta, kth = (y3 >= 0.0f ? 1.0f : -1.0f) * sqrt(fmax(Mm, 0.0f) / s2);
    const float Sig = r * r + a * a * mu * mu, rr = r * r + a * a, Aa = rr * rr - a * a * Delta * s2;
    const float gtt = -Aa / (Sig * Delta), gtp = -2.0f * a * r / (Sig * Delta), gpp = (Delta - a * a * s2) / (Sig * Delta * s2), grr = Delta / Sig, gthth = 1.0f / Sig;
    const float kt = -1.0f, kp = Lp;
    const float E = -(gtt * kt * ut + gtp * (kt * uph + kp * ut) + gpp * kp * uph + grr * krr * ur + gthth * kth * uth);
    if (!(E > 1e-6f) || !isfinite(E)) return;
    const float dl = p.d_dl / float(p.d_nr - 1), dmu = 2.0f * p.d_mumax / float(p.d_nth - 1), dph = 6.2831853f / float(p.d_nph);
    const float n = A.x / (r * r * r * dl * dmu * dph);
    const float g = eobs * dop / E, j = p.d_gain * n, ds = E * Sig * dM;
    Irad += g * g * g * j * ds;
  }

  // the volume thin disk with 3D filaments and dust lanes (port of VolAccT::add_filaments, render.cu)
  void add_filaments(float r, float mu, float phi, float dM) {
    if (r <= p.rin) return;
    const float rout = p.rout, es = p.edge_soft;
    float w = 1.0f;
    if (es > 0.0f) { const float t = fmin(1.0f, fmax(0.0f, (r - rout * (1.0f - es)) / (rout * 2.0f * es))); w = 1.0f - t * t * (3.0f - 2.0f * t); }
    else if (r >= rout) return;
    if (w <= 0.0f) return;
    const float phd = phi + p.phi, tem = slow ? p.disk_time - (T - tref) : p.disk_time;
    const float H = sigma(r) * r * disk_hmod_f(p, r, phd, tem), z = r * mu;
    float alpha = w * p.v_tau / (2.50662827f * H) * exp(-0.5f * z * z / (H * H));
    if (alpha < 1e-9f) return;
    const float layer = alpha;  // the smooth Gaussian layer, before any structure
    const float rs = sqrt(r), r32 = r * rs, r34 = rs * sqrt(rs), af = p.a;
    alpha *= turb_density_f(p, r, phd, mu, sigma(r), 1.0f / (r32 + af), tem) * disk_struct_f(p, r, phd, tem);
    const float den_ut = r32 - 3.0f * rs + 2.0f * af;
    if (!(den_ut > 0.0f)) return;
    const float ut = (r32 + af) / (r34 * sqrt(den_ut));
    const float e_emit = fabs(ut * (1.0f - L / (r32 + af)));
    if (!(e_emit > 1e-6f) || !isfinite(e_emit)) return;
    const float Sig = r * r + af * af * mu * mu;
    // the filament noise is by far the most expensive part of a sample: skip it where the sample cannot matter (bound of the share of the pixel it can change)
    const float df = p.disk_filaments;
    if (trans * (alpha * (0.12f + df * 3.2f * 1.2f * 1.2f) + df * 2.1f * layer) * e_emit * Sig * dM < kFilMinDepth) return;
    float T_fil = 1.0f, alpha_dust = 0.0f;
    disk_filaments_eval(p, r, rout, phd, tem, r32, af, mu, z, H, w, alpha, T_fil, alpha_dust);
    const float dtau_hot = alpha * e_emit * Sig * dM, dtau = dtau_hot + alpha_dust * e_emit * Sig * dM;
    float g = eobs * dop / e_emit;
    if (p.beaming != 1.0f) g = pow(g, p.beaming);
    const float Tprof = p.nt ? nt_temp_f(p, nt_tab, r) : disk_temp_f(r, p.rin, p.fnorm);
    const float Tobs = g * p.tpeak * Tprof * T_fil * spot_factor_f(p, r, phd, mu, tem);
    const float3 c = lut_lookup(lut, Tobs);
    const float wgt = trans * (-expm1_f(-dtau)) * (dtau > 1e-12f ? dtau_hot / dtau : 1.0f) * p.exposure;
    I += wgt * c;
    trans *= exp(-dtau);
    if (T_half < 0.0f && trans < 0.5f) T_half = T;
  }

  void add(float r, float mu, float phi, float dM, float y1 = 0.0f, float y3 = 0.0f) {
    if (mdl() == 2) { add_grmhd(r, mu, phi, dM, y1, y3); return; }
    if (mdl() == 4) { add_sph(r, mu, dM, y1); return; }
    if (mdl() == 6) { add_debris(r, mu, phi, dM, y1, y3); return; }
    if (mdl() == 5) { add_cones(r, mu, dM, y1); return; }
    if (mdl() == 1 || mdl() == 3) { add_torus(r, mu, dM); return; }
    if (kFil) {
      add_filaments(r, mu, phi, dM);
      if (p.d_overlay && p.d_gridless) add_debris(r, mu, phi, dM, y1, y3);
      return;
    }
    if (r <= p.rin) return;
    float rout = p.rout, es = p.edge_soft;
    float w = 1.0f;
    if (es > 0.0f) {
      float t = fmin(1.0f, fmax(0.0f, (r - rout * (1.0f - es)) / (rout * 2.0f * es)));
      w = 1.0f - t * t * (3.0f - 2.0f * t);
    } else if (r >= rout) return;
    if (w <= 0.0f) return;
    float H = sigma(r) * r * disk_hmod_f(p, r, phi + p.phi, slow ? (p.disk_time - (T - tref)) : p.disk_time), z = r * mu;
    float alpha = w * p.v_tau / (2.50662827f * H) * exp(-0.5f * z * z / (H * H));
    if (alpha < 1e-9f) return;
    float rs = sqrt(r), r32 = r * rs, r34 = rs * sqrt(rs), af = p.a;
    float phd = phi + p.phi;
    float tem = slow ? (p.disk_time - (T - tref)) : p.disk_time;
    float tdf = turb_density_f(p, r, phd, mu, sigma(r), 1.0f / (r32 + af), tem);
    alpha *= tdf * disk_struct_f(p, r, phd, tem);
    float ut = (r32 + af) / (r34 * sqrt(r32 - 3.0f * rs + 2.0f * af));
    float e_emit = fabs(ut * (1.0f - L / (r32 + af)));
    float Sig = r * r + af * af * mu * mu;
    float dtau = alpha * e_emit * Sig * dM;
    float g = eobs * dop / e_emit;
    if (p.beaming != 1.0f) g = pow(g, p.beaming);
    float Tprof = p.nt ? nt_temp_f(p, nt_tab, r) : disk_temp_f(r, p.rin, p.fnorm);
    float Tobs = g * p.tpeak * Tprof * spot_factor_f(p, r, phd, mu, tem);
    float3 c = lut_lookup(lut, Tobs);
    float wgt = trans * (-expm1_f(-dtau)) * p.exposure;
    I += wgt * c;
    trans *= exp(-dtau);
    if (T_half < 0.0f && trans < 0.5f) T_half = T;
  }
};

// ------------------------------------------------------------------ Generic tracer
template <typename S, typename F, typename Vol, int M>
inline void trace_kerr(constant MetalKP& p, df64 nr_d, df64 nth_d, df64 nph_d,
                       float disk_rin, float disk_rout, float rtol, float atol, float atol_phi,
                       thread MetalTrace& out, int skip, thread Vol* vol) {
  df64 a_d = df_make(p.a_df), r0_d = df_make(p.dist_df);
  df64 s0_d = df_make(p.theta_sin_df), mu0_d = df_make(p.theta_cos_df);
  df64 q2_d = df_make(p.q2_df), lam_d = df_make(p.lam_df);
  InitDF in = init_from_zamo_df<M>(a_d, r0_d, s0_d, mu0_d, nr_d, nth_d, nph_d, q2_d, lam_d);
  float l_min = p.l_min;
  if (fabs(to_f(in.L)) < l_min) {
    float sgn = (to_f(in.L) == 0.0f) ? 1.0f : to_f(in.L);
    in.L = df_make(copysign(l_min, sgn));
  }
  df64 a2_d = df_mul(a_d, a_d);
  df64 Lma_d = df_sub(in.L, a_d);
  df64 K_d = df_add(df_mul(Lma_d, Lma_d), in.Q);
  df64 aL_d = df_mul(a_d, in.L);

  Cn<S, M> cS{t_from_df<S>(a_d), t_from_df<S>(a2_d), t_from_df<S>(in.L), t_from_df<S>(in.Q), t_from_df<S>(K_d), t_from_df<S>(aL_d), t_from_df<S>(q2_d), t_from_df<S>(lam_d)};
  Cn<F, M> c{t_from_df<F>(a_d), t_from_df<F>(a2_d), t_from_df<F>(in.L), t_from_df<F>(in.Q), t_from_df<F>(K_d), t_from_df<F>(aL_d), t_from_df<F>(q2_d), t_from_df<F>(lam_d)};

  out = MetalTrace{2, 0, 0, 0, 0.0f, 0.0f, 0.0f, 0.0f, to_f(in.L), to_f(in.Q), 0.0f};
  int skipped = 0;
  if (Vol::kActive) vol->begin(to_f(in.L), to_f(in.Q));

  float a_f = to_f(a_d), r0_f = to_f(r0_d);
  // capture radius (KN: horizon + 1e-3, naked singularity: 0.05, SdS: black-hole horizon + 1e-3) and escape radius (SdS: 0.9999 r_c) come from the host
  S r_cap = t_from<S>(p.r_cap_h), rfar = t_from<S>(p.r_far_eff);
  // a camera inside the black-hole horizon, or beyond the cosmological one, has no static frame: the ray is absorbed instead of integrating NaNs
  if (M != 2 && p.r_cap_h > 0.06f && r0_f <= p.r_cap_h) { out.fate = 1; return; }
  if (M == 2 && (r0_f <= p.r_cap_h || r0_f >= p.r_far_eff)) { out.fate = 1; return; }
  const bool legacy = p.legacy != 0;
  // Directions that cannot be traced back to infinity with E = 1: E_loc < 0 (camera in the ergoregion looking against the frame dragging) or E_loc -> inf
  // at the boundary of that set, where R = A^2 - Delta K cancels catastrophically and the step control never converges (v2.7 / v4.0 fix).
  if (!legacy && !(to_f(in.E_loc) > 0.0f && to_f(in.E_loc) < (sizeof(F) == 4 ? 1e3f : 1e6f))) { out.fate = 1; return; }
  const bool tail_on = !legacy && !Vol::kActive && M != 2 && p.r_tail > 0.0f;  // SdS rays end at 0.9999 r_c
  const S rtail_s = t_from<S>(fmax(p.r_tail, 10.0f * disk_rout));
  int nan_rej = 0;
  df64 del0 = delta_df<M>(r0_d, a_d, q2_d, lam_d);  // dr/dtau = -Delta p_r with the Lambda term (v4.1 fix)
  S y[6] = {
    t_from_df<S>(r0_d),
    t_from_df<S>(df_neg(df_mul(del0, in.pr))),
    t_from_df<S>(mu0_d),
    t_from_df<S>(df_mul(s0_d, in.ptheta)),
    t_from<S>(0.0f),
    t_from_df<S>(df_mul(s0_d, s0_d))
  };
  S h = t_from<S>(0.02f / r0_f);
  F at = t_from<F>(atol), rt = t_from<F>(rtol), atp = t_from<F>(atol_phi);
  bool disk_on = disk_rout > 0.0f;

  for (int step = 0; step < p.max_steps; ++step) {
    if (to_f(y[5]) < 0.2f) {
      float curv = fabs(to_f(t_add(t_mul(t_from<S>(2.0f), Mf(y[2], y[5], cS)), t_mul(y[2], dMf(y[2], cS)))));
      float hlim = 0.5f * sqrt(fmax(to_f(y[5]), 1e-30f) / fmax(curv, 1e-12f));
      if (hlim < to_f(h)) h = t_from<S>(hlim);
    }
    if (Vol::kActive) {
      float sg = vol->sigma(to_f(y[0])), am = fabs(fabs(to_f(y[2])) - vol->mu_s());  // distance to the emitting surface |mu| = mu_s (0 = equatorial layer)
      float allow = fmax(0.6f * sg, 0.5f * (am - 4.0f * sg)), rate = fabs(to_f(y[3]));
      float hcap = sqrt(2.0f * allow / (fabs(0.5f * to_f(dMf(y[2], cS))) + 1e-12f));
      if (rate > 0.0f) hcap = fmin(hcap, allow / rate);
      hcap = fmin(hcap, vol->cap(to_f(y[0])));
      if (hcap < to_f(h)) h = t_from<S>(hcap);
    }
    // SdS: an outgoing step must not jump over the cosmological horizon r_c (Delta = 0; beyond it r is timelike): each step covers at most half the remaining distance
    if (M == 2 && to_f(y[1]) > 0.0f) h = t_fmin(h, t_from<S>(0.5f * (p.r_c - to_f(y[0])) / to_f(y[1])));
    S yn[6];
    F k1[6], k7[6];
    F err = dp45_step<S, F, M>(c, y, h, yn, k1, k7, at, rt, atp);
    float err_f = to_f(err);
    if (!(err_f <= 1.0f)) {  // v2.7: a NaN/inf error is rejected (NaN > 1 is false); if it persists the ray ends absorbed
      if (!legacy && !isfinite(err_f) && ++nan_rej > 40) { out.fate = 1; return; }
      h = t_mul(h, t_from<S>(isfinite(err_f) || legacy ? step_factor_f(err_f) : 0.2f));
      continue;
    }
    ++out.steps;
    S yn1 = yn[1], yn3 = yn[3];
    if (to_f(yn[5]) < 0.5f) {
      yn[2] = t_copysign(t_sqrt(t_fmax(t_sub(t_from<S>(1.0f), yn[5]), t_from<S>(0.0f))), yn[2]);
    } else {
      yn[5] = t_sub(t_from<S>(1.0f), t_mul(yn[2], yn[2]));
    }
    if (legacy) {
      yn[1] = t_copysign(t_sqrt(t_fmax(Rf(yn[0], cS), t_from<S>(0.0f))), yn1);
      yn[3] = t_copysign(t_sqrt(t_fmax(Mf(yn[2], yn[5], cS), t_from<S>(0.0f))), yn3);
    } else {
      // Velocity reprojection only where it is well conditioned (v4.1, notes/physics/33 section 4): near a turning point sqrt(R) turns a position error into a
      // velocity error ~sqrt(R' dr) and a jump in Mino time. k7 = f(y_n), so R' = 2 k7[1], M' = 2 k7[3] cost nothing. Poles (sigma < 0.1): always project.
      const float tolr = to_f(at) + to_f(rt) * fabs(to_f(yn[0])), tolm = to_f(at) + to_f(rt) * fabs(to_f(yn[2]));
      const float v1 = to_f(yn1), v3 = to_f(yn3);
      if (v1 * v1 >= 200.0f * fabs(to_f(k7[1])) * tolr) yn[1] = t_copysign(t_sqrt(t_fmax(Rf(yn[0], cS), t_from<S>(0.0f))), yn1);
      if (v3 * v3 >= 200.0f * fabs(to_f(k7[3])) * tolm || to_f(yn[5]) < 0.1f) yn[3] = t_copysign(t_sqrt(t_fmax(Mf(yn[2], yn[5], cS), t_from<S>(0.0f))), yn3);
    }

    if (!Vol::kActive && disk_on && !out.disk_hit && ((to_f(y[2]) > 0.0f) != (to_f(yn[2]) > 0.0f))) {
      S lo = t_from<S>(0.0f), hi = t_from<S>(1.0f);
      bool pos0 = to_f(y[2]) > 0.0f;
      int iters = (sizeof(S) > 4) ? 50 : 28;
      S y2 = y[2], yn2 = yn[2], k12 = t_from<S>(to_f(k1[2])), k72 = t_from<S>(to_f(k7[2]));
      S hk12 = t_mul(h, k12), hk72 = t_mul(h, k72);
      for (int it = 0; it < iters; ++it) {
        S m = t_mul(t_from<S>(0.5f), t_add(lo, hi));
        S s = m, s2 = t_mul(s, s), s3 = t_mul(s2, s);
        S h00 = t_add(t_sub(t_mul(t_from<S>(2.0f), s3), t_mul(t_from<S>(3.0f), s2)), t_from<S>(1.0f));
        S h10 = t_add(t_sub(s3, t_mul(t_from<S>(2.0f), s2)), s);
        S h01 = t_add(t_mul(t_from<S>(-2.0f), s3), t_mul(t_from<S>(3.0f), s2));
        S h11 = t_sub(s3, s2);
        S v = t_add(t_add(t_mul(h00, y2), t_mul(h10, hk12)), t_add(t_mul(h01, yn2), t_mul(h11, hk72)));
        if ((to_f(v) > 0.0f) == pos0) lo = m; else hi = m;
      }
      S s = t_mul(t_from<S>(0.5f), t_add(lo, hi)), s2 = t_mul(s, s), s3 = t_mul(s2, s);
      S h00 = t_add(t_sub(t_mul(t_from<S>(2.0f), s3), t_mul(t_from<S>(3.0f), s2)), t_from<S>(1.0f));
      S h10 = t_add(t_sub(s3, t_mul(t_from<S>(2.0f), s2)), s);
      S h01 = t_add(t_mul(t_from<S>(-2.0f), s3), t_mul(t_from<S>(3.0f), s2));
      S h11 = t_sub(s3, s2);
      float rc = to_f(t_add(t_add(t_mul(h00, y[0]), t_mul(h10, t_mul(h, t_from<S>(to_f(k1[0]))))),
                            t_add(t_mul(h01, yn[0]), t_mul(h11, t_mul(h, t_from<S>(to_f(k7[0])))))));
      float pc = to_f(t_add(t_add(t_mul(h00, y[4]), t_mul(h10, t_mul(h, t_from<S>(to_f(k1[4]))))),
                            t_add(t_mul(h01, yn[4]), t_mul(h11, t_mul(h, t_from<S>(to_f(k7[4])))))));
      if (rc > disk_rin && rc < disk_rout && skipped++ >= skip) {
        out.disk_hit = 1; out.disk_r = rc; out.disk_phi = pc; out.vr = to_f(yn[1]); out.fate = 1;
        return;
      }
    }

    if (Vol::kActive) {
      float hf = to_f(h);
      auto hm = [&](int i, float s) {
        float s2 = s * s, s3 = s2 * s;
        return (2.0f * s3 - 3.0f * s2 + 1.0f) * to_f(y[i]) + (s3 - 2.0f * s2 + s) * hf * to_f(k1[i]) + (-2.0f * s3 + 3.0f * s2) * to_f(yn[i]) + (s3 - s2) * hf * to_f(k7[i]);
      };
      float lim = 4.0f * vol->sigma(to_f(y[0]));
      float mmid = hm(2, 0.5f);
      float af = p.a, a2f = af * af, Lf = to_f(in.L), aLf = af * Lf;
      auto tdot = [&](float r, float sg) {
        float A = r * r + a2f;
        return A * (A - aLf) / (r * r - 2.0f * r + a2f) + af * (Lf - af * sg);
      };
      const float ms = vol->mu_s();
      bool relevant = fmin(fmin(fabs(fabs(to_f(y[2])) - ms), fabs(fabs(to_f(yn[2])) - ms)), fabs(fabs(mmid) - ms)) < lim || ((to_f(y[2]) > 0.0f) != (to_f(yn[2]) > 0.0f)) || ((fabs(to_f(y[2])) > ms) != (fabs(to_f(yn[2])) > ms));
      if (relevant) {
        int K = vol->nsub;
        float dh = hf / float(K);
        for (int q = 0; q < K; ++q) {
          float s = (float(q) + 0.5f) / float(K);
          float rr = hm(0, s);
          if (vol->slow) {
            float f = tdot(rr, hm(5, s));
            vol->T += 0.5f * f * dh;
            vol->add(rr, hm(2, s), hm(4, s), dh, hm(1, s), hm(3, s));
            vol->T += 0.5f * f * dh;
          } else {
            vol->add(rr, hm(2, s), hm(4, s), dh, hm(1, s), hm(3, s));
          }
        }
        if (vol->opaque()) { out.fate = 1; return; }
      } else if (vol->slow) {
        float f0 = tdot(to_f(y[0]), to_f(y[5])), f1 = tdot(to_f(yn[0]), to_f(yn[5])), fm = tdot(hm(0, 0.5f), hm(5, 0.5f));
        vol->T += hf * (f0 + 4.0f * fm + f1) * (1.0f / 6.0f);
      }
    }

    if (M == 2 && to_f(yn[0]) > p.r_far_eff && to_f(yn[1]) > 0.0f && to_f(y[0]) <= p.r_far_eff) {
      // the sky direction is the position at r = 0.9999 r_c: take the crossing on the cubic Hermite of the step, not the first state beyond it (found with O3, notes 33 s.3)
      const float hf = to_f(h);
      auto hm = [&](int i, float s) {
        const float s2 = s * s, s3 = s2 * s;
        return (2.0f * s3 - 3.0f * s2 + 1.0f) * to_f(y[i]) + (s3 - 2.0f * s2 + s) * hf * to_f(k1[i]) + (-2.0f * s3 + 3.0f * s2) * to_f(yn[i]) + (s3 - s2) * hf * to_f(k7[i]);
      };
      float lo = 0.0f, hi = 1.0f;
      for (int it = 0; it < 28; ++it) { const float m = 0.5f * (lo + hi); (hm(0, m) < p.r_far_eff ? lo : hi) = m; }
      const float sx = 0.5f * (lo + hi);
      out.fate = 0;
      out.mu_end = fmin(1.0f, fmax(-1.0f, hm(2, sx)));
      out.phi_end = hm(4, sx);
      return;
    }
    const S r_prev = y[0];
    for (int i = 0; i < 6; ++i) y[i] = yn[i];
    if (t_lt(y[0], r_cap)) { out.fate = 1; return; }
    if (tail_on && t_gt(y[0], rtail_s) && to_f(y[1]) > 0.0f) {  // O1
      escape_tail<S, F, M>(cS, c, y, to_f(at), to_f(rt), to_f(atp));
      out.fate = 0;
      out.mu_end = fmin(1.0f, fmax(-1.0f, to_f(y[2])));
      out.phi_end = to_f(y[4]);
      return;
    }
    if (t_gt(y[0], rfar) && to_f(y[1]) > 0.0f) {
      out.fate = 0;
      out.mu_end = fmin(1.0f, fmax(-1.0f, to_f(y[2])));
      out.phi_end = to_f(y[4]);
      return;
    }
    h = t_mul(h, t_from<S>(step_factor_f(err_f)));
    // O2 (notes/physics/32): on the way out r(tau) runs into a pole at finite Mino time, the step that meets the tolerance shrinks like 1/r; keep h r instead of h.
    // Loose tolerances only (float: rejections 34 % -> 3 %); at tight ones the plain controller keeps up.
    if (!legacy && to_f(y[1]) > 0.0f && to_f(rt) >= 1e-6f) h = t_mul(h, t_from<S>(fmin(1.0f, to_f(r_prev) / to_f(y[0]))));
  }
  out.fate = 2;
}

template <bool KerrOnly> struct BoolC {};
// the metric tag is chosen once per ray; volume disks (layer, torus, GRMHD, ...) are Kerr only, so their kernels only carry the Kerr tracer
template <typename S, typename F, typename Vol>
inline void pick_metric(BoolC<true>, constant MetalKP& p, df64 nr, df64 nth, df64 nph, float rout, float atol, float ap, thread MetalTrace& tr, int skip, thread Vol* vol) {
  trace_kerr<S, F, Vol, 0>(p, nr, nth, nph, p.rin, rout, p.tol, atol, ap, tr, skip, vol);
}
template <typename S, typename F, typename Vol>
inline void pick_metric(BoolC<false>, constant MetalKP& p, df64 nr, df64 nth, df64 nph, float rout, float atol, float ap, thread MetalTrace& tr, int skip, thread Vol* vol) {
  if (p.lam != 0.0f) trace_kerr<S, F, Vol, 2>(p, nr, nth, nph, p.rin, rout, p.tol, atol, ap, tr, skip, vol);
  else if (p.q2 != 0.0f) trace_kerr<S, F, Vol, 1>(p, nr, nth, nph, p.rin, rout, p.tol, atol, ap, tr, skip, vol);
  else trace_kerr<S, F, Vol, 0>(p, nr, nth, nph, p.rin, rout, p.tol, atol, ap, tr, skip, vol);
}
template <typename Vol>
inline void dispatch_trace(int prec, constant MetalKP& p, df64 nr, df64 nth, df64 nph,
                           float rout, float atol, thread MetalTrace& tr, int skip, thread Vol* vol) {
  float ap = p.phi_atol > 0.0f ? p.phi_atol : atol;
  if (prec == 0) pick_metric<df64, df64, Vol>(BoolC<Vol::kActive>(), p, nr, nth, nph, rout, atol, ap, tr, skip, vol);
  else if (prec == 1) pick_metric<float, float, Vol>(BoolC<Vol::kActive>(), p, nr, nth, nph, rout, atol, ap, tr, skip, vol);
  else pick_metric<df64, float, Vol>(BoolC<Vol::kActive>(), p, nr, nth, nph, rout, atol, ap, tr, skip, vol);
}

inline float3 sample_sky_aniso(texture2d<float, access::sample> tex, float2 uv, float2 gx, float2 gy) {
  constexpr sampler trilin_smp(coord::normalized, s_address::repeat, t_address::clamp_to_edge, filter::linear, mip_filter::linear);
  const float2 dim = float2(float(tex.get_width()), float(tex.get_height()));
  const float2 dx = gx * dim, dy = gy * dim;
  const float a = dot(dx, dx), b = dot(dx, dy), c = dot(dy, dy);
  const float disc = sqrt(fmax(0.0f, (a - c) * (a - c) + 4.0f * b * b));
  const float lam1 = 0.5f * (a + c + disc);
  const float lam2 = fmax(0.0f, 0.5f * (a + c - disc));
  const float lmax = sqrt(lam1), lmin = sqrt(lam2);
  if (!(lmax > 1.0f)) {
    return tex.sample(trilin_smp, uv, level(0.0f)).xyz;
  }
  const float aniso = clamp(lmax / fmax(lmin, 1e-6f), 1.0f, 16.0f);
  const int taps = clamp(int(ceil(aniso)), 1, 16);
  const float lod = fmax(0.0f, log2(lmax / float(taps)));
  float2 v = float2(1.0f, 0.0f);
  if (fabs(b) > 1e-12f || fabs(a - lam1) > 1e-12f || fabs(c - lam1) > 1e-12f) {
    v = (a >= c) ? float2(lam1 - c, b) : float2(b, lam1 - a);
    const float vn = length(v);
    v = (vn > 1e-12f) ? (v / vn) : float2(1.0f, 0.0f);
  }
  const float2 dir_uv = v.x * gx + v.y * gy;
  float3 acc = float3(0.0f);
  for (int i = 0; i < taps; ++i) {
    const float t = (float(i) + 0.5f) / float(taps) - 0.5f;
    acc += tex.sample(trilin_smp, uv + t * dir_uv, level(lod)).xyz;
  }
  return acc / float(taps);
}

// ------------------------------------------------------------------ Kernel principal de render
kernel void kernel_trace(
    constant MetalKP& p [[buffer(0)]],
    device float4* accum [[buffer(1)]],
    device float4* alb [[buffer(2)]],
    device const float* lut [[buffer(3)]],
    device const float* nt_tab [[buffer(4)]],
    device atomic_uint* stats [[buffer(5)]],
    device const float* lp_tab [[buffer(6)]],
    device const float2* wh_lut [[buffer(7)]],
    texture2d<float, access::sample> sky [[texture(0)]],
    texture3d<float, access::sample> g_tex0 [[texture(1)]],
    texture3d<float, access::sample> g_tex1 [[texture(2)]],
    texture3d<float, access::sample> g_tex2 [[texture(3)]],
    texture2d<float, access::sample> g_theta_lut [[texture(4)]],
    texture2d<float, access::sample> sky2 [[texture(5)]],
    texture3d<float, access::sample> d_tex0 [[texture(6)]],
    texture3d<float, access::sample> d_tex1 [[texture(7)]],
    texture3d<float, access::sample> g_tex2_0 [[texture(8)]],
    texture3d<float, access::sample> g_tex2_1 [[texture(9)]],
    texture3d<float, access::sample> g_tex2_2 [[texture(10)]],
    device const int* active_quads [[buffer(8)]],
    device uint* adapt_aux [[buffer(9)]],
    device const float4* part_pos [[buffer(10)]],
    device const float4* part_vel [[buffer(11)]],
    device const int* cell_start [[buffer(12)]],
    device const int* cell_end [[buffer(13)]],
    device const int* cell_indices [[buffer(14)]],
    uint tid [[thread_index_in_threadgroup]],
    uint bidx [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint warp [[simdgroup_index_in_threadgroup]]) {
  uint lq = lane & 3u, lx = lq & 1u, ly = lq >> 1u, quad = lane >> 2u;
  uint tilesx = (uint(p.w) + 15u) / 16u;
  uint bx = bidx % tilesx, by = bidx / tilesx;
  int px = int(bx * 16u + (warp & 1u) * 8u + (quad & 3u) * 2u + lx);
  int py = int(by * 8u + (warp >> 1u) * 4u + (quad >> 2u) * 2u + ly);
  bool inside = px < p.w && py < p.h;
  if (p.n_active_quads > 0) {  // adaptive refinement: a threadgroup takes 32 listed quads, the 4 lanes of a SIMD quad stay on the same 2x2 pixels (the sky uses their differences)
    const uint slot = bidx * 32u + warp * 8u + quad, qxn = uint(p.w + 1) / 2u;
    const uint q = slot < uint(p.n_active_quads) ? uint(active_quads[slot]) : 0u;
    px = int((q % qxn) * 2u + lx);
    py = int((q / qxn) * 2u + ly);
    inside = slot < uint(p.n_active_quads) && px < p.w && py < p.h;
  }

  float jx = 0.0f, jy = 0.0f;
  if (p.sample_k > 0) {
    uint hq = hash3(uint(px >> 1), uint(py >> 1), p.seed);
    float kx = float(p.sample_k) * 0.7548776662466927f + float(hq & 0xFFFFu) / 65536.0f;
    float ky = float(p.sample_k) * 0.5698402909980532f + float(hq >> 16) / 65536.0f;
    jx = kx - floor(kx) - 0.5f;
    jy = ky - floor(ky) - 0.5f;
  }

  float3 col = float3(0.0f);
  float3 base = float3(0.0f);
  float trans = 1.0f;
  float u = 0.0f, v = 0.0f;
  bool sky_ok = false;
  int sky_id = 0;  // which sky the ray ends on (the wormhole has a 2nd one behind the throat)
  int steps = 0;
  uint aux = 0u;  // (fate << 28) | (disk hit << 27) | steps, for the adaptive quad mask

  if (inside) {
    float x = (2.0f * ((float(px) + 0.5f + jx) / float(p.w)) - 1.0f) * p.tan_half * p.aspect;
    float y = (1.0f - 2.0f * ((float(py) + 0.5f + jy) / float(p.h))) * p.tan_half;
    float rout = p.nodisk ? 0.0f : p.rout;
    float atol = p.tol * 0.1f;

    float3 nz;
    float dop;
    if (p.wormhole) {
      // static or radially moving observer at l_c: VIEWING direction v in the frame (e_l, e_theta, e_phi). l_c < 0 (the camera went through the throat): its radial axis points
      // away from the throat, so the radial velocity changes sign in the camera frame and the radial component of the viewing direction flips (the metric is symmetric under l -> -l)
      observer_to_zamo_f(camera_ray_f(p, x, y), float3(p.wh_lc < 0.0f ? -p.bx : p.bx, p.by, p.bz), nz, dop);
      const float3 vd = float3(p.wh_lc < 0.0f ? nz.x : -nz.x, -nz.y, -nz.z);
      const float vl = vd.x, vt = vd.y, vp = vd.z, vperp = sqrt(vt * vt + vp * vp);
      float psi; int sd;
      wh_trace(p, fmax(-1.0f, fmin(1.0f, vl)), fmin(1.0f, vperp), sd, psi, wh_lut);
      const float st = sin(p.theta), ct = cos(p.theta), sp = sin(p.phi), cp = cos(p.phi);
      const float3 P0 = float3(st * cp, st * sp, ct), th_hat = float3(ct * cp, ct * sp, -st), ph_hat = float3(-sp, cp, 0.0f);
      const float tx = vperp > 1e-12f ? vt / vperp : 1.0f, ty = vperp > 1e-12f ? vp / vperp : 0.0f;
      const float cps = cos(psi), sps = sin(psi);
      const float3 D = cps * P0 + sps * (tx * th_hat + ty * ph_hat);
      float uu = 0.5f - atan2(D.y, D.x) / (2.0f * M_PI_F);
      uu -= floor(uu);
      u = uu; v = acos(fmax(-1.0f, fmin(1.0f, D.z))) / M_PI_F; sky_id = sd < 0 ? 1 : 0; sky_ok = p.use_sky != 0; steps = 1; aux = 1u;
    } else {
    observer_to_zamo_f(camera_ray_f(p, x, y), float3(p.bx, p.by, p.bz), nz, dop);

    MetalTrace tr;
    bool soft = p.edge_soft > 0.0f || p.edge_noise > 0.0f;
    bool volmode = kModel >= 0;
    float rtrace = (soft && rout > 0.0f) ? rout * (1.0f + p.edge_noise) * (1.0f + p.edge_soft) : rout;

    if (volmode) {
      VolAcc vol(p, lut, nt_tab, g_tex0, g_tex1, g_tex2, g_theta_lut, g_tex2_0, g_tex2_1, g_tex2_2, d_tex0, d_tex1, dop);
      vol.part_pos = part_pos; vol.part_vel = part_vel; vol.cell_start = cell_start; vol.cell_end = cell_end; vol.cell_indices = cell_indices;
      dispatch_trace(kPrec, p, df_make(nz.x), df_make(nz.y), df_make(nz.z), rout, atol, tr, 0, &vol);
      base = vol.I;
      trans = vol.opaque() ? 0.0f : vol.trans;
      col = base;
      if (kModel >= 1 && !(kModel == 2 && p.grmhd_optical)) { const float trans_keep = trans; base = (kModel == 4 || kModel == 5 || kModel == 6) ? sph_rgb_f(p, vol.Irad, kModel == 5) : radio_rgb_f(p, vol.Irad); col = base; trans = (kModel == 6) ? trans_keep : 0.0f; }  // debris: optically thin, lensed sky shows through; radio / spherical: false colour, no sky
    } else {
      NoVol nv;
      dispatch_trace(kPrec, p, df_make(nz.x), df_make(nz.y), df_make(nz.z), rtrace, atol, tr, 0, &nv);
    }
    steps = tr.steps;

    for (int layer = 0; !volmode && tr.disk_hit; ++layer) {
      float r = tr.disk_r;
      float wgt = 1.0f;
      if (soft) {
        float phe = tr.disk_phi + p.phi;
        float ne = 0.6f * vnoise_f(3.0f * cos(phe), 3.0f * sin(phe), 1.7f) + 0.4f * vnoise_f(8.0f * cos(phe), 8.0f * sin(phe), 5.3f);
        float re = rout * (1.0f + p.edge_noise * (2.0f * ne - 1.0f));
        wgt = p.edge_soft > 0.0f ? (1.0f - ss_f(re * (1.0f - p.edge_soft), re * (1.0f + p.edge_soft), r)) : (r < re ? 1.0f : 0.0f);
      }
      // SdS and a naked singularity have no Novikov-Thorne disk and no frequency shift in this model (g = 1); Kerr-Newman uses its own circular orbits
      const bool no_g = p.lam > 0.0f || (p.q2 > 0.0f && p.a * p.a + p.q2 >= 1.0f);
      float g = (p.noshift || no_g) ? 1.0f : p.nodoppler ? redshift_f(p.a, r, 0.0f, p.dist, p.theta, p.q2) : redshift_f(p.a, r, tr.L, p.dist, p.theta, p.q2) * dop;
      if (p.beaming != 1.0f) g = pow(g, p.beaming);
      float Tprof = p.uniform_disk ? 1.0f : p.nt ? nt_temp_f(p, nt_tab, r) : disk_temp_f(r, p.rin, p.fnorm);
      float T_obs = g * p.tpeak * Tprof;
      float lr = log(r);
      const float sfac = (p.arm_amp > 0.0f || p.ring_amp > 0.0f) ? disk_struct_f(p, r, tr.disk_phi + p.phi, p.disk_time) : 1.0f;
      float k = p.exposure * thin_pattern_f(p, tr.disk_phi + p.phi - 2.2f * log(r / p.rin), lr, r);
      if (p.smooth_disk) k = p.exposure * 0.85f;  // v4.0: no surface pattern (0.85 = mean of the pattern)
      k *= sfac;
      if (p.limb) k *= limb_eddington_f(emitter_mu_f(p.a, r, tr.L, tr.Q));
      float3 c = lut_lookup(lut, T_obs);
      if (p.lp_n > 0) {  // E4 X-ray lamppost: bolometric reflected intensity I_obs = g^4 eps_E(r), false colour, no surface pattern
        if (p.lp_plunge && r < p.lp_risco && !p.noshift && !p.nodoppler) g = redshift_plunge_f(p, r, tr.L, tr.Q, tr.vr) * dop;  // gas inside the ISCO falls in
        k = 1.0f;
        c = xray_rgb_f((2.0f + p.lp_gamma) * log10(fmax(g, 1e-30f)) + lp_log10e_f(p, lp_tab, r) + p.lp_lscale, p.lp_lo, p.lp_hi);
      }
      if (!soft) { col = k * c; break; }
      base += trans * wgt * k * c;
      trans *= (1.0f - wgt);
      if (trans < 1e-3f || layer >= 2) { trans = 0.0f; break; }
      NoVol nv;
      dispatch_trace(kPrec, p, df_make(nz.x), df_make(nz.y), df_make(nz.z), rtrace, atol, tr, layer + 1, &nv);
      steps += tr.steps;
    }
    if (soft && !volmode) col = base;
    aux = (uint(tr.fate & 3) << 28) | (uint(tr.disk_hit != 0) << 27) | uint(min(steps, 0xFFFFFF));
    if (!tr.disk_hit && trans > 0.0f && tr.fate == 0 && p.use_sky) {
      float ph = tr.phi_end + p.phi;
      float uu = 0.5f - ph / (2.0f * M_PI_F);
      uu -= floor(uu);
      u = uu;
      v = acos(tr.mu_end) / M_PI_F;
      sky_ok = true;
    }
    }  // end of the Kerr-family branch (the wormhole has its own tracer above)
  }

  simdgroup_barrier(mem_flags::mem_none);
  if (p.use_sky) {
    float uH = simd_shuffle_xor(u, 1), vH = simd_shuffle_xor(v, 1);
    float uV = simd_shuffle_xor(u, 2), vV = simd_shuffle_xor(v, 2);
    int sH = simd_shuffle_xor(sky_id, 1), sV = simd_shuffle_xor(sky_id, 2);
    int okH = simd_shuffle_xor(int(sky_ok), 1) && sH == sky_id, okV = simd_shuffle_xor(int(sky_ok), 2) && sV == sky_id;  // neighbour from another sky: no gradient
    if (sky_ok) {
      float sx = lx ? -1.0f : 1.0f, sy = ly ? -1.0f : 1.0f;
      auto wrap = [](float d) { return d - rint(d); };
      float2 gx = okH ? float2(sx * wrap(uH - u), sx * (vH - v)) : float2(0.0f);
      float2 gy = okV ? float2(sy * wrap(uV - u), sy * (vV - v)) : float2(0.0f);
      constexpr sampler sky_smp(coord::normalized, s_address::repeat, t_address::clamp_to_edge, filter::linear, mip_filter::linear, max_anisotropy(16));
      constexpr sampler raw_smp(coord::normalized, s_address::repeat, t_address::clamp_to_edge, filter::linear, mip_filter::nearest);
      const bool use2 = sky_id == 1 && p.has_sky2;
      float3 s;
      if (p.sky_raw) {
        s = use2 ? sky2.sample(raw_smp, float2(u, v), level(0.0f)).xyz : sky.sample(raw_smp, float2(u, v), level(0.0f)).xyz;
      } else if (p.sky_hw_aniso) {
        s = use2 ? sky2.sample(sky_smp, float2(u, v), gradient2d(gx, gy)).xyz : sky.sample(sky_smp, float2(u, v), gradient2d(gx, gy)).xyz;
      } else {
        s = use2 ? sample_sky_aniso(sky2, float2(u, v), gx, gy) : sample_sky_aniso(sky, float2(u, v), gx, gy);
      }
      col = (trans == 1.0f && base.x == 0.0f && base.y == 0.0f && base.z == 0.0f) ? (p.sky_exposure * s) : (base + trans * p.sky_exposure * s);
    }
  }

  if (p.has_stats) {
    int wm = simd_max(steps);
    int ws = simd_sum(steps);
    if (lane == 0u) {
      atomic_fetch_add_explicit(&stats[0], uint(ws), memory_order_relaxed);
      atomic_fetch_add_explicit(&stats[1], uint(wm) * 32u, memory_order_relaxed);
      atomic_fetch_max_explicit(&stats[2], uint(wm), memory_order_relaxed);
    }
  }

  if (!inside) return;
  if (p.write_aux) adapt_aux[uint(py) * uint(p.w) + uint(px)] = aux;
  float L = 0.2126f * col.x + 0.7152f * col.y + 0.0722f * col.z;
  if (p.clamp_lum > 0.0f && L > p.clamp_lum) {
    float s = p.clamp_lum / L;
    col *= s;
    L = p.clamp_lum;
  }
  uint idx = uint(py) * uint(p.w) + uint(px);
  if (p.has_alb) {
    float m = fmax(col.x, fmax(col.y, col.z));
    float k = m > 1e-6f ? (1.0f / m) : 0.0f;
    float4 al = alb[idx];
    al.xyz += col * k;
    alb[idx] = al;
  }
  if (p.ldr) {
    float t = 1.0f / (1.0f + L);
    col *= t;
  }
  float4 acc = accum[idx];
  acc.xyz += col;
  accum[idx] = acc;
}

// Adaptive sampling, port of k_adaptive_quad_mask (render.cu): after the base samples, a 2x2 quad gets the remaining samples when its neighbourhood (the quad and
// one pixel around it) has contrast above the tolerance, rays with different fates / disk hits, or a jump in step count; otherwise its sum is scaled to the full count.
kernel void k_adaptive_mask(device float4* accum [[buffer(0)]], device float4* alb [[buffer(1)]], device const uint* adapt_aux [[buffer(2)]],
                            constant MetalAdapt& a [[buffer(3)]], device int* active_quads [[buffer(4)]], device atomic_uint* count [[buffer(5)]],
                            uint qidx [[thread_position_in_grid]]) {
  const int w = a.w, h = a.h, qxn = (w + 1) / 2;
  const int qx = int(qidx) % qxn, qy = int(qidx) / qxn;
  const float inv = 1.0f / float(a.base_spp);
  float3 mn = float3(1e30f), mx = float3(-1e30f);
  uint first_topo = 0u;
  bool have_topo = false, topo_diff = false;
  int mn_steps = 0x7fffffff, mx_steps = 0;
  for (int dy = -1; dy <= 2; ++dy)
    for (int dx = -1; dx <= 2; ++dx) {
      const int x = min(max(2 * qx + dx, 0), w - 1), y = min(max(2 * qy + dy, 0), h - 1);
      const size_t idx = size_t(y) * size_t(w) + size_t(x);
      const float3 s = fmax(float3(0.0f), accum[idx].xyz * inv), tm = s / (1.0f + s);
      mn = fmin(mn, tm); mx = fmax(mx, tm);
      const uint aux = adapt_aux[idx], topo = aux >> 27;
      const int st = int(aux & 0xFFFFFFu);
      if (!have_topo) { first_topo = topo; have_topo = true; }
      else if (topo != first_topo) topo_diff = true;
      mn_steps = min(mn_steps, st); mx_steps = max(mx_steps, st);
    }
  const float3 d = mx - mn;
  const bool step_jump = mx_steps - mn_steps > max(12, mn_steps / 3);
  if (fmax(d.x, fmax(d.y, d.z)) > a.tol || topo_diff || step_jump) {
    active_quads[atomic_fetch_add_explicit(count, 1u, memory_order_relaxed)] = int(qidx);
    return;
  }
  const float scale = float(a.total_spp) / float(a.base_spp);
  for (int dy = 0; dy < 2; ++dy)
    for (int dx = 0; dx < 2; ++dx) {
      const int x = 2 * qx + dx, y = 2 * qy + dy;
      if (x < w && y < h) {
        const size_t idx = size_t(y) * size_t(w) + size_t(x);
        accum[idx].xyz *= scale;
        alb[idx].xyz *= scale;
      }
    }
}

// ------------------------------------------------------------------ Post-processing (resolve, bloom, glare, tone mapping, HUD)
inline float4 ld_clamp(device const float4* t, int w, int h, int x, int y) {
  return t[size_t(clamp(y, 0, h - 1)) * size_t(w) + size_t(clamp(x, 0, w - 1))];
}

inline float3 bilerp(device const float4* t, int w, int h, float fx, float fy) {
  float x0 = floor(fx), y0 = floor(fy), tx = fx - x0, ty = fy - y0;
  int ix = int(x0), iy = int(y0);
  float3 a = ld_clamp(t, w, h, ix, iy).xyz, b = ld_clamp(t, w, h, ix + 1, iy).xyz;
  float3 c = ld_clamp(t, w, h, ix, iy + 1).xyz, d = ld_clamp(t, w, h, ix + 1, iy + 1).xyz;
  return mix(mix(a, b, tx), mix(c, d, tx), ty);
}

inline float3 ldz(device const float4* t, int w, int h, float fx, float fy) {
  float x0 = floor(fx), y0 = floor(fy), tx = fx - x0, ty = fy - y0;
  float3 r = float3(0.0f);
  for (int j = 0; j < 2; ++j)
    for (int i = 0; i < 2; ++i) {
      int ix = int(x0) + i, iy = int(y0) + j;
      if (ix < 0 || iy < 0 || ix >= w || iy >= h) continue;
      float wt = (i ? tx : 1.0f - tx) * (j ? ty : 1.0f - ty);
      r += wt * t[size_t(iy) * size_t(w) + size_t(ix)].xyz;
    }
  return r;
}

inline float aces_f(float x) {
  return clamp((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f), 0.0f, 1.0f);
}

struct AvgArgs { int n; float inv; };
kernel void k_avg(device const float4* acc [[buffer(0)]], device float4* hdr [[buffer(1)]],
                  constant AvgArgs& a [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
  if (int(gid) >= a.n) return;
  float4 v = acc[gid];
  hdr[gid] = float4(v.xyz * a.inv, 1.0f);
}

struct DownArgs { int sw, sh, dw, dh; };
kernel void k_down(device const float4* src [[buffer(0)]], device float4* dst [[buffer(1)]],
                   constant DownArgs& a [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  int x = int(gid.x), y = int(gid.y);
  if (x >= a.dw || y >= a.dh) return;
  float4 s = ld_clamp(src, a.sw, a.sh, 2 * x, 2 * y) + ld_clamp(src, a.sw, a.sh, 2 * x + 1, 2 * y) +
             ld_clamp(src, a.sw, a.sh, 2 * x, 2 * y + 1) + ld_clamp(src, a.sw, a.sh, 2 * x + 1, 2 * y + 1);
  dst[size_t(y) * size_t(a.dw) + size_t(x)] = float4(0.25f * s.xyz, 1.0f);
}

struct BlurArgs { int w, h, dx, dy; };
kernel void k_blur(device const float4* src [[buffer(0)]], device float4* dst [[buffer(1)]],
                   constant BlurArgs& a [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  int x = int(gid.x), y = int(gid.y);
  if (x >= a.w || y >= a.h) return;
  const float wt[5] = {1.0f / 16.0f, 4.0f / 16.0f, 6.0f / 16.0f, 4.0f / 16.0f, 1.0f / 16.0f};
  float3 s = float3(0.0f);
  for (int k = -2; k <= 2; ++k) s += wt[k + 2] * ld_clamp(src, a.w, a.h, x + k * a.dx, y + k * a.dy).xyz;
  dst[size_t(y) * size_t(a.w) + size_t(x)] = float4(s, 1.0f);
}

struct BrightArgs { int w, h, gw, gh, cw, ch; float thr, cap; };
kernel void k_bright(device const float4* hdr [[buffer(0)]], device const float4* coarse [[buffer(1)]],
                     device float4* g0 [[buffer(2)]], constant BrightArgs& a [[buffer(3)]],
                     uint2 gid [[thread_position_in_grid]]) {
  int x = int(gid.x), y = int(gid.y);
  if (x >= a.gw || y >= a.gh) return;
  float3 acc = float3(0.0f);
  for (int dy = 0; dy < 2; ++dy)
    for (int dx = 0; dx < 2; ++dx) {
      int px = 2 * x + dx, py = 2 * y + dy;
      float3 c = ld_clamp(hdr, a.w, a.h, px, py).xyz;
      float3 m = bilerp(coarse, a.cw, a.ch, (px + 0.5f) * a.cw / float(a.w) - 0.5f, (py + 0.5f) * a.ch / float(a.h) - 0.5f);
      float3 d = max(c - m, float3(0.0f));
      float L = 0.2126f * d.x + 0.7152f * d.y + 0.0722f * d.z;
      // a source brighter than a star (photon ring, disk core) leaves the glare: smooth between cap and 2 cap (0 = no limit)
      if (a.cap > 0.0f && L > a.cap) { const float wc = fmax(0.0f, 2.0f - L / a.cap); d *= wc; L *= wc; }
      float k = L > a.thr ? (L - a.thr) / L : 0.0f;
      acc += k * d;
    }
  g0[size_t(y) * size_t(a.gw) + size_t(x)] = float4(0.25f * acc, 1.0f);
}

struct StreaksArgs { int gw, gh, taps; float tau; };
kernel void k_streaks(device const float4* g0 [[buffer(0)]], device float4* g1 [[buffer(1)]],
                      constant StreaksArgs& a [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  int x = int(gid.x), y = int(gid.y);
  if (x >= a.gw || y >= a.gh) return;
  float3 acc = float3(0.0f);
  for (int dir = 0; dir < 3; ++dir) {
    float ang = float(dir) * 1.0471975512f, cx = cos(ang), cy = sin(ang);
    for (int sgn = -1; sgn <= 1; sgn += 2)
      for (int d = 1; d <= a.taps; ++d) {
        float wt = 0.5f * exp(-float(d) / a.tau);
        acc += wt * ldz(g0, a.gw, a.gh, float(x) + float(sgn * d) * cx, float(y) + float(sgn * d) * cy);
      }
  }
  g1[size_t(y) * size_t(a.gw) + size_t(x)] = float4(acc, 1.0f);
}

kernel void k_final(
    device const float4* hdr [[buffer(0)]],
    device uchar4* out [[buffer(1)]],
    device ushort4* out16 [[buffer(2)]],
    constant MetalPolish& po [[buffer(3)]],
    device const float4* lv0 [[buffer(4)]],
    device const float4* lv1 [[buffer(5)]],
    device const float4* lv2 [[buffer(6)]],
    device const float4* lv3 [[buffer(7)]],
    device const float4* lv4 [[buffer(8)]],
    device const float4* lv5 [[buffer(9)]],
    device const float4* g1 [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]]) {
  int x = int(gid.x), y = int(gid.y);
  if (x >= po.w || y >= po.h) return;
  float3 c = hdr[size_t(y) * size_t(po.w) + size_t(x)].xyz;
  float hx = 0.5f * po.w, hy = 0.5f * po.h, hd = sqrt(hx * hx + hy * hy);
  float rx = float(x) + 0.5f - hx, ry = float(y) + 0.5f - hy, rn = sqrt(rx * rx + ry * ry) / hd;
  if (po.chroma > 0.0f) {
    float kr = 1.0f + po.chroma * rn, kb = 1.0f - po.chroma * rn;
    c.x = bilerp(hdr, po.w, po.h, hx + rx * kr - 0.5f, hy + ry * kr - 0.5f).x;
    c.z = bilerp(hdr, po.w, po.h, hx + rx * kb - 0.5f, hy + ry * kb - 0.5f).z;
  }
  if (po.bloom > 0.0f && po.levels > 0) {
    device const float4* lvs[6] = {lv0, lv1, lv2, lv3, lv4, lv5};
    float3 sum = float3(0.0f);
    for (int l = 0; l < po.levels; ++l) {
      float fx = (float(x) + 0.5f) * po.lw[l] / float(po.w) - 0.5f;
      float fy = (float(y) + 0.5f) * po.lh[l] / float(po.h) - 0.5f;
      sum += bilerp(lvs[l], po.lw[l], po.lh[l], fx, fy);
    }
    c += (po.bloom / float(po.levels)) * sum;
  }
  if (po.glare > 0.0f && po.has_g1) {
    c += po.glare * ldz(g1, po.gw, po.gh, (float(x) + 0.5f) * po.gw / float(po.w) - 0.5f, (float(y) + 0.5f) * po.gh / float(po.h) - 0.5f);
  }
  if (po.vignette > 0.0f) {
    float t = clamp((rn - 0.35f) / 0.75f, 0.0f, 1.0f), s = t * t * (3.0f - 2.0f * t);
    c *= (1.0f - po.vignette * s);
  }
  if (!po.ldr) {
    if (po.tonemap == 0) {
      float L = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
      c *= (1.0f / (1.0f + L));
    } else {
      c = float3(aces_f(0.6f * c.x), aces_f(0.6f * c.y), aces_f(0.6f * c.z));
    }
  }
  float3 e = pow(clamp(c, 0.0f, 1.0f), float3(1.0f / 2.2f));
  if (po.grain > 0.0f) {
    uint h1 = hash3(uint(x), uint(y), po.seed ^ (uint(po.frame) * 0x9E3779B1u));
    float n = (float(h1 & 0xFFFFu) + float(h1 >> 16)) / 65536.0f - 1.0f;
    float lum = 0.2126f * e.x + 0.7152f * e.y + 0.0722f * e.z;
    e += po.grain * (0.35f + 0.65f * 4.0f * lum * (1.0f - lum)) * n;
  }
  float3 q8 = clamp(e, 0.0f, 1.0f) * 255.0f + 0.5f;
  float3 q16 = clamp(e, 0.0f, 1.0f) * 65535.0f + 0.5f;
  size_t idx = size_t(y) * size_t(po.w) + size_t(x);
  out[idx] = uchar4(uchar(q8.x), uchar(q8.y), uchar(q8.z), 255);
  out16[idx] = ushort4(ushort(q16.x), ushort(q16.y), ushort(q16.z), 65535);
}

struct HudArgs { int w, h, cols, rows, scale, x0, y0, pad, rw, rh; };
kernel void k_hud(device uchar4* out [[buffer(0)]], device const uchar* grid [[buffer(1)]],
                  constant uchar* font [[buffer(2)]], constant HudArgs& a [[buffer(3)]],
                  uint2 gid [[thread_position_in_grid]]) {
  int x = int(gid.x), y = int(gid.y);
  if (x >= a.rw || y >= a.rh) return;
  int ox = a.x0 + x, oy = a.y0 + y;
  if (ox >= a.w || oy >= a.h) return;
  uchar4 px = out[size_t(oy) * size_t(a.w) + size_t(ox)];
  px.x = uchar(float(px.x) * 0.35f);
  px.y = uchar(float(px.y) * 0.35f);
  px.z = uchar(float(px.z) * 0.35f);
  int gx = x - a.pad, gy = y - a.pad;
  if (gx >= 0 && gy >= 0) {
    int cx = gx / (7 * a.scale), cy = gy / (13 * a.scale);
    if (cx < a.cols && cy < a.rows) {
      int ch = int(grid[cy * a.cols + cx]);
      if (ch >= 32 && ch <= 126) {
        int ix = (gx / a.scale) % 7, iy = (gy / a.scale) % 13;
        if ((font[(ch - 32) * 13 + iy] >> (6 - ix)) & 1) {
          bool warn = grid[cy * a.cols] == '!';
          if (warn && cx == 0) { out[size_t(oy) * size_t(a.w) + size_t(ox)] = px; return; }
          px = warn ? uchar4(255, 90, 80, 255) : uchar4(235, 235, 235, 255);
        }
      }
    }
  }
  out[size_t(oy) * size_t(a.w) + size_t(ox)] = px;
}

// ------------------------------------------------------------------ Test / batch kernels
kernel void cam_kernel(constant MetalKP& p [[buffer(0)]], device const float* xy [[buffer(1)]],
                       device float* out [[buffer(2)]], constant int& n [[buffer(3)]],
                       uint gid [[thread_position_in_grid]]) {
  if (int(gid) >= n) return;
  float3 d = camera_ray_f(p, xy[2 * gid], xy[2 * gid + 1]);
  out[3 * gid] = d.x; out[3 * gid + 1] = d.y; out[3 * gid + 2] = d.z;
}

// (r, L) -> (normalised T_NT, g = redshift) with the disk and the observer of the parameters (Kerr or Kerr-Newman), as ntkn_batch of the CUDA backend
kernel void wh_lut_build(constant MetalKP& p [[buffer(0)]], device float2* out [[buffer(1)]],
                         constant int& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
  const int i = int(gid);
  if (i >= n) return;
  const float alpha = 3.1415926535897932f * (float(i) + 0.5f) / float(n);
  const float sa = sin(alpha), ca = cos(alpha);
  int sd = 0; float psi = 0.0f;
  wh_trace_exact(p, ca, sa, sd, psi);
  out[i] = float2(psi, float(sd));
}

kernel void wh_lut_certify(device const float2* in [[buffer(0)]], device float2* out [[buffer(1)]],
                           constant int& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
  const int i = int(gid);
  if (i >= n) return;
  float2 v = in[i];
  if (i == 0 || i == n - 1) { v.y = 0.0f; out[i] = v; return; }
  const float2 a = in[i - 1], b = in[i + 1];
  const float d2 = fabs(b.x - 2.0f * v.x + a.x);
  const float d1 = fabs(b.x - a.x);
  // Guarantee linear interpolation error < 5e-5 rad (and no side boundary crossing).
  if (a.y != v.y || b.y != v.y || d2 > 2e-4f || d1 > 0.02f) v.y = 0.0f;
  out[i] = v;
}

kernel void wh_kernel(constant MetalKP& p [[buffer(0)]], device const float* alphas [[buffer(1)]], device float* psi [[buffer(2)]],
                      device int* side [[buffer(3)]], constant int& n [[buffer(4)]],
                      device const float2* wh_lut [[buffer(7)]], uint gid [[thread_position_in_grid]]) {
  if (int(gid) >= n) return;
  float ps; int sd;
  wh_trace(p, cos(alphas[gid]), sin(alphas[gid]), sd, ps, wh_lut);
  psi[gid] = ps; side[gid] = sd;
}
kernel void lp_kernel(constant MetalKP& p [[buffer(0)]], device const float* r [[buffer(1)]], device const float* lp_tab [[buffer(2)]],
                      device float* out [[buffer(3)]], constant int& n [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
  if (int(gid) >= n) return;
  out[gid] = lp_log10e_f(p, lp_tab, r[gid]);
}
kernel void lpg_kernel(constant MetalKP& p [[buffer(0)]], device const float* in [[buffer(1)]], device float* out [[buffer(2)]],
                       constant int& n [[buffer(3)]], uint gid [[thread_position_in_grid]]) {  // in: r, L, Q, vr per photon
  if (int(gid) >= n) return;
  out[gid] = redshift_plunge_f(p, in[4 * gid], in[4 * gid + 1], in[4 * gid + 2], in[4 * gid + 3]);
}
kernel void ntkn_kernel(constant MetalKP& p [[buffer(0)]], device const float* rL [[buffer(1)]],
                        device const float* nt_tab [[buffer(2)]], device float* out [[buffer(3)]],
                        constant int& n [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
  if (int(gid) >= n) return;
  out[2 * gid] = nt_temp_f(p, nt_tab, rL[2 * gid]);
  out[2 * gid + 1] = redshift_f(p.a, rL[2 * gid], rL[2 * gid + 1], p.dist, p.theta, p.q2);
}
kernel void nt_kernel(constant MetalKP& p [[buffer(0)]], device const float* r [[buffer(1)]],
                      device const float* nt_tab [[buffer(2)]], device float* out [[buffer(3)]],
                      constant int& n [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
  if (int(gid) >= n) return;
  out[gid] = nt_temp_f(p, nt_tab, r[gid]);
}

kernel void mu_kernel(constant float& a [[buffer(0)]], device const float* rLQ [[buffer(1)]],
                      device float* out [[buffer(2)]], constant int& n [[buffer(3)]],
                      uint gid [[thread_position_in_grid]]) {
  if (int(gid) >= n) return;
  out[gid] = emitter_mu_f(a, rLQ[3 * gid], rLQ[3 * gid + 1], rLQ[3 * gid + 2]);
}

kernel void boost_kernel(device const float* np [[buffer(0)]], constant float3& beta [[buffer(1)]],
                         device float* out [[buffer(2)]], constant int& n [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
  if (int(gid) >= n) return;
  float3 nz; float dop;
  observer_to_zamo_f(float3(np[3 * gid], np[3 * gid + 1], np[3 * gid + 2]), beta, nz, dop);
  out[4 * gid] = nz.x; out[4 * gid + 1] = nz.y; out[4 * gid + 2] = nz.z; out[4 * gid + 3] = dop;
}

kernel void batch_kernel(constant MetalKP& p [[buffer(0)]], device const float* rays [[buffer(1)]],
                         device MetalTrace* out [[buffer(2)]], constant int& n [[buffer(3)]],
                         constant int& skip [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
  if (int(gid) >= n) return;
  float rout = p.nodisk ? 0.0f : p.rout;
  NoVol nv;
  MetalTrace tr;
  dispatch_trace(p.prec, p, df_make(rays[3 * gid]), df_make(rays[3 * gid + 1]), df_make(rays[3 * gid + 2]),
                 rout, p.tol * 0.1f, tr, skip, &nv);
  out[gid] = tr;
}

kernel void vol_flight_kernel(constant MetalKP& p [[buffer(0)]], device const float* rays [[buffer(1)]],
                              device const float* lut [[buffer(2)]], device const float* nt_tab [[buffer(3)]],
                              texture3d<float, access::sample> gt0 [[texture(0)]],
                              texture3d<float, access::sample> gt1 [[texture(1)]],
                              texture3d<float, access::sample> gt2 [[texture(2)]],
                              texture2d<float, access::sample> gtl [[texture(3)]],
                              texture3d<float, access::sample> gt2_0 [[texture(4)]],
                              texture3d<float, access::sample> gt2_1 [[texture(5)]],
                              texture3d<float, access::sample> gt2_2 [[texture(6)]],
                              device float* out [[buffer(4)]], constant int& n [[buffer(5)]],
                              uint gid [[thread_position_in_grid]]) {
  if (int(gid) >= n) return;
  MetalTrace tr;
  VolAcc vol(p, lut, nt_tab, gt0, gt1, gt2, gtl, gt2_0, gt2_1, gt2_2, 1.0f);
  dispatch_trace(p.prec, p, df_make(rays[3 * gid]), df_make(rays[3 * gid + 1]), df_make(rays[3 * gid + 2]),
                 p.rout, p.tol * 0.1f, tr, 0, &vol);
  out[gid] = vol.T_half;
}

kernel void torus_kernel(constant MetalKP& p [[buffer(0)]], device const float* in [[buffer(1)]],
                         device MetalTorusPoint* out [[buffer(2)]], constant int& n [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
  if (int(gid) >= n) return;
  TorusPt o;
  bool ok = p.model == 3 ? riaf_emit_f(p, in[3 * gid], in[3 * gid + 1], in[3 * gid + 2], 1.0f, o) : torus_emit_f(p, in[3 * gid], in[3 * gid + 1], in[3 * gid + 2], 1.0f, o);
  out[gid] = ok ? MetalTorusPoint{o.rho, o.thE, o.B, o.sinB, o.j, o.alpha, o.g, o.e_emit} : MetalTorusPoint{0, 0, 0, 0, 0, 0, 0, 0};
}

kernel void turb_kernel(constant MetalKP& p [[buffer(0)]], device const float* in [[buffer(1)]],
                        device float* out [[buffer(2)]], constant int& n [[buffer(3)]],
                        uint gid [[thread_position_in_grid]]) {
  if (int(gid) >= n) return;
  float r = in[3 * gid], phi = in[3 * gid + 1], mu = in[3 * gid + 2];
  float h = p.v_hr * (p.v_flare == 0.0f ? 1.0f : pow(r * 0.1f, p.v_flare));
  float r32 = r * sqrt(r);
  out[2 * gid] = turb_density_f(p, r, phi, mu, h, 1.0f / (r32 + p.a), p.disk_time);
  out[2 * gid + 1] = spot_factor_f(p, r, phi, mu, p.disk_time);
}

kernel void radio_kernel(constant MetalKP& p [[buffer(0)]], device const float* rays [[buffer(1)]],
                         device const float* lut [[buffer(2)]], device const float* nt_tab [[buffer(3)]],
                         texture3d<float, access::sample> gt0 [[texture(0)]],
                         texture3d<float, access::sample> gt1 [[texture(1)]],
                         texture3d<float, access::sample> gt2 [[texture(2)]],
                         texture2d<float, access::sample> gtl [[texture(3)]],
                         texture3d<float, access::sample> gt2_0 [[texture(4)]],
                         texture3d<float, access::sample> gt2_1 [[texture(5)]],
                         texture3d<float, access::sample> gt2_2 [[texture(6)]],
                         device float* out [[buffer(4)]], constant int& n [[buffer(5)]],
                         uint gid [[thread_position_in_grid]]) {
  if (int(gid) >= n) return;
  MetalTrace tr;
  VolAcc vol(p, lut, nt_tab, gt0, gt1, gt2, gtl, gt2_0, gt2_1, gt2_2, 1.0f);
  dispatch_trace(p.prec, p, df_make(rays[3 * gid]), df_make(rays[3 * gid + 1]), df_make(rays[3 * gid + 2]),
                 p.rout, p.tol * 0.1f, tr, 0, &vol);
  out[gid] = vol.Irad;
}

kernel void radio_image_kernel(constant MetalKP& p [[buffer(0)]], device const float* lut [[buffer(1)]],
                               device const float* nt_tab [[buffer(2)]],
                               texture3d<float, access::sample> gt0 [[texture(0)]],
                               texture3d<float, access::sample> gt1 [[texture(1)]],
                               texture3d<float, access::sample> gt2 [[texture(2)]],
                               texture2d<float, access::sample> gtl [[texture(3)]],
                               texture3d<float, access::sample> gt2_0 [[texture(4)]],
                               texture3d<float, access::sample> gt2_1 [[texture(5)]],
                               texture3d<float, access::sample> gt2_2 [[texture(6)]],
                               device float* Iout [[buffer(3)]], device float* about [[buffer(4)]],
                               constant int& ss [[buffer(5)]], uint2 gid [[thread_position_in_grid]]) {
  int px = int(gid.x), py = int(gid.y);
  if (px >= p.w || py >= p.h) return;
  float acc = 0.0f;
  for (int sy = 0; sy < ss; ++sy)
    for (int sx = 0; sx < ss; ++sx) {
      float x = (2.0f * ((float(px) + (float(sx) + 0.5f) / float(ss)) / float(p.w)) - 1.0f) * p.tan_half * p.aspect;
      float y = (1.0f - 2.0f * ((float(py) + (float(sy) + 0.5f) / float(ss)) / float(p.h))) * p.tan_half;
      float3 nz; float dop;
      observer_to_zamo_f(camera_ray_f(p, x, y), float3(p.bx, p.by, p.bz), nz, dop);
      MetalTrace tr;
      VolAcc vol(p, lut, nt_tab, gt0, gt1, gt2, gtl, gt2_0, gt2_1, gt2_2, dop);
      dispatch_trace(p.prec, p, df_make(nz.x), df_make(nz.y), df_make(nz.z), p.rout, p.tol * 0.1f, tr, 0, &vol);
      acc += vol.Irad;
    }
  size_t idx = size_t(py) * size_t(p.w) + size_t(px);
  Iout[idx] = acc / float(ss * ss);
  float x = (2.0f * ((float(px) + 0.5f) / float(p.w)) - 1.0f) * p.tan_half * p.aspect;
  float y = (1.0f - 2.0f * ((float(py) + 0.5f) / float(p.h))) * p.tan_half;
  float3 nz; float dop;
  observer_to_zamo_f(camera_ray_f(p, x, y), float3(p.bx, p.by, p.bz), nz, dop);
  InitDF o = init_from_zamo_df<0>(df_make(p.a_df), df_make(p.dist_df), df_make(p.theta_sin_df), df_make(p.theta_cos_df),
                                  df_make(nz.x), df_make(nz.y), df_make(nz.z), df_make(0.0f), df_make(0.0f));  // Kerr only (the boost self-test)
  float s = p.theta_sin_df.x;
  about[2 * idx] = -to_f(o.L) / s;
  about[2 * idx + 1] = -to_f(o.ptheta);
}

kernel void grm_sample_kernel(constant MetalKP& p [[buffer(0)]], device const float* in [[buffer(1)]],
                              device float* out [[buffer(2)]], constant int& n [[buffer(3)]],
                              texture3d<float, access::sample> gt0 [[texture(0)]],
                              texture3d<float, access::sample> gt1 [[texture(1)]],
                              texture3d<float, access::sample> gt2 [[texture(2)]],
                              texture2d<float, access::sample> gtl [[texture(3)]],
                              texture3d<float, access::sample> gt2_0 [[texture(4)]],
                              texture3d<float, access::sample> gt2_1 [[texture(5)]],
                              texture3d<float, access::sample> gt2_2 [[texture(6)]],
                              uint gid [[thread_position_in_grid]]) {
  if (int(gid) >= n) return;
  GrmPt o;
  bool ok = grmhd_sample(p, in[3 * gid], in[3 * gid + 1], in[3 * gid + 2], o, gt0, gt1, gt2, gtl, gt2_0, gt2_1, gt2_2);
  device float* q = out + 12 * gid;
  if (!ok) { for (int k = 0; k < 12; ++k) q[k] = NAN; return; }
  q[0] = o.rho; q[1] = o.thI; q[2] = o.absb; q[3] = o.beta;
  for (int k = 0; k < 4; ++k) { q[4 + k] = o.u[k]; q[8 + k] = o.b[k]; }
}

kernel void grm_map_kernel(constant MetalKP& p [[buffer(0)]], device const float* in [[buffer(1)]],
                           device float* out [[buffer(2)]], constant int& n [[buffer(3)]],
                           texture2d<float, access::sample> gtl [[texture(0)]],
                           uint gid [[thread_position_in_grid]]) {
  if (int(gid) >= n) return;
  float X1 = log(in[2 * gid]), X2;
  f_inv_theta(p, X1, acos(clamp(in[2 * gid + 1], -1.0f, 1.0f)), X2, gtl);
  out[2 * gid] = X1; out[2 * gid + 1] = X2;
}

kernel void grm_null_kernel(constant MetalKP& p [[buffer(0)]], device const float* rays [[buffer(1)]],
                            device const float* lut [[buffer(2)]], device const float* nt_tab [[buffer(3)]],
                            texture3d<float, access::sample> gt0 [[texture(0)]],
                            texture3d<float, access::sample> gt1 [[texture(1)]],
                            texture3d<float, access::sample> gt2 [[texture(2)]],
                            texture2d<float, access::sample> gtl [[texture(3)]],
                            texture3d<float, access::sample> gt2_0 [[texture(4)]],
                            texture3d<float, access::sample> gt2_1 [[texture(5)]],
                            texture3d<float, access::sample> gt2_2 [[texture(6)]],
                            device float* out [[buffer(4)]], constant int& n [[buffer(5)]],
                            uint gid [[thread_position_in_grid]]) {
  if (int(gid) >= n) return;
  MetalTrace tr;
  VolAcc vol(p, lut, nt_tab, gt0, gt1, gt2, gtl, gt2_0, gt2_1, gt2_2, 1.0f);
  dispatch_trace(p.prec, p, df_make(rays[3 * gid]), df_make(rays[3 * gid + 1]), df_make(rays[3 * gid + 2]),
                 p.rout, p.tol * 0.1f, tr, 0, &vol);
  out[gid] = vol.null_err;
}
