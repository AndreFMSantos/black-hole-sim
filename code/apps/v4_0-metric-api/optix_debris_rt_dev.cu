// OptiX 9.1 device programs for curved-ray Kerr geodesic tracing + RT Core 3D Gaussian debris integration.
// Compiled with: nvcc --optix-ir -arch=sm_120 (zero STL headers for clean OptiX-IR generation).
#include <cuda_runtime.h>
#include <optix.h>

struct DebrisRayParams {
  OptixTraversableHandle handle;
  const float4* part_pos;     // (x, y, z, inv_2sig2)
  const float4* part_vel;     // (u_t, u_r, u_theta, u_phi)
  const int* active_quads;    // nullptr for full frame
  double* out_irad;           // w * h
  float2* out_sky_uv;         // w * h
  unsigned char* out_sky_ok;  // w * h
  int* out_steps;             // w * h (nullable)

  double a, dist, theta, phi, tan_half, aspect;
  double tol, phi_atol, l_min, r_far, r_tail;
  double bx, by, bz;
  double fwd[3], right[3], up[3];

  // Precomputed ZAMO observer constants at (a, dist, theta)
  double z_s, z_mu, z_alpha, z_omega, z_varpi, z_rsd, z_sS, z_sig;

  double d_rmin, d_rmax, d_mumax, d_gain;

  int w, h;
  int n_active_quads;
  int max_steps;
  int prec;  // 0/3/4 = double, 1 = float, 2 = mixed (double state, float derivatives)
  int nodoppler;
  int use_sky;
  int sample_k;
  unsigned int seed;
};

extern "C" {
__constant__ DebrisRayParams params;
}

namespace {

static constexpr double kPi = 3.14159265358979323846;
static constexpr double kTwoPi = 6.28318530717958647692;
static constexpr float kInvPi = 0.31830988618379067154f;

template <typename A, typename B>
struct SameType {
  static constexpr bool value = false;
};
template <typename A>
struct SameType<A, A> {
  static constexpr bool value = true;
};

__device__ __forceinline__ float d_fmax(float x, float y) { return fmaxf(x, y); }
__device__ __forceinline__ double d_fmax(double x, double y) { return fmax(x, y); }
__device__ __forceinline__ float d_fmin(float x, float y) { return fminf(x, y); }
__device__ __forceinline__ double d_fmin(double x, double y) { return fmin(x, y); }
__device__ __forceinline__ float d_fabs(float x) { return fabsf(x); }
__device__ __forceinline__ double d_fabs(double x) { return fabs(x); }
__device__ __forceinline__ float d_sqrt(float x) { return sqrtf(x); }
__device__ __forceinline__ double d_sqrt(double x) { return sqrt(x); }
__device__ __forceinline__ float d_copysign(float x, float y) { return copysignf(x, y); }
__device__ __forceinline__ double d_copysign(double x, double y) { return copysign(x, y); }

__device__ __forceinline__ float d_step_factor(float err) {
  if (err <= 0.0f) return 5.0f;
  return fminf(5.0f, fmaxf(0.2f, 0.9f * powf(err, -0.2f)));
}
__device__ __forceinline__ double d_step_factor(double err) {
  if (err <= 0.0) return 5.0;
  return fmin(5.0, fmax(0.2, 0.9 * pow(err, -0.2)));
}

__device__ __forceinline__ unsigned int hash3(unsigned int a, unsigned int b, unsigned int c) {
  unsigned int h = a * 0x9E3779B1u ^ b * 0x85EBCA6Bu ^ c * 0xC2B2AE35u;
  h ^= h >> 15;
  h *= 0x2C1B3C6Du;
  h ^= h >> 12;
  h *= 0x297A2D39u;
  h ^= h >> 15;
  return h;
}

__device__ __forceinline__ double3 camera_ray_dir(double x, double y) {
  const double nrm = sqrt(1.0 + x * x + y * y);
  const double dx = params.fwd[0] + x * params.right[0] + y * params.up[0];
  const double dy = params.fwd[1] + x * params.right[1] + y * params.up[1];
  const double dz = params.fwd[2] + x * params.right[2] + y * params.up[2];
  return make_double3(-dx / nrm, -dy / nrm, -dz / nrm);
}

__device__ __forceinline__ void observer_to_zamo(double3 np, double bx, double by, double bz, double3& n, double& dop) {
  const double b2 = bx * bx + by * by + bz * bz;
  if (b2 < 1e-30) {
    n = np;
    dop = 1.0;
    return;
  }
  const double gamma = 1.0 / sqrt(1.0 - b2);
  const double bn = bx * np.x + by * np.y + bz * np.z;
  const double E = gamma * (1.0 + bn);
  const double k = ((gamma - 1.0) * bn / b2) + gamma;
  const double3 q = make_double3(np.x + k * bx, np.y + k * by, np.z + k * bz);
  const double inv = 1.0 / sqrt(q.x * q.x + q.y * q.y + q.z * q.z);
  n = make_double3(q.x * inv, q.y * inv, q.z * inv);
  dop = 1.0 / E;
}

template <class T>
struct KerrCn {
  T a, a2, L, Q, K, aL;
};

template <class T>
__device__ __forceinline__ T Rf(T r, const KerrCn<T>& c) {
  const T A = r * r + c.a2 - c.aL;
  const T D = r * r - T(2) * r + c.a2;
  return A * A - D * c.K;
}

template <class T>
__device__ __forceinline__ T dRf(T r, const KerrCn<T>& c) {
  const T Dp = T(2) * r - T(2);
  return T(4) * r * (r * r + c.a2 - c.aL) - Dp * c.K;
}

template <class T>
__device__ __forceinline__ T Mf(T mu, T sig, const KerrCn<T>& c) {
  return sig * (c.Q + c.a2 * mu * mu) - c.L * c.L * mu * mu;
}

template <class T>
__device__ __forceinline__ T dMf(T mu, const KerrCn<T>& c) {
  return T(2) * (c.a2 - c.Q - c.L * c.L) * mu - T(4) * c.a2 * mu * mu * mu;
}

template <class T>
__device__ __forceinline__ T dphif(T r, T om, const KerrCn<T>& c) {
  om = d_fmax(T(1e-14), om);
  const T D = r * r - T(2) * r + c.a2;
  return c.L / om - c.a + c.a * (r * r + c.a2 - c.aL) / D;
}

template <class T>
__device__ __forceinline__ void deriv_kerr(const T* s, T* d, const KerrCn<T>& c) {
  d[0] = s[1];
  d[1] = T(0.5) * dRf(s[0], c);
  d[2] = s[3];
  d[3] = T(0.5) * dMf(s[2], c);
  d[4] = -dphif(s[0], s[5], c);
  d[5] = T(-2) * s[2] * s[3];
}

template <class S, class F>
__device__ __forceinline__ F dp45_kerr(const KerrCn<F>& c, const S* y, S h, S* yn, F* k1, F* k7, F atol, F rtol, F atol_phi) {
  F k2[6], k3[6], k4[6], k5[6], k6[6];
  S t[6];
  const F hf = F(h);
  if constexpr (SameType<S, F>::value) {
    deriv_kerr(y, k1, c);
#pragma unroll
    for (int i = 0; i < 6; ++i) t[i] = y[i] + S(hf * (F(1.0 / 5) * k1[i]));
    deriv_kerr(t, k2, c);
#pragma unroll
    for (int i = 0; i < 6; ++i) t[i] = y[i] + S(hf * (F(3.0 / 40) * k1[i] + F(9.0 / 40) * k2[i]));
    deriv_kerr(t, k3, c);
#pragma unroll
    for (int i = 0; i < 6; ++i) t[i] = y[i] + S(hf * (F(44.0 / 45) * k1[i] + F(-56.0 / 15) * k2[i] + F(32.0 / 9) * k3[i]));
    deriv_kerr(t, k4, c);
#pragma unroll
    for (int i = 0; i < 6; ++i)
      t[i] = y[i] + S(hf * (F(19372.0 / 6561) * k1[i] + F(-25360.0 / 2187) * k2[i] + F(64448.0 / 6561) * k3[i] + F(-212.0 / 729) * k4[i]));
    deriv_kerr(t, k5, c);
#pragma unroll
    for (int i = 0; i < 6; ++i)
      t[i] = y[i] + S(hf * (F(9017.0 / 3168) * k1[i] + F(-355.0 / 33) * k2[i] + F(46732.0 / 5247) * k3[i] + F(49.0 / 176) * k4[i] + F(-5103.0 / 18656) * k5[i]));
    deriv_kerr(t, k6, c);
#pragma unroll
    for (int i = 0; i < 6; ++i)
      yn[i] = y[i] + S(hf * (F(35.0 / 384) * k1[i] + F(500.0 / 1113) * k3[i] + F(125.0 / 192) * k4[i] + F(-2187.0 / 6784) * k5[i] + F(11.0 / 84) * k6[i]));
    deriv_kerr(yn, k7, c);
  } else {
    F tf[6];
#pragma unroll
    for (int i = 0; i < 6; ++i) tf[i] = F(y[i]);
    deriv_kerr(tf, k1, c);
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      t[i] = y[i] + S(hf * (F(1.0 / 5) * k1[i]));
      tf[i] = F(t[i]);
    }
    deriv_kerr(tf, k2, c);
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      t[i] = y[i] + S(hf * (F(3.0 / 40) * k1[i] + F(9.0 / 40) * k2[i]));
      tf[i] = F(t[i]);
    }
    deriv_kerr(tf, k3, c);
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      t[i] = y[i] + S(hf * (F(44.0 / 45) * k1[i] + F(-56.0 / 15) * k2[i] + F(32.0 / 9) * k3[i]));
      tf[i] = F(t[i]);
    }
    deriv_kerr(tf, k4, c);
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      t[i] = y[i] + S(hf * (F(19372.0 / 6561) * k1[i] + F(-25360.0 / 2187) * k2[i] + F(64448.0 / 6561) * k3[i] + F(-212.0 / 729) * k4[i]));
      tf[i] = F(t[i]);
    }
    deriv_kerr(tf, k5, c);
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      t[i] = y[i] + S(hf * (F(9017.0 / 3168) * k1[i] + F(-355.0 / 33) * k2[i] + F(46732.0 / 5247) * k3[i] + F(49.0 / 176) * k4[i] + F(-5103.0 / 18656) * k5[i]));
      tf[i] = F(t[i]);
    }
    deriv_kerr(tf, k6, c);
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      yn[i] = y[i] + S(hf * (F(35.0 / 384) * k1[i] + F(500.0 / 1113) * k3[i] + F(125.0 / 192) * k4[i] + F(-2187.0 / 6784) * k5[i] + F(11.0 / 84) * k6[i]));
      tf[i] = F(yn[i]);
    }
    deriv_kerr(tf, k7, c);
  }
  F err = F(0);
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    const F e = hf * (F(71.0 / 57600) * k1[i] - F(71.0 / 16695) * k3[i] + F(71.0 / 1920) * k4[i] - F(17253.0 / 339200) * k5[i] +
                      F(22.0 / 525) * k6[i] - F(1.0 / 40) * k7[i]);
    const F ym = F(d_fmax(d_fabs(y[i]), d_fabs(yn[i])));
    const F w = (i == 5) ? F(1e-30) + F(0.05) * ym : ((i == 4) ? atol_phi : atol) + rtol * ym;
    err = d_fmax(err, d_fabs(e) / w);
  }
  return err;
}

template <class T>
__device__ __forceinline__ void gl8(int k, T& x, T& w) {
  const double xs[4] = {0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363};
  const double ws[4] = {0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763};
  const int i = (k < 4) ? k : (k - 4);
  x = T((k < 4) ? -xs[i] : xs[i]);
  w = T(ws[i]);
}

template <class S, class F>
__device__ __noinline__ void escape_tail_kerr(const KerrCn<S>& c, S* y, F at, F rt, F atp) {
  const S ut = S(1) / y[0];
  S Tm = S(0), Phr = S(0);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    S x, w;
    gl8<S>(k, x, w);
    const S u = S(0.5) * ut * (x + S(1)), u2 = u * u;
    const S A = S(1) + (c.a2 - c.aL) * u2;
    const S D = S(1) - S(2) * u + c.a2 * u2;
    const S P = A * A - c.K * u2 * D;
    const S inv = S(1) / d_sqrt(d_fmax(P, S(1e-30)));
    Tm += w * inv;
    Phr += w * c.a * u * (S(2) - c.aL * u) / D * inv;
  }
  Tm *= S(0.5) * ut;
  Phr *= S(0.5) * ut;
  y[4] -= Phr;

  auto f_ang = [&](const S* z, S* d) {
    d[0] = z[1];
    d[1] = S(0.5) * dMf(z[0], c);
    d[2] = -c.L / d_fmax(S(1e-14), z[3]);
    d[3] = S(-2) * z[0] * z[1];
  };
  S z[4] = {y[2], y[3], y[4], y[5]};
  S tau = S(0), h = Tm;
  for (int it = 0; it < 4000 && tau < Tm; ++it) {
    if (z[3] < S(0.2)) {
      const S curv = d_fabs(S(2) * Mf(z[0], z[3], c) + z[0] * dMf(z[0], c));
      h = d_fmin(h, S(0.5) * d_sqrt(d_fmax(z[3], S(1e-30)) / d_fmax(curv, S(1e-12))));
    }
    h = d_fmin(h, Tm - tau);
    S k1[4], k2[4], k3[4], k4[4], k5[4], k6[4], k7[4], t[4], zn[4];
    f_ang(z, k1);
    for (int i = 0; i < 4; ++i) t[i] = z[i] + h * (S(1.0 / 5) * k1[i]);
    f_ang(t, k2);
    for (int i = 0; i < 4; ++i) t[i] = z[i] + h * (S(3.0 / 40) * k1[i] + S(9.0 / 40) * k2[i]);
    f_ang(t, k3);
    for (int i = 0; i < 4; ++i) t[i] = z[i] + h * (S(44.0 / 45) * k1[i] + S(-56.0 / 15) * k2[i] + S(32.0 / 9) * k3[i]);
    f_ang(t, k4);
    for (int i = 0; i < 4; ++i) t[i] = z[i] + h * (S(19372.0 / 6561) * k1[i] + S(-25360.0 / 2187) * k2[i] + S(64448.0 / 6561) * k3[i] + S(-212.0 / 729) * k4[i]);
    f_ang(t, k5);
    for (int i = 0; i < 4; ++i) t[i] = z[i] + h * (S(9017.0 / 3168) * k1[i] + S(-355.0 / 33) * k2[i] + S(46732.0 / 5247) * k3[i] + S(49.0 / 176) * k4[i] + S(-5103.0 / 18656) * k5[i]);
    f_ang(t, k6);
    for (int i = 0; i < 4; ++i) zn[i] = z[i] + h * (S(35.0 / 384) * k1[i] + S(500.0 / 1113) * k3[i] + S(125.0 / 192) * k4[i] + S(-2187.0 / 6784) * k5[i] + S(11.0 / 84) * k6[i]);
    f_ang(zn, k7);
    S err = S(0);
    for (int i = 0; i < 4; ++i) {
      const S e = h * (S(71.0 / 57600) * k1[i] - S(71.0 / 16695) * k3[i] + S(71.0 / 1920) * k4[i] - S(17253.0 / 339200) * k5[i] + S(22.0 / 525) * k6[i] - S(1.0 / 40) * k7[i]);
      const S ym = d_fmax(d_fabs(z[i]), d_fabs(zn[i]));
      const S w = (i == 3) ? S(1e-30) + S(0.05) * ym : ((i == 2) ? S(atp) : S(at)) + S(rt) * ym;
      err = d_fmax(err, d_fabs(e) / w);
    }
    if (err > S(1) || !isfinite(err)) {
      h *= isfinite(err) ? d_step_factor(err) : S(0.2);
      continue;
    }
    tau += h;
    if (zn[3] < S(0.5)) zn[0] = d_copysign(d_sqrt(d_fmax(S(1) - zn[3], S(0))), zn[0]);
    else zn[3] = S(1) - zn[0] * zn[0];
    zn[1] = d_copysign(d_sqrt(d_fmax(Mf(zn[0], zn[3], c), S(0))), zn[1]);
    for (int i = 0; i < 4; ++i) z[i] = zn[i];
    h *= d_step_factor(err);
  }
  y[2] = z[0];
  y[3] = z[1];
  y[4] = z[2];
  y[5] = z[3];
}

template <class S, class F>
__device__ void trace_debris_kerr(double nr, double nth, double nph, double dop,
                                  double& out_irad, int& out_fate, double& out_mu_end, double& out_phi_end, int& out_steps) {
  out_irad = 0.0;
  out_fate = 2;
  out_mu_end = 0.0;
  out_phi_end = 0.0;
  out_steps = 0;

  const double a = params.a;
  const double E_loc = 1.0 / (params.z_alpha + params.z_omega * params.z_varpi * nph);
  double L = params.z_varpi * E_loc * nph;
  const double pr = E_loc * nr * params.z_rsd;
  const double ptheta = E_loc * nth * params.z_sS;
  const double Q = ptheta * ptheta + params.z_mu * params.z_mu * (L * L / params.z_sig - a * a);
  if (fabs(L) < params.l_min) L = copysign(params.l_min, L == 0.0 ? 1.0 : L);

  const double disc = 1.0 - a * a;
  const double r_plus = disc >= 0.0 ? 1.0 + sqrt(disc) : 0.0;
  const S r_cap = S(disc >= 0.0 ? r_plus + 1e-3 : 0.05);
  const S rfar = S(params.r_far);
  if (disc >= 0.0 && params.dist <= r_plus) {
    out_fate = 1;
    return;
  }
  if (!(E_loc > 0.0 && E_loc < (sizeof(F) == 4 ? 1e3 : 1e6))) {
    out_fate = 1;
    return;
  }

  const double Lg = params.nodoppler ? 0.0 : L;
  const double eobs = (1.0 - params.z_omega * Lg) / params.z_alpha;
  const float eobs_dop = float(eobs * dop);
  const float Lf_dop = float(Lg);
  const float Qcf_dop = float(Q);
  const float af = float(a);
  const float a2f = af * af;
  const float phi_cam = float(params.phi);
  const float d_rmin_f = float(params.d_rmin);
  const float d_rmax_f = float(params.d_rmax);
  const float d_gain_f = float(params.d_gain);

  KerrCn<S> cS{S(a), S(a * a), S(L), S(Q), S((L - a) * (L - a) + Q), S(a * L)};
  KerrCn<F> c{F(a), F(a * a), F(L), F(Q), F((L - a) * (L - a) + Q), F(a * L)};

  const double Delta0 = params.dist * params.dist - 2.0 * params.dist + a * a;
  S y[6] = {S(params.dist), S(-Delta0 * pr), S(params.z_mu), S(params.z_s * ptheta), S(0), S(params.z_s * params.z_s)};
  S h = S(0.02 / params.dist);

  const double atol = params.tol * 0.1;
  const double ap = params.phi_atol > 0.0 ? params.phi_atol : atol;
  const F at = F(atol), rt = F(params.tol), atp = F(ap);
  const bool tail_on = params.r_tail > 0.0;
  const S rtail_s = S(params.r_tail);
  int nan_rej = 0;

  for (int step = 0; step < params.max_steps; ++step) {
    if (y[5] < S(0.2)) {
      const S curv = d_fabs(S(2) * Mf(y[2], y[5], cS) + y[2] * dMf(y[2], cS));
      h = d_fmin(h, S(0.5) * d_sqrt(d_fmax(y[5], S(1e-30)) / d_fmax(curv, S(1e-12))));
    }
    {
      const float rf = float(y[0]);
      if (rf < 1.05f * d_rmax_f) {
        h = d_fmin(h, S(0.08f * rf / (rf * rf + a2f)));
      }
    }

    S yn[6];
    F k1[6], k7[6];
    const F err = dp45_kerr<S, F>(c, y, h, yn, k1, k7, at, rt, atp);
    if (err > F(1) || !isfinite(err)) {
      if (!isfinite(err) && ++nan_rej > 40) {
        out_fate = 1;
        return;
      }
      h *= S(d_step_factor(err));
      continue;
    }
    ++out_steps;

    const S yn1 = yn[1], yn3 = yn[3];
    if (yn[5] < S(0.5)) yn[2] = d_copysign(d_sqrt(d_fmax(S(1) - yn[5], S(0))), yn[2]);
    else yn[5] = S(1) - yn[2] * yn[2];
    {
      const S tolr = S(at) + S(rt) * d_fabs(yn[0]), tolm = S(at) + S(rt) * d_fabs(yn[2]);
      if (yn1 * yn1 >= S(200) * d_fabs(S(k7[1])) * tolr) yn[1] = d_copysign(d_sqrt(d_fmax(Rf(yn[0], cS), S(0))), yn1);
      if (yn3 * yn3 >= S(200) * d_fabs(S(k7[3])) * tolm || yn[5] < S(0.1)) yn[3] = d_copysign(d_sqrt(d_fmax(Mf(yn[2], yn[5], cS), S(0))), yn3);
    }

    // Query RT Core BVH along the geodesic chord [y -> yn] if it overlaps the debris cloud radial band.
    const float r0f = float(y[0]), r1f = float(yn[0]);
    if (params.handle != 0 && fminf(r0f, r1f) <= d_rmax_f * 1.15f && fmaxf(r0f, r1f) >= d_rmin_f * 0.85f) {
      const float s0 = sqrtf(fmaxf(0.0f, float(y[5])));
      const float s1 = sqrtf(fmaxf(0.0f, float(yn[5])));
      float sp0, cp0, sp1, cp1;
      sincosf(float(y[4]) + phi_cam, &sp0, &cp0);
      sincosf(float(yn[4]) + phi_cam, &sp1, &cp1);
      const float3 p0 = make_float3(r0f * s0 * cp0, r0f * s0 * sp0, r0f * float(y[2]));
      const float3 p1 = make_float3(r1f * s1 * cp1, r1f * s1 * sp1, r1f * float(yn[2]));
      const float dx = p1.x - p0.x, dy = p1.y - p0.y, dz = p1.z - p0.z;
      const float L_cart = sqrtf(dx * dx + dy * dy + dz * dz);
      if (L_cart > 1e-7f) {
        const float hf = float(h);
        const float r_mid = 0.5f * (r0f + r1f) + 0.125f * hf * float(k1[0] - k7[0]);
        const float mu_mid = fminf(1.0f, fmaxf(-1.0f, 0.5f * float(y[2] + yn[2]) + 0.125f * hf * float(k1[2] - k7[2])));
        const float Delta_mid = r_mid * r_mid - 2.0f * r_mid + a2f;
        if (r_mid > d_rmin_f * 0.5f && Delta_mid > 1e-6f) {
          const float y1_mid = 0.5f * float(y[1] + yn[1]);
          const float y3_mid = 0.5f * float(y[3] + yn[3]);
          const float s2 = fmaxf(1e-12f, 1.0f - mu_mid * mu_mid);
          const float Rr = (r_mid * r_mid + a2f - af * Lf_dop) * (r_mid * r_mid + a2f - af * Lf_dop) -
                           Delta_mid * ((Lf_dop - af) * (Lf_dop - af) + Qcf_dop);
          const float Mm = (1.0f - mu_mid * mu_mid) * (Qcf_dop + a2f * mu_mid * mu_mid) - Lf_dop * Lf_dop * mu_mid * mu_mid;
          const float krr = (y1_mid > 0.0f ? -1.0f : 1.0f) * sqrtf(fmaxf(Rr, 0.0f)) / Delta_mid;
          const float kth = (y3_mid >= 0.0f ? 1.0f : -1.0f) * sqrtf(fmaxf(Mm, 0.0f) / s2);
          const float Sig = r_mid * r_mid + a2f * mu_mid * mu_mid;
          const float rr = r_mid * r_mid + a2f;
          const float Aa = rr * rr - a2f * Delta_mid * s2;
          const float gtt = -Aa / (Sig * Delta_mid);
          const float gtp = -2.0f * af * r_mid / (Sig * Delta_mid);
          const float gpp = (Delta_mid - a2f * s2) / (Sig * Delta_mid * s2);
          const float grr = Delta_mid / Sig;
          const float gthth = 1.0f / Sig;

          // Linearize E = -(gtt*kt*ut + gtp*(kt*uph + kp*ut) + gpp*kp*uph + grr*krr*ur + gthth*kth*uth) with kt = -1, kp = Lf_dop
          const float c_ut = gtt - gtp * Lf_dop;
          const float c_ur = -grr * krr;
          const float c_uth = -gthth * kth;
          const float c_uph = gtp - gpp * Lf_dop;
          const float scale = d_gain_f * Sig * (hf / L_cart);

          const float inv_L = 1.0f / L_cart;
          const float3 rd = make_float3(dx * inv_L, dy * inv_L, dz * inv_L);

          unsigned int p0_acc = 0u, p1_acc = 0u;
          unsigned int p2 = __float_as_uint(c_ut);
          unsigned int p3 = __float_as_uint(c_ur);
          unsigned int p4 = __float_as_uint(c_uth);
          unsigned int p5 = __float_as_uint(c_uph);
          unsigned int p6 = __float_as_uint(eobs_dop);
          unsigned int p7 = __float_as_uint(scale);

          optixTrace(params.handle, p0, rd, 0.0f, L_cart, 0.0f, OptixVisibilityMask(255),
                     OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT, 0u, 1u, 0u,
                     p0_acc, p1_acc, p2, p3, p4, p5, p6, p7);

          const unsigned long long acc_bits = (static_cast<unsigned long long>(p1_acc) << 32) | static_cast<unsigned long long>(p0_acc);
          out_irad += __longlong_as_double(static_cast<long long>(acc_bits));
        }
      }
    }

    const S r_prev = y[0];
#pragma unroll
    for (int i = 0; i < 6; ++i) y[i] = yn[i];
    if (y[0] < r_cap) {
      out_fate = 1;
      return;
    }
    if (tail_on && y[0] > rtail_s && y[1] > S(0)) {
      escape_tail_kerr<S, F>(cS, y, at, rt, atp);
      out_fate = 0;
      out_mu_end = fmin(1.0, fmax(-1.0, double(y[2])));
      out_phi_end = double(y[4]);
      return;
    }
    if (y[0] > rfar && y[1] > S(0)) {
      out_fate = 0;
      out_mu_end = fmin(1.0, fmax(-1.0, double(y[2])));
      out_phi_end = double(y[4]);
      return;
    }
    h *= S(d_step_factor(err));
    if (y[1] > S(0) && rt >= F(1e-6)) h *= d_fmin(S(1), r_prev / y[0]);
  }
  out_fate = 2;
}

}  // namespace

extern "C" __global__ void __raygen__debris_kerr() {
  const uint3 idx = optixGetLaunchIndex();
  int px, py;
  if (params.active_quads) {
    const int q_global = int(idx.x >> 2);
    if (q_global >= params.n_active_quads) return;
    const int lq = int(idx.x & 3u);
    const int lx = lq & 1;
    const int ly = lq >> 1;
    const int qidx = params.active_quads[q_global];
    const int qx_n = (params.w + 1) / 2;
    px = (qidx % qx_n) * 2 + lx;
    py = (qidx / qx_n) * 2 + ly;
  } else {
    px = int(idx.x);
    py = int(idx.y);
  }
  if (px >= params.w || py >= params.h) return;

  double jx = 0.0, jy = 0.0;
  if (params.sample_k > 0) {
    const unsigned int hq = hash3(static_cast<unsigned int>(px >> 1), static_cast<unsigned int>(py >> 1), params.seed);
    const double kx = params.sample_k * 0.7548776662466927 + double(hq & 0xFFFFu) / 65536.0;
    const double ky = params.sample_k * 0.5698402909980532 + double(hq >> 16) / 65536.0;
    jx = kx - floor(kx) - 0.5;
    jy = ky - floor(ky) - 0.5;
  }

  const double x = (2.0 * ((px + 0.5 + jx) / params.w) - 1.0) * params.tan_half * params.aspect;
  const double y = (1.0 - 2.0 * ((py + 0.5 + jy) / params.h)) * params.tan_half;

  double3 nz;
  double dop = 1.0;
  observer_to_zamo(camera_ray_dir(x, y), params.bx, params.by, params.bz, nz, dop);

  double irad = 0.0, mu_end = 0.0, phi_end = 0.0;
  int fate = 2, steps = 0;
  if (params.prec == 1) {
    trace_debris_kerr<float, float>(nz.x, nz.y, nz.z, dop, irad, fate, mu_end, phi_end, steps);
  } else if (params.prec == 2) {
    trace_debris_kerr<double, float>(nz.x, nz.y, nz.z, dop, irad, fate, mu_end, phi_end, steps);
  } else {
    trace_debris_kerr<double, double>(nz.x, nz.y, nz.z, dop, irad, fate, mu_end, phi_end, steps);
  }

  const unsigned int pix = static_cast<unsigned int>(py) * static_cast<unsigned int>(params.w) + static_cast<unsigned int>(px);
  params.out_irad[pix] = irad;

  float u = 0.0f, v = 0.0f;
  unsigned char sky_ok = 0u;
  if (fate == 0 && params.use_sky) {
    const double ph = phi_end + params.phi;
    double uu = 0.5 - ph / kTwoPi;
    uu -= floor(uu);
    u = float(uu);
    v = float(acos(fmin(1.0, fmax(-1.0, mu_end))) / kPi);
    sky_ok = 1u;
  }
  params.out_sky_uv[pix] = make_float2(u, v);
  params.out_sky_ok[pix] = sky_ok;
  if (params.out_steps) params.out_steps[pix] = steps;
}

extern "C" __global__ void __miss__debris_kerr() {}

extern "C" __global__ void __intersection__debris_gauss() {
  const unsigned int prim = optixGetPrimitiveIndex();
  const float4 pos = params.part_pos[prim];
  const float inv_2sig2 = pos.w;
  if (!(inv_2sig2 > 0.0f)) return;

  const float3 ro = optixGetObjectRayOrigin();
  const float3 rd = optixGetObjectRayDirection();
  const float tmax = optixGetRayTmax();

  const float3 oc = make_float3(ro.x - pos.x, ro.y - pos.y, ro.z - pos.z);
  const float s0 = -(oc.x * rd.x + oc.y * rd.y + oc.z * rd.z);
  const float px = oc.x + s0 * rd.x;
  const float py = oc.y + s0 * rd.y;
  const float pz = oc.z + s0 * rd.z;
  const float b2 = px * px + py * py + pz * pz;

  const float r2_cut = 4.5f / inv_2sig2;  // (3 * sigma)^2
  if (b2 >= r2_cut) return;

  const float half = sqrtf(r2_cut - b2);
  const float ta = fmaxf(0.0f, s0 - half);
  const float tb = fminf(tmax, s0 + half);
  if (tb <= ta) return;

  const float inv_sig_sqrt2 = sqrtf(inv_2sig2);
  const float gauss_1d = 0.5f * (erff((tb - s0) * inv_sig_sqrt2) - erff((ta - s0) * inv_sig_sqrt2));
  const float gauss_int = (inv_2sig2 * kInvPi) * expf(-b2 * inv_2sig2) * gauss_1d;
  if (gauss_int > 0.0f) {
    optixReportIntersection(0.5f * (ta + tb), 0u, __float_as_uint(gauss_int));
  }
}

extern "C" __global__ void __anyhit__debris_gauss() {
  const float gauss_int = __uint_as_float(optixGetAttribute_0());
  const unsigned int prim = optixGetPrimitiveIndex();
  const float4 u = params.part_vel[prim];

  const float c_ut = __uint_as_float(optixGetPayload_2());
  const float c_ur = __uint_as_float(optixGetPayload_3());
  const float c_uth = __uint_as_float(optixGetPayload_4());
  const float c_uph = __uint_as_float(optixGetPayload_5());

  const float E = c_ut * u.x + c_ur * u.y + c_uth * u.z + c_uph * u.w;
  if (E > 1e-6f && isfinite(E)) {
    const float eobs_dop = __uint_as_float(optixGetPayload_6());
    const float scale = __uint_as_float(optixGetPayload_7());
    const float g = eobs_dop / E;
    const double contrib = double(g * g * g * gauss_int * E * scale);

    const unsigned long long acc_bits =
        (static_cast<unsigned long long>(optixGetPayload_1()) << 32) |
        static_cast<unsigned long long>(optixGetPayload_0());
    const double acc = __longlong_as_double(static_cast<long long>(acc_bits)) + contrib;
    const unsigned long long new_bits = static_cast<unsigned long long>(__double_as_longlong(acc));
    optixSetPayload_0(static_cast<unsigned int>(new_bits & 0xFFFFFFFFull));
    optixSetPayload_1(static_cast<unsigned int>(new_bits >> 32));
  }
  optixIgnoreIntersection();
}
