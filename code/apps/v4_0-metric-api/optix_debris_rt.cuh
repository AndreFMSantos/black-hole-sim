#pragma once
// Track B: GPU timelike geodesic debris particle integrator + OptiX 9.1 custom AABB BVH manager
// and curved-ray Kerr geodesic debris renderer hook.
//
// Self-contained header (requires CUDA; OptiX 9.1 RT Core path is active when BHS_HAVE_OPTIX is defined).
// If used in a translation unit that does NOT already define OptiX's global function table
// (e.g. standalone test without denoise_optix.cpp), define BHS_OPTIX_RT_DEFINE_FUNCTION_TABLE before including.

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <bhs/pilot.hpp>

#ifdef __linux__
#include <unistd.h>
#endif

#ifdef BHS_HAVE_OPTIX
#include <optix.h>
#ifdef BHS_OPTIX_RT_DEFINE_FUNCTION_TABLE
#include <optix_function_table_definition.h>
#endif
#include <optix_stubs.h>
#include <optix_stack_size.h>
#endif

namespace bhs::optix_debris {

#ifdef BHS_HAVE_OPTIX
using DebrisAabb = OptixAabb;
#else
struct DebrisAabb {
  float minX, minY, minZ, maxX, maxY, maxZ;
};
#endif

struct GpuDebrisConsts {
  double a, E, L, Q, r0, vr0, mu0, vmu0, phi0, t0, h0;
  int captured;
};

struct GpuDebrisState {
  double r, vr, mu, vmu, phi, tau, t, h;
  int captured;
};

namespace detail {

__device__ __forceinline__ double timelike_R(double r, double a, double E, double L, double Q) {
  const double A = E * (r * r + a * a) - a * L;
  const double D = r * r - 2.0 * r + a * a;
  const double B = L - a * E;
  return A * A - D * (r * r + B * B + Q);
}

__device__ __forceinline__ double timelike_dR(double r, double a, double E, double L, double Q) {
  const double A = E * (r * r + a * a) - a * L;
  const double D = r * r - 2.0 * r + a * a;
  const double B = L - a * E;
  const double K = r * r + B * B + Q;
  return 4.0 * r * E * A - (2.0 * r - 2.0) * K - D * 2.0 * r;
}

__device__ __forceinline__ double timelike_Mmu(double mu, double a, double E, double L, double Q) {
  const double s2 = 1.0 - mu * mu;
  return s2 * Q - a * a * (1.0 - E * E) * mu * mu * s2 - L * L * mu * mu;
}

__device__ __forceinline__ double timelike_dMmu(double mu, double a, double E, double L, double Q) {
  return -2.0 * mu * Q - a * a * (1.0 - E * E) * (2.0 * mu - 4.0 * mu * mu * mu) - 2.0 * L * L * mu;
}

__device__ __forceinline__ double timelike_dphi_dl(double r, double mu, double a, double E, double L) {
  const double om = fmax(1e-14, 1.0 - mu * mu);
  const double D = r * r - 2.0 * r + a * a;
  return -a * E + L / om + a * (E * (r * r + a * a) - a * L) / D;
}

__device__ __forceinline__ double timelike_dt_dl(double r, double mu, double a, double E, double L) {
  const double A = E * (r * r + a * a) - a * L;
  const double D = r * r - 2.0 * r + a * a;
  return -a * (a * E * (1.0 - mu * mu) - L) + (r * r + a * a) * A / D;
}

__device__ __forceinline__ void timelike_deriv(const double* s, double* d, double a, double E, double L, double Q) {
  const double Sig = s[0] * s[0] + a * a * s[2] * s[2];
  d[0] = s[1];
  d[1] = 0.5 * timelike_dR(s[0], a, E, L, Q);
  d[2] = s[3];
  d[3] = 0.5 * timelike_dMmu(s[2], a, E, L, Q);
  d[4] = timelike_dphi_dl(s[0], s[2], a, E, L);
  d[5] = Sig;
  d[6] = timelike_dt_dl(s[0], s[2], a, E, L);
}

__device__ __forceinline__ double dp45_timelike_step(const double* y, double h, double* yn,
                                                       double a, double E, double L, double Q,
                                                       double atol, double rtol) {
  double k1[7], k2[7], k3[7], k4[7], k5[7], k6[7], k7[7], t[7];
  timelike_deriv(y, k1, a, E, L, Q);
#pragma unroll
  for (int i = 0; i < 7; ++i) t[i] = y[i] + h * (1.0 / 5.0 * k1[i]);
  timelike_deriv(t, k2, a, E, L, Q);
#pragma unroll
  for (int i = 0; i < 7; ++i) t[i] = y[i] + h * (3.0 / 40.0 * k1[i] + 9.0 / 40.0 * k2[i]);
  timelike_deriv(t, k3, a, E, L, Q);
#pragma unroll
  for (int i = 0; i < 7; ++i) t[i] = y[i] + h * (44.0 / 45.0 * k1[i] - 56.0 / 15.0 * k2[i] + 32.0 / 9.0 * k3[i]);
  timelike_deriv(t, k4, a, E, L, Q);
#pragma unroll
  for (int i = 0; i < 7; ++i)
    t[i] = y[i] + h * (19372.0 / 6561.0 * k1[i] - 25360.0 / 2187.0 * k2[i] + 64448.0 / 6561.0 * k3[i] - 212.0 / 729.0 * k4[i]);
  timelike_deriv(t, k5, a, E, L, Q);
#pragma unroll
  for (int i = 0; i < 7; ++i)
    t[i] = y[i] + h * (9017.0 / 3168.0 * k1[i] - 355.0 / 33.0 * k2[i] + 46732.0 / 5247.0 * k3[i] + 49.0 / 176.0 * k4[i] - 5103.0 / 18656.0 * k5[i]);
  timelike_deriv(t, k6, a, E, L, Q);
#pragma unroll
  for (int i = 0; i < 7; ++i)
    yn[i] = y[i] + h * (35.0 / 384.0 * k1[i] + 500.0 / 1113.0 * k3[i] + 125.0 / 192.0 * k4[i] - 2187.0 / 6784.0 * k5[i] + 11.0 / 84.0 * k6[i]);
  timelike_deriv(yn, k7, a, E, L, Q);

  double err = 0.0;
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    const double e = h * (71.0 / 57600.0 * k1[i] - 71.0 / 16695.0 * k3[i] + 71.0 / 1920.0 * k4[i] -
                          17253.0 / 339200.0 * k5[i] + 22.0 / 525.0 * k6[i] - 1.0 / 40.0 * k7[i]);
    err = fmax(err, fabs(e) / (atol + rtol * fmax(fabs(y[i]), fabs(yn[i]))));
  }
  return err;
}

__device__ __forceinline__ double step_factor_d(double err) {
  if (err <= 0.0) return 5.0;
  return fmin(5.0, fmax(0.2, 0.9 * pow(err, -0.2)));
}

__global__ void k_reset_particles(const GpuDebrisConsts* __restrict__ consts,
                                  GpuDebrisState* __restrict__ state,
                                  int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const GpuDebrisConsts c = consts[i];
  state[i] = GpuDebrisState{c.r0, c.vr0, c.mu0, c.vmu0, c.phi0, 0.0, c.t0, c.h0, c.captured};
}

__global__ void k_advance_particles(const GpuDebrisConsts* __restrict__ consts,
                                    GpuDebrisState* __restrict__ state,
                                    float4* __restrict__ pos_inv2,
                                    float4* __restrict__ ucov,
                                    DebrisAabb* __restrict__ aabbs,
                                    int n,
                                    double target_t,
                                    double r_min,
                                    double r_max,
                                    double mu_max,
                                    double rad_rel) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;

  const GpuDebrisConsts c = consts[i];
  GpuDebrisState st = state[i];

  const double disc = 1.0 - c.a * c.a;
  const double r_plus = disc >= 0.0 ? 1.0 + sqrt(disc) : 0.0;
  const double t_tol = 1e-9 * fmax(1.0, fabs(target_t));

  if (!st.captured && target_t - st.t > t_tol) {
    double y[7] = {st.r, st.vr, st.mu, st.vmu, st.phi, st.tau, st.t};
    double h = st.h;
    int cap = st.captured;
    int nan_rej = 0;
    constexpr double atol = 1e-11, rtol = 1e-10;

    for (int it = 0; it < 200000; ++it) {
      const double rem_t = target_t - y[6];
      if (rem_t <= t_tol) break;
      const double dt_rate = fmax(timelike_dt_dl(y[0], y[2], c.a, c.E, c.L), 1e-12);
      const double dlam_rem = rem_t / dt_rate;
      // Half-step approach when far from target_t prevents overshoot during rapid infall, matching debris.hpp's secant schedule.
      double hh = h;
      if (rem_t > 100.0 * t_tol) {
        hh = fmin(hh, 0.5 * dlam_rem);
      } else {
        hh = fmin(hh, dlam_rem);
      }
      hh = fmax(hh, 1e-14);

      double yn[7];
      const double err = dp45_timelike_step(y, hh, yn, c.a, c.E, c.L, c.Q, atol, rtol);
      if (!isfinite(err) || err > 1.0) {
        if (!isfinite(err) && ++nan_rej > 40) {
          cap = 1;
          break;
        }
        h = fmax(hh * (isfinite(err) ? step_factor_d(err) : 0.2), 1e-14);
        continue;
      }
      yn[1] = copysign(sqrt(fmax(timelike_R(yn[0], c.a, c.E, c.L, c.Q), 0.0)), yn[1]);
      yn[3] = copysign(sqrt(fmax(timelike_Mmu(yn[2], c.a, c.E, c.L, c.Q), 0.0)), yn[3]);
#pragma unroll
      for (int k = 0; k < 7; ++k) y[k] = yn[k];
      h = fmax(hh * step_factor_d(err), 1e-12);
      if (y[0] < r_plus + 1e-3) {
        cap = 1;
        break;
      }
    }

    st.r = y[0];
    st.vr = y[1];
    st.mu = y[2];
    st.vmu = y[3];
    st.phi = y[4];
    st.tau = y[5];
    st.t = y[6];
    st.h = h;
    st.captured = cap;
    state[i] = st;
  }

  const bool active = (!st.captured) && (st.r > r_min) && (st.r < r_max) && (fabs(st.mu) <= mu_max) && isfinite(st.r) && isfinite(st.mu) && isfinite(st.phi);
  if (!active) {
    pos_inv2[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    ucov[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    // Degenerate AABB (minX > maxX): ignored by OptiX BVH builder.
    aabbs[i] = DebrisAabb{1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f};
    return;
  }

  const double mu_clamped = fmin(1.0, fmax(-1.0, st.mu));
  const double sin_th = sqrt(fmax(0.0, 1.0 - mu_clamped * mu_clamped));
  const double sin_th_safe = sqrt(fmax(1e-28, 1.0 - mu_clamped * mu_clamped));
  const double Delta = st.r * st.r - 2.0 * st.r + c.a * c.a;

  const double x = st.r * sin_th * cos(st.phi);
  const double y = st.r * sin_th * sin(st.phi);
  const double z = st.r * mu_clamped;

  const double sig = fmax(0.02, rad_rel * st.r);
  const double r_sup = 3.0 * sig;
  const double inv_2sig2 = 1.0 / (2.0 * sig * sig);

  const double u_t = -c.E;
  const double u_r = (Delta > 1e-14) ? (st.vr / Delta) : 0.0;
  const double u_th = -st.vmu / sin_th_safe;
  const double u_ph = c.L;

  const float fx = float(x), fy = float(y), fz = float(z), fr = float(r_sup);
  pos_inv2[i] = make_float4(fx, fy, fz, float(inv_2sig2));
  ucov[i] = make_float4(float(u_t), float(u_r), float(u_th), float(u_ph));
  aabbs[i] = DebrisAabb{fx - fr, fy - fr, fz - fr, fx + fr, fy + fr, fz + fr};
}

}  // namespace detail

class GpuDebrisSim {
 public:
  GpuDebrisConsts* d_consts = nullptr;
  GpuDebrisState* d_state = nullptr;
  float4* d_pos_inv2 = nullptr;
  float4* d_ucov = nullptr;
  DebrisAabb* d_aabbs = nullptr;
  size_t count = 0;
  size_t capacity = 0;
  double current_t = 0.0;

  GpuDebrisSim() = default;
  ~GpuDebrisSim() { release(); }
  GpuDebrisSim(const GpuDebrisSim&) = delete;
  GpuDebrisSim& operator=(const GpuDebrisSim&) = delete;

  void release() {
    if (d_consts) { cudaFree(d_consts); d_consts = nullptr; }
    if (d_state) { cudaFree(d_state); d_state = nullptr; }
    if (d_pos_inv2) { cudaFree(d_pos_inv2); d_pos_inv2 = nullptr; }
    if (d_ucov) { cudaFree(d_ucov); d_ucov = nullptr; }
    if (d_aabbs) { cudaFree(d_aabbs); d_aabbs = nullptr; }
    count = 0;
    capacity = 0;
    current_t = 0.0;
  }

  static GpuDebrisConsts extract_consts(const bhs::pilot::Pilot& p) {
    const auto st = p.state();
    const auto& c = p.consts();
    const auto z = bhs::pilot::zamo(c.a, st.r, st.theta);
    const double gam = 1.0 / std::sqrt(std::max(1e-30, 1.0 - dot(st.beta, st.beta)));
    const double pr = gam * st.beta.x * std::sqrt(z.Sigma / z.Delta);
    const double pth = gam * st.beta.y * std::sqrt(z.Sigma);
    const double vr = z.Delta * pr;
    const double vmu = -std::sin(st.theta) * pth;
    const double mu = std::cos(st.theta);
    const double h0 = 0.02 / std::max(1.0, st.r);
    return GpuDebrisConsts{c.a, c.E, c.L, c.Q, st.r, vr, mu, vmu, st.phi, st.t, h0, p.captured() ? 1 : 0};
  }

  bool ensure_capacity(size_t n, std::string& err) {
    if (n <= capacity) return true;
    release();
    const size_t alloc_n = std::max<size_t>(1, n);
    auto ck = [&](cudaError_t e, const char* what) -> bool {
      if (e == cudaSuccess) return true;
      err = std::string("GpuDebrisSim ") + what + ": " + cudaGetErrorString(e);
      release();
      return false;
    };
    if (!ck(cudaMalloc(&d_consts, alloc_n * sizeof(GpuDebrisConsts)), "cudaMalloc(d_consts)")) return false;
    if (!ck(cudaMalloc(&d_state, alloc_n * sizeof(GpuDebrisState)), "cudaMalloc(d_state)")) return false;
    if (!ck(cudaMalloc(&d_pos_inv2, alloc_n * sizeof(float4)), "cudaMalloc(d_pos_inv2)")) return false;
    if (!ck(cudaMalloc(&d_ucov, alloc_n * sizeof(float4)), "cudaMalloc(d_ucov)")) return false;
    if (!ck(cudaMalloc(&d_aabbs, alloc_n * sizeof(DebrisAabb)), "cudaMalloc(d_aabbs)")) return false;
    capacity = alloc_n;
    return true;
  }

  bool upload_initial(const std::vector<GpuDebrisConsts>& h_consts, std::string& err) {
    if (!ensure_capacity(h_consts.size(), err)) return false;
    count = h_consts.size();
    current_t = h_consts.empty() ? 0.0 : h_consts[0].t0;
    if (count == 0) return true;
    std::vector<GpuDebrisState> h_state(count);
    for (size_t i = 0; i < count; ++i) {
      const auto& c = h_consts[i];
      h_state[i] = GpuDebrisState{c.r0, c.vr0, c.mu0, c.vmu0, c.phi0, 0.0, c.t0, c.h0, c.captured};
    }
    cudaError_t e = cudaMemcpy(d_consts, h_consts.data(), count * sizeof(GpuDebrisConsts), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { err = std::string("upload_initial(consts): ") + cudaGetErrorString(e); return false; }
    e = cudaMemcpy(d_state, h_state.data(), count * sizeof(GpuDebrisState), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { err = std::string("upload_initial(state): ") + cudaGetErrorString(e); return false; }
    return true;
  }

  bool upload_initial(const std::vector<bhs::pilot::Pilot>& cloud, std::string& err) {
    std::vector<GpuDebrisConsts> h_consts;
    h_consts.reserve(cloud.size());
    for (const auto& p : cloud) h_consts.push_back(extract_consts(p));
    return upload_initial(h_consts, err);
  }

  bool reset(std::string& err, cudaStream_t stream = 0) {
    if (count == 0) { current_t = 0.0; return true; }
    const int blocks = int((count + 127) / 128);
    detail::k_reset_particles<<<blocks, 128, 0, stream>>>(d_consts, d_state, int(count));
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { err = std::string("k_reset_particles: ") + cudaGetErrorString(e); return false; }
    current_t = 0.0;
    return true;
  }

  bool advance(double target_t, double r_min, double r_max, double mu_max, double rad_at_10M, std::string& err, cudaStream_t stream = 0) {
    if (target_t < current_t - 1e-9) {
      if (!reset(err, stream)) return false;
    }
    if (count == 0) { current_t = target_t; return true; }
    const double rad_rel = (rad_at_10M > 0.0) ? (rad_at_10M / 10.0) : 0.018;
    const int blocks = int((count + 127) / 128);
    detail::k_advance_particles<<<blocks, 128, 0, stream>>>(
        d_consts, d_state, d_pos_inv2, d_ucov, d_aabbs, int(count),
        target_t, r_min, r_max, mu_max, rad_rel);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { err = std::string("k_advance_particles: ") + cudaGetErrorString(e); return false; }
    current_t = target_t;
    return true;
  }
};

inline bool advance_particles_gpu(const GpuDebrisConsts* d_consts,
                                  GpuDebrisState* d_state,
                                  float4* d_pos_inv2,
                                  float4* d_ucov,
                                  DebrisAabb* d_aabbs,
                                  int n_particles,
                                  double target_t,
                                  double r_min,
                                  double r_max,
                                  double mu_max,
                                  double rad_at_10M,
                                  std::string& err,
                                  cudaStream_t stream = 0) {
  if (n_particles <= 0) return true;
  const double rad_rel = (rad_at_10M > 0.0) ? (rad_at_10M / 10.0) : 0.018;
  const int blocks = (n_particles + 127) / 128;
  detail::k_advance_particles<<<blocks, 128, 0, stream>>>(
      d_consts, d_state, d_pos_inv2, d_ucov, d_aabbs, n_particles,
      target_t, r_min, r_max, mu_max, rad_rel);
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) { err = std::string("advance_particles_gpu: ") + cudaGetErrorString(e); return false; }
  return true;
}

inline bool advance_particles_gpu(GpuDebrisSim& sim,
                                  double target_t,
                                  double r_min,
                                  double r_max,
                                  double mu_max,
                                  double rad_at_10M,
                                  std::string& err,
                                  cudaStream_t stream = 0) {
  return sim.advance(target_t, r_min, r_max, mu_max, rad_at_10M, err, stream);
}

#ifdef BHS_HAVE_OPTIX

// Must match optix_debris_rt_dev.cu::DebrisRayParams byte-for-byte.
struct DebrisRayParams {
  OptixTraversableHandle handle;
  const float4* part_pos;
  const float4* part_vel;
  const int* active_quads;
  double* out_irad;
  float2* out_sky_uv;
  unsigned char* out_sky_ok;
  int* out_steps;

  double a, dist, theta, phi, tan_half, aspect;
  double tol, phi_atol, l_min, r_far, r_tail;
  double bx, by, bz;
  double fwd[3], right[3], up[3];

  double z_s, z_mu, z_alpha, z_omega, z_varpi, z_rsd, z_sS, z_sig;

  double d_rmin, d_rmax, d_mumax, d_gain;

  int w, h;
  int n_active_quads;
  int max_steps;
  int prec;
  int nodoppler;
  int use_sky;
  int sample_k;
  unsigned int seed;
};

struct DebrisShadeParams {
  const double* irad;
  const float2* sky_uv;
  const unsigned char* sky_ok;
  const int* steps;
  const int* active_quads;
  int n_active_quads;
  int w, h;
  int use_sky, sky_raw, ldr, max_steps;
  double s_lo, s_hi, sky_exposure, clamp_lum;
  cudaTextureObject_t sky;
  float4* accum;
  float4* alb;
  unsigned long long* stats;
};

struct DebrisRenderConfig {
  int w = 0, h = 0;
  const int* active_quads = nullptr;
  int n_active_quads = 0;
  int sample_k = 0;
  uint32_t seed = 1;

  double a = 0.0, dist = 40.0, theta = 1.0, phi = 0.0, tan_half = 0.36, aspect = 1.7777778;
  double tol = 1e-8, phi_atol = 0.0, l_min = 1e-4, r_far = 1e6, r_tail = 1000.0;
  int max_steps = 200000, prec = 1, nodoppler = 0;

  double bx = 0.0, by = 0.0, bz = 0.0;
  double fwd[3] = {-1.0, 0.0, 0.0};
  double right[3] = {0.0, 0.0, 1.0};
  double up[3] = {0.0, -1.0, 0.0};

  double d_rmin = 2.0, d_rmax = 60.0, d_mumax = 1.0, d_gain = 1.0;
  double s_lo = -5.0, s_hi = 1.0;

  int use_sky = 0, sky_raw = 0, ldr = 0;
  double sky_exposure = 1.0, clamp_lum = 0.0;
  cudaTextureObject_t sky = 0;

  float4* accum = nullptr;
  float4* alb = nullptr;
  unsigned long long* stats = nullptr;
};

namespace detail {

__device__ __forceinline__ double3 debris_sph_rgb(double I, double lo, double hi) {
  const double x = fmin(1.0, fmax(0.0, (log10(fmax(I, 1e-300)) - lo) / (hi - lo)));
  const double r = fmin(1.0, 2.0 * x), g = fmin(1.0, fmax(0.0, 2.0 * x - 0.5)), b = fmin(1.0, fmax(0.0, 2.0 * x - 1.0));
  return make_double3(pow(r, 2.2), pow(g, 2.2), pow(b, 2.2));
}

// Mirrors render.cu::kernel's 2x2 quad layout so tex2DGrad sky derivatives and warp stats are bit-compatible.
__global__ void k_debris_shade(const DebrisShadeParams p) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int lq = lane & 3, lx = lq & 1, ly = lq >> 1, quad = lane >> 2;
  int px, py;
  if (p.active_quads) {
    const int q_global = blockIdx.x * 32 + (tid >> 2);
    if (q_global < p.n_active_quads) {
      const int qidx = p.active_quads[q_global];
      const int qx_n = (p.w + 1) / 2;
      px = (qidx % qx_n) * 2 + lx;
      py = (qidx / qx_n) * 2 + ly;
    } else {
      px = p.w;
      py = p.h;
    }
  } else {
    const int tilesx = (p.w + 15) / 16;
    const int bx = blockIdx.x % tilesx, by = blockIdx.x / tilesx;
    px = bx * 16 + (warp & 1) * 8 + (quad & 3) * 2 + lx;
    py = by * 8 + (warp >> 1) * 4 + (quad >> 2) * 2 + ly;
  }
  const bool inside = px < p.w && py < p.h;
  const size_t pix = inside ? (size_t(py) * size_t(p.w) + size_t(px)) : 0;

  const double irad = inside ? p.irad[pix] : 0.0;
  const float2 uv = inside ? p.sky_uv[pix] : make_float2(0.0f, 0.0f);
  const bool sky_ok = inside && (p.sky_ok[pix] != 0);
  const int steps = (inside && p.steps) ? p.steps[pix] : 0;

  double3 base = inside ? debris_sph_rgb(irad, p.s_lo, p.s_hi) : make_double3(0.0, 0.0, 0.0);
  double3 col = base;

  __syncwarp();
  if (p.use_sky) {
    const unsigned full = 0xffffffffu;
    const float u = uv.x, v = uv.y;
    const float uH = __shfl_xor_sync(full, u, 1), vH = __shfl_xor_sync(full, v, 1);
    const float uV = __shfl_xor_sync(full, u, 2), vV = __shfl_xor_sync(full, v, 2);
    const int okH = __shfl_xor_sync(full, int(sky_ok), 1);
    const int okV = __shfl_xor_sync(full, int(sky_ok), 2);
    if (sky_ok) {
      const float sx = lx ? -1.0f : 1.0f, sy = ly ? -1.0f : 1.0f;
      auto wrap = [](float d) { return d - rintf(d); };
      const float2 gx = okH ? make_float2(sx * wrap(uH - u), sx * (vH - v)) : make_float2(0.0f, 0.0f);
      const float2 gy = okV ? make_float2(sy * wrap(uV - u), sy * (vV - v)) : make_float2(0.0f, 0.0f);
      const float4 s = p.sky_raw ? tex2DLod<float4>(p.sky, u, v, 0.0f) : tex2DGrad<float4>(p.sky, u, v, gx, gy);
      col = (base.x == 0.0 && base.y == 0.0 && base.z == 0.0)
                ? make_double3(p.sky_exposure * s.x, p.sky_exposure * s.y, p.sky_exposure * s.z)
                : make_double3(base.x + p.sky_exposure * s.x, base.y + p.sky_exposure * s.y, base.z + p.sky_exposure * s.z);
    }
  }

  if (p.stats && inside && steps >= p.max_steps) {
    atomicAdd(&p.stats[5], 1ull);
    atomicMax(&p.stats[4], static_cast<unsigned long long>(pix) + 1ull);
  }
  if (p.stats) {
    const int wm = __reduce_max_sync(0xffffffffu, steps);
    const int ws = __reduce_add_sync(0xffffffffu, steps);
    if (lane == 0) {
      atomicAdd(&p.stats[0], static_cast<unsigned long long>(ws));
      atomicAdd(&p.stats[1], static_cast<unsigned long long>(wm) * 32ull);
      atomicMax(&p.stats[2], static_cast<unsigned long long>(wm));
    }
  }
  if (!inside) return;

  if (!(isfinite(col.x) && isfinite(col.y) && isfinite(col.z))) {
    col = make_double3(0.0, 0.0, 0.0);
    if (p.stats) atomicAdd(&p.stats[3], 1ull);
  }
  double L = 0.2126 * col.x + 0.7152 * col.y + 0.0722 * col.z;
  if (p.clamp_lum > 0.0 && L > p.clamp_lum) {
    const double s = p.clamp_lum / L;
    col.x *= s;
    col.y *= s;
    col.z *= s;
    L = p.clamp_lum;
  }
  if (p.alb) {
    const double m = fmax(col.x, fmax(col.y, col.z));
    const float k = m > 1e-6 ? float(1.0 / m) : 0.0f;
    float4& al = p.alb[pix];
    al.x += float(col.x) * k;
    al.y += float(col.y) * k;
    al.z += float(col.z) * k;
  }
  if (p.ldr) {
    const double t = 1.0 / (1.0 + L);
    col.x *= t;
    col.y *= t;
    col.z *= t;
  }
  float4& acc = p.accum[pix];
  acc.x += float(col.x);
  acc.y += float(col.y);
  acc.z += float(col.z);
}

template <typename T>
struct SbtRecord {
  __align__(OPTIX_SBT_RECORD_ALIGNMENT) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
  T data;
};
struct EmptySbtData {};

inline void optix_log_cb(unsigned int level, const char* tag, const char* msg, void*) {
  if (level <= 2) std::fprintf(stderr, "[OptiX-Debris %u][%s] %s\n", level, tag ? tag : "", msg ? msg : "");
}

inline std::string resolve_module_path(const std::string& explicit_path) {
  auto file_ok = [](const std::string& p) {
    if (p.empty()) return false;
    std::ifstream ifs(p, std::ios::binary);
    return ifs.good();
  };
  if (file_ok(explicit_path)) return explicit_path;
  if (const char* env_ptx = std::getenv("BHS_OPTIX_DEBRIS_PTX")) {
    if (file_ok(env_ptx)) return std::string(env_ptx);
  }
  if (const char* env_ir = std::getenv("BHS_OPTIX_DEBRIS_IR")) {
    if (file_ok(env_ir)) return std::string(env_ir);
  }
#ifdef BHS_OPTIX_DEBRIS_PTX
  if (file_ok(BHS_OPTIX_DEBRIS_PTX)) return std::string(BHS_OPTIX_DEBRIS_PTX);
#endif
#ifdef OPTIX_DEBRIS_PTX_PATH
  if (file_ok(OPTIX_DEBRIS_PTX_PATH)) return std::string(OPTIX_DEBRIS_PTX_PATH);
#endif
#ifdef __linux__
  char exe_buf[4096];
  const ssize_t len = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
  if (len > 0) {
    exe_buf[len] = '\0';
    std::string dir(exe_buf);
    const size_t slash = dir.rfind('/');
    if (slash != std::string::npos) {
      dir.resize(slash);
      for (const char* name : {"optix_debris_rt_dev.optixir", "optix_debris_rt_dev.ptx"}) {
        const std::string cand = dir + "/" + name;
        if (file_ok(cand)) return cand;
      }
    }
  }
#endif
  for (const char* name : {"optix_debris_rt_dev.optixir", "optix_debris_rt_dev.ptx"}) {
    if (file_ok(name)) return std::string(name);
  }
  return {};
}

}  // namespace detail

class OptixDebrisRT {
 public:
  OptixDebrisRT() = default;
  ~OptixDebrisRT() { release(); }
  OptixDebrisRT(const OptixDebrisRT&) = delete;
  OptixDebrisRT& operator=(const OptixDebrisRT&) = delete;

  bool is_initialized() const { return inited_; }
  OptixTraversableHandle gas_handle() const { return gas_handle_; }
  size_t bvh_bytes() const { return active_bvh_bytes_; }

  void release() {
    if (pipe_) { optixPipelineDestroy(pipe_); pipe_ = nullptr; }
    if (rg_pg_) { optixProgramGroupDestroy(rg_pg_); rg_pg_ = nullptr; }
    if (ms_pg_) { optixProgramGroupDestroy(ms_pg_); ms_pg_ = nullptr; }
    if (hg_pg_) { optixProgramGroupDestroy(hg_pg_); hg_pg_ = nullptr; }
    if (mod_) { optixModuleDestroy(mod_); mod_ = nullptr; }
    if (ctx_) { optixDeviceContextDestroy(ctx_); ctx_ = nullptr; }

    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    cf(d_rg_); cf(d_ms_); cf(d_hg_);
    cf(d_lp_);
    cf(d_temp_); cf(d_bvh_raw_); cf(d_bvh_); cf(d_compacted_size_);
    cf(d_out_irad_); cf(d_out_sky_uv_); cf(d_out_sky_ok_); cf(d_out_steps_);

    temp_cap_ = bvh_raw_cap_ = bvh_cap_ = pix_cap_ = 0;
    active_bvh_bytes_ = 0;
    gas_handle_ = 0;
    inited_ = false;
  }

  bool ensure_init(std::string& err, const std::string& module_path = {}) {
    if (inited_) return true;

    if (cudaFree(nullptr) != cudaSuccess) {
      err = "OptixDebrisRT: CUDA context unavailable";
      return false;
    }

    const std::string resolved = detail::resolve_module_path(module_path);
    if (resolved.empty()) {
      err = "OptixDebrisRT: cannot locate optix_debris_rt_dev.optixir/.ptx (set BHS_OPTIX_DEBRIS_PTX or pass path)";
      return false;
    }
    std::ifstream ifs(resolved, std::ios::binary);
    if (!ifs) {
      err = "OptixDebrisRT: cannot open device module: " + resolved;
      return false;
    }
    std::string code((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (code.empty()) {
      err = "OptixDebrisRT: empty device module: " + resolved;
      return false;
    }

    auto ck_optix = [&](OptixResult r, const char* what, const char* log_str = nullptr) -> bool {
      if (r == OPTIX_SUCCESS) return true;
      err = std::string("OptixDebrisRT ") + what + ": " + optixGetErrorName(r);
      if (log_str && log_str[0] != '\0') err += std::string(" | log: ") + log_str;
      release();
      return false;
    };
    auto ck_cuda = [&](cudaError_t e, const char* what) -> bool {
      if (e == cudaSuccess) return true;
      err = std::string("OptixDebrisRT ") + what + ": " + cudaGetErrorString(e);
      release();
      return false;
    };

    if (!ck_optix(optixInit(), "optixInit")) return false;
    OptixDeviceContextOptions ctx_opts{};
    ctx_opts.logCallbackFunction = &detail::optix_log_cb;
    ctx_opts.logCallbackLevel = 2;
    if (!ck_optix(optixDeviceContextCreate(nullptr, &ctx_opts, &ctx_), "optixDeviceContextCreate")) return false;

    OptixModuleCompileOptions mco{};
    mco.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
    mco.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;

    OptixPipelineCompileOptions pco{};
    pco.usesMotionBlur = 0;
    pco.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    pco.numPayloadValues = 8;
    pco.numAttributeValues = 1;
    pco.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    pco.pipelineLaunchParamsVariableName = "params";
    pco.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM;

    char log[8192] = {};
    size_t log_sz = sizeof(log);
    if (!ck_optix(optixModuleCreate(ctx_, &mco, &pco, code.data(), code.size(), log, &log_sz, &mod_),
                  "optixModuleCreate", log)) {
      return false;
    }

    OptixProgramGroupOptions pgo{};
    OptixProgramGroupDesc rg_desc{};
    rg_desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    rg_desc.raygen.module = mod_;
    rg_desc.raygen.entryFunctionName = "__raygen__debris_kerr";

    OptixProgramGroupDesc ms_desc{};
    ms_desc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    ms_desc.miss.module = mod_;
    ms_desc.miss.entryFunctionName = "__miss__debris_kerr";

    OptixProgramGroupDesc hg_desc{};
    hg_desc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hg_desc.hitgroup.moduleIS = mod_;
    hg_desc.hitgroup.entryFunctionNameIS = "__intersection__debris_gauss";
    hg_desc.hitgroup.moduleAH = mod_;
    hg_desc.hitgroup.entryFunctionNameAH = "__anyhit__debris_gauss";

    log_sz = sizeof(log);
    if (!ck_optix(optixProgramGroupCreate(ctx_, &rg_desc, 1, &pgo, log, &log_sz, &rg_pg_), "optixProgramGroupCreate(RG)", log)) return false;
    log_sz = sizeof(log);
    if (!ck_optix(optixProgramGroupCreate(ctx_, &ms_desc, 1, &pgo, log, &log_sz, &ms_pg_), "optixProgramGroupCreate(MS)", log)) return false;
    log_sz = sizeof(log);
    if (!ck_optix(optixProgramGroupCreate(ctx_, &hg_desc, 1, &pgo, log, &log_sz, &hg_pg_), "optixProgramGroupCreate(HG)", log)) return false;

    OptixProgramGroup pgs[3] = {rg_pg_, ms_pg_, hg_pg_};
    OptixPipelineLinkOptions plo{};
    plo.maxTraceDepth = 1;
    log_sz = sizeof(log);
    if (!ck_optix(optixPipelineCreate(ctx_, &pco, &plo, pgs, 3, log, &log_sz, &pipe_), "optixPipelineCreate", log)) return false;

    OptixStackSizes stack_sizes{};
    for (OptixProgramGroup pg : pgs) {
      if (!ck_optix(optixUtilAccumulateStackSizes(pg, &stack_sizes, pipe_), "optixUtilAccumulateStackSizes")) return false;
    }
    unsigned int dc_trav = 0, dc_state = 0, cc_stack = 0;
    if (!ck_optix(optixUtilComputeStackSizes(&stack_sizes, 1, 0, 0, &dc_trav, &dc_state, &cc_stack), "optixUtilComputeStackSizes")) return false;
    if (!ck_optix(optixPipelineSetStackSize(pipe_, dc_trav, dc_state, cc_stack, 1), "optixPipelineSetStackSize")) return false;

    detail::SbtRecord<detail::EmptySbtData> h_rg{}, h_ms{}, h_hg{};
    if (!ck_optix(optixSbtRecordPackHeader(rg_pg_, &h_rg), "optixSbtRecordPackHeader(RG)")) return false;
    if (!ck_optix(optixSbtRecordPackHeader(ms_pg_, &h_ms), "optixSbtRecordPackHeader(MS)")) return false;
    if (!ck_optix(optixSbtRecordPackHeader(hg_pg_, &h_hg), "optixSbtRecordPackHeader(HG)")) return false;

    if (!ck_cuda(cudaMalloc(&d_rg_, sizeof(h_rg)), "cudaMalloc(SBT RG)")) return false;
    if (!ck_cuda(cudaMalloc(&d_ms_, sizeof(h_ms)), "cudaMalloc(SBT MS)")) return false;
    if (!ck_cuda(cudaMalloc(&d_hg_, sizeof(h_hg)), "cudaMalloc(SBT HG)")) return false;
    if (!ck_cuda(cudaMalloc(&d_lp_, sizeof(DebrisRayParams)), "cudaMalloc(DebrisRayParams)")) return false;
    if (!ck_cuda(cudaMalloc(&d_compacted_size_, sizeof(size_t)), "cudaMalloc(compacted_size)")) return false;

    if (!ck_cuda(cudaMemcpy(d_rg_, &h_rg, sizeof(h_rg), cudaMemcpyHostToDevice), "cudaMemcpy(SBT RG)")) return false;
    if (!ck_cuda(cudaMemcpy(d_ms_, &h_ms, sizeof(h_ms), cudaMemcpyHostToDevice), "cudaMemcpy(SBT MS)")) return false;
    if (!ck_cuda(cudaMemcpy(d_hg_, &h_hg, sizeof(h_hg), cudaMemcpyHostToDevice), "cudaMemcpy(SBT HG)")) return false;

    sbt_ = {};
    sbt_.raygenRecord = reinterpret_cast<CUdeviceptr>(d_rg_);
    sbt_.missRecordBase = reinterpret_cast<CUdeviceptr>(d_ms_);
    sbt_.missRecordStrideInBytes = sizeof(h_ms);
    sbt_.missRecordCount = 1;
    sbt_.hitgroupRecordBase = reinterpret_cast<CUdeviceptr>(d_hg_);
    sbt_.hitgroupRecordStrideInBytes = sizeof(h_hg);
    sbt_.hitgroupRecordCount = 1;

    inited_ = true;
    return true;
  }

  bool build_bvh(const OptixAabb* d_aabbs, unsigned int num_primitives, std::string& err, cudaStream_t stream = 0) {
    if (!ensure_init(err)) return false;
    if (num_primitives == 0 || !d_aabbs) {
      gas_handle_ = 0;
      active_bvh_bytes_ = 0;
      return true;
    }

    auto ck_optix = [&](OptixResult r, const char* what) -> bool {
      if (r == OPTIX_SUCCESS) return true;
      err = std::string("OptixDebrisRT ") + what + ": " + optixGetErrorName(r);
      return false;
    };
    auto ck_cuda = [&](cudaError_t e, const char* what) -> bool {
      if (e == cudaSuccess) return true;
      err = std::string("OptixDebrisRT ") + what + ": " + cudaGetErrorString(e);
      return false;
    };

    const CUdeviceptr d_aabb_ptr = reinterpret_cast<CUdeviceptr>(d_aabbs);
    const unsigned int geom_flags = OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;

    OptixBuildInput bi{};
    bi.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
    bi.customPrimitiveArray.aabbBuffers = &d_aabb_ptr;
    bi.customPrimitiveArray.numPrimitives = num_primitives;
    bi.customPrimitiveArray.strideInBytes = sizeof(OptixAabb);
    bi.customPrimitiveArray.flags = &geom_flags;
    bi.customPrimitiveArray.numSbtRecords = 1;

    OptixAccelBuildOptions accel_opts{};
    accel_opts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    accel_opts.operation = OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes sizes{};
    if (!ck_optix(optixAccelComputeMemoryUsage(ctx_, &accel_opts, &bi, 1, &sizes), "optixAccelComputeMemoryUsage")) return false;

    if (sizes.tempSizeInBytes > temp_cap_) {
      if (d_temp_) { cudaFree(d_temp_); d_temp_ = nullptr; }
      if (!ck_cuda(cudaMalloc(&d_temp_, sizes.tempSizeInBytes), "cudaMalloc(bvh_temp)")) return false;
      temp_cap_ = sizes.tempSizeInBytes;
    }
    if (sizes.outputSizeInBytes > bvh_raw_cap_) {
      if (d_bvh_raw_) { cudaFree(d_bvh_raw_); d_bvh_raw_ = nullptr; }
      if (!ck_cuda(cudaMalloc(&d_bvh_raw_, sizes.outputSizeInBytes), "cudaMalloc(bvh_raw)")) return false;
      bvh_raw_cap_ = sizes.outputSizeInBytes;
    }

    OptixAccelEmitDesc emit{};
    emit.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
    emit.result = reinterpret_cast<CUdeviceptr>(d_compacted_size_);

    OptixTraversableHandle raw_handle = 0;
    if (!ck_optix(optixAccelBuild(ctx_, stream, &accel_opts, &bi, 1,
                                  reinterpret_cast<CUdeviceptr>(d_temp_), sizes.tempSizeInBytes,
                                  reinterpret_cast<CUdeviceptr>(d_bvh_raw_), sizes.outputSizeInBytes,
                                  &raw_handle, &emit, 1),
                  "optixAccelBuild")) {
      return false;
    }

    size_t compacted_bytes = 0;
    if (!ck_cuda(cudaMemcpyAsync(&compacted_bytes, d_compacted_size_, sizeof(size_t), cudaMemcpyDeviceToHost, stream),
                 "cudaMemcpyAsync(compacted_size)")) {
      return false;
    }
    if (!ck_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(bvh_build)")) return false;

    if (compacted_bytes == 0) {
      gas_handle_ = 0;
      active_bvh_bytes_ = 0;
      return true;
    }
    if (compacted_bytes < sizes.outputSizeInBytes) {
      if (compacted_bytes > bvh_cap_) {
        if (d_bvh_) { cudaFree(d_bvh_); d_bvh_ = nullptr; }
        if (!ck_cuda(cudaMalloc(&d_bvh_, compacted_bytes), "cudaMalloc(bvh_compacted)")) return false;
        bvh_cap_ = compacted_bytes;
      }
      if (!ck_optix(optixAccelCompact(ctx_, stream, raw_handle, reinterpret_cast<CUdeviceptr>(d_bvh_), compacted_bytes, &gas_handle_),
                    "optixAccelCompact")) {
        return false;
      }
      active_bvh_bytes_ = compacted_bytes;
    } else {
      gas_handle_ = raw_handle;
      active_bvh_bytes_ = sizes.outputSizeInBytes;
    }
    return true;
  }

  bool render(const DebrisRenderConfig& cfg,
              const float4* d_part_pos,
              const float4* d_part_vel,
              std::string& err,
              cudaStream_t stream = 0) {
    if (!ensure_init(err)) return false;
    if (cfg.w <= 0 || cfg.h <= 0 || !cfg.accum) {
      err = "OptixDebrisRT render: invalid dimensions or null accum buffer";
      return false;
    }

    const size_t npix = size_t(cfg.w) * size_t(cfg.h);
    if (!ensure_pixel_buffers(npix, err)) return false;

    const int blocks = cfg.active_quads ? (cfg.n_active_quads + 31) / 32 : ((cfg.w + 15) / 16) * ((cfg.h + 7) / 8);
    if (blocks <= 0) return true;

    const double s = std::sin(cfg.theta), mu = std::cos(cfg.theta);
    const double Sigma = cfg.dist * cfg.dist + cfg.a * cfg.a * mu * mu;
    const double Delta = cfg.dist * cfg.dist - 2.0 * cfg.dist + cfg.a * cfg.a;
    const double rr = cfg.dist * cfg.dist + cfg.a * cfg.a;
    const double A = rr * rr - cfg.a * cfg.a * Delta * s * s;

    DebrisRayParams rp{};
    rp.handle = gas_handle_;
    rp.part_pos = d_part_pos;
    rp.part_vel = d_part_vel;
    rp.active_quads = cfg.active_quads;
    rp.out_irad = d_out_irad_;
    rp.out_sky_uv = d_out_sky_uv_;
    rp.out_sky_ok = d_out_sky_ok_;
    rp.out_steps = cfg.stats ? d_out_steps_ : nullptr;

    rp.a = cfg.a;
    rp.dist = cfg.dist;
    rp.theta = cfg.theta;
    rp.phi = cfg.phi;
    rp.tan_half = cfg.tan_half;
    rp.aspect = cfg.aspect;
    rp.tol = cfg.tol;
    rp.phi_atol = cfg.phi_atol;
    rp.l_min = cfg.l_min;
    rp.r_far = cfg.r_far;
    rp.r_tail = (cfg.r_tail > 0.0) ? std::max(cfg.r_tail, 10.0 * cfg.d_rmax) : 0.0;
    rp.bx = cfg.bx;
    rp.by = cfg.by;
    rp.bz = cfg.bz;
    for (int i = 0; i < 3; ++i) {
      rp.fwd[i] = cfg.fwd[i];
      rp.right[i] = cfg.right[i];
      rp.up[i] = cfg.up[i];
    }

    rp.z_s = s;
    rp.z_mu = mu;
    rp.z_alpha = std::sqrt(Sigma * Delta / A);
    rp.z_omega = 2.0 * cfg.a * cfg.dist / A;
    rp.z_varpi = std::sqrt(A / Sigma) * s;
    rp.z_rsd = std::sqrt(Sigma / Delta);
    rp.z_sS = std::sqrt(Sigma);
    rp.z_sig = std::max(1e-14, 1.0 - mu * mu);

    rp.d_rmin = cfg.d_rmin;
    rp.d_rmax = cfg.d_rmax;
    rp.d_mumax = cfg.d_mumax;
    rp.d_gain = cfg.d_gain;

    rp.w = cfg.w;
    rp.h = cfg.h;
    rp.n_active_quads = cfg.n_active_quads;
    rp.max_steps = cfg.max_steps;
    rp.prec = cfg.prec;
    rp.nodoppler = cfg.nodoppler;
    rp.use_sky = cfg.use_sky;
    rp.sample_k = cfg.sample_k;
    rp.seed = cfg.seed;

    const cudaError_t e_cp = cudaMemcpyAsync(d_lp_, &rp, sizeof(DebrisRayParams), cudaMemcpyHostToDevice, stream);
    if (e_cp != cudaSuccess) {
      err = std::string("OptixDebrisRT cudaMemcpyAsync(params): ") + cudaGetErrorString(e_cp);
      return false;
    }

    const unsigned int launch_w = cfg.active_quads ? static_cast<unsigned int>(cfg.n_active_quads * 4) : static_cast<unsigned int>(cfg.w);
    const unsigned int launch_h = cfg.active_quads ? 1u : static_cast<unsigned int>(cfg.h);
    const OptixResult r_launch = optixLaunch(pipe_, stream, reinterpret_cast<CUdeviceptr>(d_lp_), sizeof(DebrisRayParams), &sbt_, launch_w, launch_h, 1u);
    if (r_launch != OPTIX_SUCCESS) {
      err = std::string("OptixDebrisRT optixLaunch: ") + optixGetErrorName(r_launch);
      return false;
    }

    DebrisShadeParams sp{};
    sp.irad = d_out_irad_;
    sp.sky_uv = d_out_sky_uv_;
    sp.sky_ok = d_out_sky_ok_;
    sp.steps = cfg.stats ? d_out_steps_ : nullptr;
    sp.active_quads = cfg.active_quads;
    sp.n_active_quads = cfg.n_active_quads;
    sp.w = cfg.w;
    sp.h = cfg.h;
    sp.use_sky = cfg.use_sky;
    sp.sky_raw = cfg.sky_raw;
    sp.ldr = cfg.ldr;
    sp.max_steps = cfg.max_steps;
    sp.s_lo = cfg.s_lo;
    sp.s_hi = cfg.s_hi;
    sp.sky_exposure = cfg.sky_exposure;
    sp.clamp_lum = cfg.clamp_lum;
    sp.sky = cfg.sky;
    sp.accum = cfg.accum;
    sp.alb = cfg.alb;
    sp.stats = cfg.stats;

    detail::k_debris_shade<<<blocks, 128, 0, stream>>>(sp);
    const cudaError_t e_sh = cudaGetLastError();
    if (e_sh != cudaSuccess) {
      err = std::string("OptixDebrisRT k_debris_shade: ") + cudaGetErrorString(e_sh);
      return false;
    }
    return true;
  }

 private:
  bool ensure_pixel_buffers(size_t npix, std::string& err) {
    if (npix <= pix_cap_) return true;
    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    cf(d_out_irad_); cf(d_out_sky_uv_); cf(d_out_sky_ok_); cf(d_out_steps_);
    pix_cap_ = 0;
    auto ck = [&](cudaError_t e, const char* what) -> bool {
      if (e == cudaSuccess) return true;
      err = std::string("OptixDebrisRT ") + what + ": " + cudaGetErrorString(e);
      cf(d_out_irad_); cf(d_out_sky_uv_); cf(d_out_sky_ok_); cf(d_out_steps_);
      return false;
    };
    if (!ck(cudaMalloc(&d_out_irad_, npix * sizeof(double)), "cudaMalloc(out_irad)")) return false;
    if (!ck(cudaMalloc(&d_out_sky_uv_, npix * sizeof(float2)), "cudaMalloc(out_sky_uv)")) return false;
    if (!ck(cudaMalloc(&d_out_sky_ok_, npix * sizeof(unsigned char)), "cudaMalloc(out_sky_ok)")) return false;
    if (!ck(cudaMalloc(&d_out_steps_, npix * sizeof(int)), "cudaMalloc(out_steps)")) return false;
    pix_cap_ = npix;
    return true;
  }

  OptixDeviceContext ctx_ = nullptr;
  OptixModule mod_ = nullptr;
  OptixProgramGroup rg_pg_ = nullptr, ms_pg_ = nullptr, hg_pg_ = nullptr;
  OptixPipeline pipe_ = nullptr;
  OptixShaderBindingTable sbt_{};

  void *d_rg_ = nullptr, *d_ms_ = nullptr, *d_hg_ = nullptr;
  DebrisRayParams* d_lp_ = nullptr;

  void *d_temp_ = nullptr, *d_bvh_raw_ = nullptr, *d_bvh_ = nullptr;
  size_t* d_compacted_size_ = nullptr;
  size_t temp_cap_ = 0, bvh_raw_cap_ = 0, bvh_cap_ = 0, active_bvh_bytes_ = 0;
  OptixTraversableHandle gas_handle_ = 0;

  double* d_out_irad_ = nullptr;
  float2* d_out_sky_uv_ = nullptr;
  unsigned char* d_out_sky_ok_ = nullptr;
  int* d_out_steps_ = nullptr;
  size_t pix_cap_ = 0;

  bool inited_ = false;
};

#endif  // BHS_HAVE_OPTIX

}  // namespace bhs::optix_debris
