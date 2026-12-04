#pragma once
// Priority #3: Split-Phase Wavefront Kernel for Kerr-family ThinDisk tracing.
// Isolates raygen, geodesic stepping (k_wf_step), escape_tail (k_wf_tail), and shading (k_wf_shade)
// into separate low-register kernels connected by warp-compacted active-ray queues.
// Included by render.cu after KP, ThinDisk helpers, and bk::trace primitives.

namespace wf {

struct Buffers {
  int cap = 0;
  size_t s_cap = 0;  // capacity in bytes per y[i] / h state buffer
  // Geodesic state sized for actual sizeof(S) (float -> 4B, double/df64 -> 8B)
  void* y[6] = {};
  void* h = nullptr;
  double *L = nullptr, *Q = nullptr, *K = nullptr, *aL = nullptr;
  double *r_plus = nullptr, *r_far_eff = nullptr, *r_c = nullptr;
  float* dop = nullptr;
  int *fate = nullptr, *disk_hit = nullptr, *steps = nullptr, *rejects = nullptr, *nan_rej = nullptr;
  double *disk_r = nullptr, *disk_phi = nullptr, *vr = nullptr, *mu_end = nullptr, *phi_end = nullptr;
  int* pix_idx = nullptr;
  int *q_a = nullptr, *q_b = nullptr, *q_tail = nullptr;
  int *d_count = nullptr, *h_count = nullptr;  // 3 ints: [0],[1] ping-pong active, [2] tail

  void ensure(int n, size_t elem_bytes) {
    const size_t req_s = size_t(n) * elem_bytes;
    if (n <= cap && req_s <= s_cap) return;
    if (n > cap) {
      free_all();
      cap = n;
      s_cap = req_s;
      auto alloc = [&](auto*& ptr, size_t cnt) { CK(cudaMalloc(&ptr, cnt * sizeof(*ptr))); };
      for (int i = 0; i < 6; ++i) CK(cudaMalloc(&y[i], s_cap));
      CK(cudaMalloc(&h, s_cap));
      alloc(L, n); alloc(Q, n); alloc(K, n); alloc(aL, n);
      alloc(r_plus, n); alloc(r_far_eff, n); alloc(r_c, n);
      alloc(dop, n);
      alloc(fate, n); alloc(disk_hit, n); alloc(steps, n); alloc(rejects, n); alloc(nan_rej, n);
      alloc(disk_r, n); alloc(disk_phi, n); alloc(vr, n); alloc(mu_end, n); alloc(phi_end, n);
      alloc(pix_idx, n);
      alloc(q_a, n); alloc(q_b, n); alloc(q_tail, n);
      alloc(d_count, 3);
      CK(cudaMallocHost(&h_count, 3 * sizeof(int)));
    } else {
      // Ray count fits, but state scalar size grew (e.g. float 4B -> double/df64 8B)
      const size_t new_s_cap = size_t(cap) * elem_bytes;
      for (int i = 0; i < 6; ++i) {
        if (y[i]) { CK(cudaFree(y[i])); y[i] = nullptr; }
        CK(cudaMalloc(&y[i], new_s_cap));
      }
      if (h) { CK(cudaFree(h)); h = nullptr; }
      CK(cudaMalloc(&h, new_s_cap));
      s_cap = new_s_cap;
    }
  }

  void free_all() {
    if (!cap) return;
    for (int i = 0; i < 6; ++i) { cudaFree(y[i]); y[i] = nullptr; }
    cudaFree(h); h = nullptr;
    cudaFree(L); L = nullptr; cudaFree(Q); Q = nullptr; cudaFree(K); K = nullptr; cudaFree(aL); aL = nullptr;
    cudaFree(r_plus); r_plus = nullptr; cudaFree(r_far_eff); r_far_eff = nullptr; cudaFree(r_c); r_c = nullptr;
    cudaFree(dop); dop = nullptr;
    cudaFree(fate); fate = nullptr; cudaFree(disk_hit); disk_hit = nullptr; cudaFree(steps); steps = nullptr;
    cudaFree(rejects); rejects = nullptr; cudaFree(nan_rej); nan_rej = nullptr;
    cudaFree(disk_r); disk_r = nullptr; cudaFree(disk_phi); disk_phi = nullptr; cudaFree(vr); vr = nullptr;
    cudaFree(mu_end); mu_end = nullptr; cudaFree(phi_end); phi_end = nullptr;
    cudaFree(pix_idx); pix_idx = nullptr;
    cudaFree(q_a); q_a = nullptr; cudaFree(q_b); q_b = nullptr; cudaFree(q_tail); q_tail = nullptr;
    cudaFree(d_count); d_count = nullptr;
    if (h_count) cudaFreeHost(h_count);
    h_count = nullptr;
    cap = 0;
    s_cap = 0;
  }
};

template <class S>
__device__ __forceinline__ S ld_s(const void* ptr, int idx) {
  if constexpr (std::is_same<S, double>::value) return static_cast<const double*>(ptr)[idx];
  else if constexpr (std::is_same<S, float>::value) return static_cast<const float*>(ptr)[idx];
  else {
    const float2 v = static_cast<const float2*>(ptr)[idx];
    return S(v.x, v.y);
  }
}

template <class S>
__device__ __forceinline__ void st_s(void* ptr, int idx, S val) {
  if constexpr (std::is_same<S, double>::value) static_cast<double*>(ptr)[idx] = val;
  else if constexpr (std::is_same<S, float>::value) static_cast<float*>(ptr)[idx] = val;
  else static_cast<float2*>(ptr)[idx] = make_float2(val.hi, val.lo);
}

__device__ __forceinline__ void warp_push(bool active, int idx, int* q_out, int* d_cnt) {
  const unsigned mask = __ballot_sync(0xffffffffu, active);
  if (!active) return;
  const int lane = threadIdx.x & 31;
  const int leader = __ffs(mask) - 1;
  int base = 0;
  if (lane == leader) base = atomicAdd(d_cnt, __popc(mask));
  base = __shfl_sync(mask, base, leader);
  const int offset = __popc(mask & ((1u << lane) - 1));
  q_out[base + offset] = idx;
}

template <bool USE_SMEM>
struct Dp45Smem {
  float2 k[1];
};

template <>
struct Dp45Smem<true> {
  // 64 threads * 5 stages (k2..k6) * 6 components * sizeof(df64) = 15,360 bytes.
  // SoA [stage][comp][tx] gives conflict-free 64-bit shared memory loads/stores.
  float2 k[5][6][64];
};

// Dormand-Prince 5(4) step for pure df64 (S = df64, F = df64) staging k2..k6 in shared memory
// to eliminate local-memory register spills while preserving exact coefficients and error norm.
template <class M>
__device__ __forceinline__ bk::df64 dp45_step_df64_smem(
    const bk::Cn<bk::df64, M>& c, const bk::df64* y, bk::df64 h, bk::df64* yn,
    bk::df64* k1, bk::df64* k7, bk::df64 atol, bk::df64 rtol, bk::df64 atol_phi,
    float2 (&smem_k)[5][6][64]) {
  using F = bk::df64;
  const int tx = threadIdx.x;
  F t[6], ks[6];
  const F hf = h;

  auto st_k = [&](int st, const F* src) {
#pragma unroll
    for (int i = 0; i < 6; ++i) smem_k[st][i][tx] = make_float2(src[i].hi, src[i].lo);
  };
  auto ld_k = [&](int st, int i) {
    const float2 v = smem_k[st][i][tx];
    return F(v.x, v.y);
  };

  bk::deriv(y, k1, c);
#pragma unroll
  for (int i = 0; i < 6; ++i) t[i] = y[i] + F(hf * (F(1.0 / 5) * k1[i]));
  bk::deriv(t, ks, c);
  st_k(0, ks);

#pragma unroll
  for (int i = 0; i < 6; ++i) t[i] = y[i] + F(hf * (F(3.0 / 40) * k1[i] + F(9.0 / 40) * ld_k(0, i)));
  bk::deriv(t, ks, c);
  st_k(1, ks);

#pragma unroll
  for (int i = 0; i < 6; ++i) t[i] = y[i] + F(hf * (F(44.0 / 45) * k1[i] + F(-56.0 / 15) * ld_k(0, i) + F(32.0 / 9) * ld_k(1, i)));
  bk::deriv(t, ks, c);
  st_k(2, ks);

#pragma unroll
  for (int i = 0; i < 6; ++i)
    t[i] = y[i] + F(hf * (F(19372.0 / 6561) * k1[i] + F(-25360.0 / 2187) * ld_k(0, i) + F(64448.0 / 6561) * ld_k(1, i) + F(-212.0 / 729) * ld_k(2, i)));
  bk::deriv(t, ks, c);
  st_k(3, ks);

#pragma unroll
  for (int i = 0; i < 6; ++i)
    t[i] = y[i] + F(hf * (F(9017.0 / 3168) * k1[i] + F(-355.0 / 33) * ld_k(0, i) + F(46732.0 / 5247) * ld_k(1, i) + F(49.0 / 176) * ld_k(2, i) +
                          F(-5103.0 / 18656) * ld_k(3, i)));
  bk::deriv(t, ks, c);
  st_k(4, ks);

#pragma unroll
  for (int i = 0; i < 6; ++i)
    yn[i] = y[i] + F(hf * (F(35.0 / 384) * k1[i] + F(500.0 / 1113) * ld_k(1, i) + F(125.0 / 192) * ld_k(2, i) + F(-2187.0 / 6784) * ld_k(3, i) +
                           F(11.0 / 84) * ld_k(4, i)));
  bk::deriv(yn, k7, c);

  F err = F(0);
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    const F e = hf * (F(71.0 / 57600) * k1[i] - F(71.0 / 16695) * ld_k(1, i) + F(71.0 / 1920) * ld_k(2, i) - F(17253.0 / 339200) * ld_k(3, i) +
                      F(22.0 / 525) * ld_k(4, i) - F(1.0 / 40) * k7[i]);
    const F ym = bk::fmax(bk::fabs(y[i]), bk::fabs(yn[i]));
    const F w = i == 5 ? F(1e-30) + F(0.05) * ym : (i == 4 ? atol_phi : atol) + rtol * ym;
    err = bk::fmax(err, bk::fabs(e) / w);
  }
  return err;
}

template <class S, class F, class M>
__device__ __forceinline__ F dp45_step_dispatch(
    const bk::Cn<F, M>& c, const S* y, S h, S* yn, F* k1, F* k7, F at, F rt, F atp, Dp45Smem<false>&) {
  return bk::dp45_step<S, F>(c, y, h, yn, k1, k7, at, rt, atp);
}

template <class S, class F, class M>
__device__ __forceinline__ F dp45_step_dispatch(
    const bk::Cn<F, M>& c, const S* y, S h, S* yn, F* k1, F* k7, F at, F rt, F atp, Dp45Smem<true>& smem) {
  return dp45_step_df64_smem<M>(c, y, h, yn, k1, k7, at, rt, atp, smem.k);
}

// FP32 shading helpers (used when PREC == 1 float or PREC == 4 df64-mixed to eliminate 1:64 FP64 stalls)
__device__ __forceinline__ float3 lut_lookup_f(const float* d, float T) {
  if (T <= float(kT0)) return make_float3(0.f, 0.f, 0.f);
  const float x = logf(fminf(T, float(kT1)) / float(kT0)) / logf(float(kT1 / kT0)) * float(lut::kN - 1);
  const int i = min(lut::kN - 2, int(x));
  const float f = x - float(i);
  return make_float3((1.f - f) * d[3 * i] + f * d[3 * i + 3],
                     (1.f - f) * d[3 * i + 1] + f * d[3 * i + 4],
                     (1.f - f) * d[3 * i + 2] + f * d[3 * i + 5]);
}

__device__ __forceinline__ void circ_kn_f(float r, float a, float q2, float& Om, float& ut) {
  const float N = 2.f * r - q2, r2 = r * r, dN = 2.f * (q2 - r) / (r2 * r);
  const float gtt = -1.f + N / r2, gtp = -a * N / r2, gpp = r2 + a * a + a * a * N / r2;
  const float dgtt = dN, dgtp = -a * dN, dgpp = 2.f * r + a * a * dN;
  Om = (-dgtp + sqrtf(fmaxf(0.f, dgtp * dgtp - dgtt * dgpp))) / dgpp;
  ut = 1.f / sqrtf(-gtt - 2.f * Om * gtp - Om * Om * gpp);
}

__device__ __forceinline__ float redshift_f(const KP& p, float r, float L) {
  const float a = p.f.a;
  float alpha, omega;
  if (p.zamo) {
    alpha = float(p.zamo->alpha);
    omega = float(p.zamo->omega);
  } else {
    const float r_obs = float(p.dist), th_obs = float(p.theta), q2 = float(p.q2);
    const float s = sinf(th_obs), mu = cosf(th_obs);
    const float Sigma = r_obs * r_obs + a * a * mu * mu;
    const float Delta = r_obs * r_obs - 2.f * r_obs + a * a + q2;
    const float rr = r_obs * r_obs + a * a;
    const float A = rr * rr - a * a * Delta * s * s;
    alpha = sqrtf(Sigma * Delta / A);
    omega = q2 == 0.f ? 2.f * a * r_obs / A : a * (2.f * r_obs - q2) / A;
  }
  const float E_obs = (1.f - omega * L) / alpha;
  if (p.q2 != 0.0) {
    float Om, ut;
    circ_kn_f(r, a, float(p.q2), Om, ut);
    return E_obs / (ut * (1.f - Om * L));
  }
  const float rs = sqrtf(r), r32 = r * rs, r34 = rs * sqrtf(rs);
  const float ut = (r32 + a) / (r34 * sqrtf(r32 - 3.f * rs + 2.f * a));
  const float Omega = 1.f / (r32 + a);
  return E_obs / (ut * (1.f - Omega * L));
}

__device__ __forceinline__ float disk_temp_f(float r, float rin, float fnorm) {
  if (r <= rin) return 0.f;
  const float f = powf(r, -3.f) * (1.f - sqrtf(rin / r));
  return powf(f / fnorm, 0.25f);
}

__device__ __forceinline__ float nt_temp_f(const KP& p, float r) {
  if (r <= p.f.nt_rin) return 0.f;
  if (r >= p.f.nt_rout) return p.nt_tab[p.nt_n - 1] * powf(r / p.f.nt_rout, -0.75f);
  const float lmin = logf(p.f.nt_rin), lmax = logf(p.f.nt_rout);
  const float x = (logf(r) - lmin) / (lmax - lmin) * float(p.nt_n - 1);
  const int i = min(p.nt_n - 2, int(x));
  const float f = x - float(i);
  return (1.f - f) * p.nt_tab[i] + f * p.nt_tab[i + 1];
}

__device__ __forceinline__ float emitter_mu_f(float a, float r, float L, float Q) {
  const float rs = sqrtf(r), r32 = r * rs, r34 = rs * sqrtf(rs);
  const float ut = (r32 + a) / (r34 * sqrtf(r32 - 3.f * rs + 2.f * a));
  const float Omega = 1.f / (r32 + a);
  const float e_emit = ut * (1.f - Omega * L);
  return fminf(1.f, sqrtf(fmaxf(Q, 0.f)) / (r * fabsf(e_emit)));
}

__device__ __forceinline__ float limb_eddington_f(float mu) {
  return (1.f + 2.06f * mu) / (1.f + 2.06f * 2.f / 3.f);
}

__device__ __forceinline__ float redshift_plunge_f(const KP& p, float r, float L, float Q, float vr) {
  const float a = p.f.a;
  float alpha, omega;
  if (p.zamo) {
    alpha = float(p.zamo->alpha);
    omega = float(p.zamo->omega);
  } else {
    const float dist = float(p.dist), th = float(p.theta);
    const float s = sinf(th), mu = cosf(th);
    const float Sigma = dist * dist + a * a * mu * mu, Delta = dist * dist - 2.f * dist + a * a;
    const float rr = dist * dist + a * a, A = rr * rr - a * a * Delta * s * s;
    alpha = sqrtf(Sigma * Delta / A);
    omega = 2.f * a * dist / A;
  }
  const float E_obs = (1.f - omega * L) / alpha;
  const float D = r * r - 2.f * r + a * a, E = float(p.lp_E), Lg = float(p.lp_L);
  const float ut = ((r * r + a * a + 2.f * a * a / r) * E - 2.f * a * Lg / r) / D;
  const float uph = ((1.f - 2.f / r) * Lg + 2.f * a * E / r) / D;
  const float Ag = E * (r * r + a * a) - a * Lg, Bg = Lg - a * E;
  const float ur = -sqrtf(fmaxf(0.f, (Ag * Ag - D * (r * r + Bg * Bg)) / (r * r * r * r)));
  const float R = (r * r + a * a - a * L) * (r * r + a * a - a * L) - D * (Q + (L - a) * (L - a));
  const float pr = (vr > 0.f ? -1.f : 1.f) * sqrtf(fmaxf(R, 0.f)) / D;
  return E_obs / (ut - L * uph - pr * ur);
}

__device__ __forceinline__ float lp_log10e_f(const KP& p, float r) {
  const float x = logf(r), lmin = float(p.lp_lmin), lmax = float(p.lp_lmax);
  if (x <= lmin) return p.lp_tab[0];
  if (x >= lmax) return p.lp_tab[p.lp_n - 1] + float(p.lp_slope) * (x - lmax) * 0.43429448190325176f;
  const float u = (x - lmin) / (lmax - lmin) * float(p.lp_n - 1);
  const int i = min(p.lp_n - 2, int(u));
  const float f = u - float(i);
  return (1.f - f) * p.lp_tab[i] + f * p.lp_tab[i + 1];
}

__device__ __forceinline__ float3 xray_rgb_f(float lI, float lo, float hi) {
  const float x = fminf(1.f, fmaxf(0.f, (lI - lo) / (hi - lo)));
  const float r = fminf(1.f, 2.f * x), g = fminf(1.f, fmaxf(0.f, 2.f * x - 0.5f)), b = fminf(1.f, fmaxf(0.f, 2.f * x - 1.f));
  return make_float3(powf(r, 2.2f), powf(g, 2.2f), powf(b, 2.2f));
}

template <class S, class F>
__global__ void k_raygen(const KP p, Buffers b) {
  const int wf_idx = blockIdx.x * 128 + threadIdx.x;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int lq = lane & 3, lx = lq & 1, ly = lq >> 1, quad = lane >> 2;
  int px, py;
  bool valid_slot = true;
  if (p.active_quads) {
    const int q_global = blockIdx.x * 32 + (threadIdx.x >> 2);
    if (q_global < p.n_active_quads) {
      const int qidx = p.active_quads[q_global];
      const int qx_n = (p.w + 1) / 2;
      px = (qidx % qx_n) * 2 + lx;
      py = (qidx / qx_n) * 2 + ly;
    } else {
      px = p.w;
      py = p.h;
      valid_slot = false;
    }
  } else {
    const int tilesx = (p.w + 15) / 16;
    const int bx = blockIdx.x % tilesx, by = blockIdx.x / tilesx;
    px = bx * 16 + (warp & 1) * 8 + (quad & 3) * 2 + lx;
    py = by * 8 + (warp >> 1) * 4 + (quad >> 2) * 2 + ly;
  }

  const bool inside = px < p.w && py < p.h;
  if (valid_slot) b.pix_idx[wf_idx] = inside ? (py * p.w + px) : -1;

  bool active = false;
  if (inside) {
    double jx = 0, jy = 0;
    if (p.sample_k > 0) {
      const uint32_t hq = hash3(uint32_t(px >> 1), uint32_t(py >> 1), p.seed);
      const double kx = p.sample_k * 0.7548776662466927 + double(hq & 0xFFFF) / 65536.0;
      const double ky = p.sample_k * 0.5698402909980532 + double(hq >> 16) / 65536.0;
      jx = kx - floor(kx) - 0.5;
      jy = ky - floor(ky) - 0.5;
    }
    const double x = (2.0 * ((px + 0.5 + jx) / p.w) - 1.0) * p.tan_half * p.aspect;
    const double y = (1.0 - 2.0 * ((py + 0.5 + jy) / p.h)) * p.tan_half;
    double3 nz;
    double dop;
    KerrZamoObserver::ray(p, x, y, nz, dop);
    b.dop[wf_idx] = float(dop);

    const bk::ZamoC zl = p.zamo ? *p.zamo : bk::zamo_const(p.a, p.dist, p.theta, p.q2, p.lam);
    bk::Init in = bk::init_from_zamo(zl, p.a, nz.x, nz.y, nz.z);
    if (fabs(in.L) < p.l_min) in.L = copysign(p.l_min, in.L == 0.0 ? 1.0 : in.L);

    b.L[wf_idx] = in.L;
    b.Q[wf_idx] = in.Q;
    b.K[wf_idx] = (in.L - p.a) * (in.L - p.a) + in.Q;
    b.aL[wf_idx] = p.a * in.L;
    b.steps[wf_idx] = 0;
    b.rejects[wf_idx] = 0;
    b.nan_rej[wf_idx] = 0;
    b.disk_hit[wf_idx] = 0;
    b.fate[wf_idx] = 2;

    const double disc = 1.0 - p.a * p.a - p.q2;
    double rp = disc >= 0.0 ? 1.0 + sqrt(disc) : 0.0, rfe = p.r_far, rc = 0.0;
    if (p.lam > 0.0) {
      const double th = acos(-3.0 * sqrt(p.lam)) / 3.0, k = 2.0 / sqrt(p.lam);
      const double x0 = k * cos(th), x1 = k * cos(th - 2.0943951023931953), x2 = k * cos(th - 4.1887902047863905);
      double lo = fmin(x0, fmin(x1, x2)), hi = fmax(x0, fmax(x1, x2)), mid = x0 + x1 + x2 - lo - hi;
      rp = mid;
      rfe = 0.9999 * hi;
      rc = hi;
    }
    b.r_plus[wf_idx] = disc >= 0.0 ? rp + 1e-3 : 0.05;
    b.r_far_eff[wf_idx] = rfe;
    b.r_c[wf_idx] = rc;

    if ((disc >= 0.0 && p.dist <= rp) || (p.lam > 0.0 && p.dist >= rfe) ||
        !(in.E_loc > 0.0 && in.E_loc < (sizeof(F) == 4 ? 1e3 : 1e6))) {
      b.fate[wf_idx] = 1;
    } else {
      const double mu0 = zl.mu, s0 = zl.s;
      st_s<S>(b.y[0], wf_idx, S(p.dist));
      st_s<S>(b.y[1], wf_idx, S(-bk::delta_d(p.dist, p.a, p.q2, p.lam) * in.pr));
      st_s<S>(b.y[2], wf_idx, S(mu0));
      st_s<S>(b.y[3], wf_idx, S(s0 * in.ptheta));
      st_s<S>(b.y[4], wf_idx, S(0.0));
      st_s<S>(b.y[5], wf_idx, S(s0 * s0));
      st_s<S>(b.h, wf_idx, S(0.02 / p.dist));
      active = true;
    }
  }
  warp_push(active, wf_idx, b.q_a, &b.d_count[0]);
}

template <class S, class F, class M>
__global__ void k_wf_step(const KP p, Buffers b, const int* q_in, int n_in, int* q_out, int* d_out_cnt, int* d_tail_cnt, int max_chunk) {
  constexpr bool kUseSmem = std::is_same<S, bk::df64>::value && std::is_same<F, bk::df64>::value;
  __shared__ Dp45Smem<kUseSmem> smem;

  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  bool still_active = false;
  bool need_tail = false;
  int idx = -1;
  if (tid < n_in) {
    idx = q_in[tid];
    const double Ld = b.L[idx], Qd = b.Q[idx], Kd = b.K[idx], aLd = b.aL[idx];
    const bk::Cn<S, M> cS{S(p.a), S(p.a * p.a), S(Ld), S(Qd), S(Kd), S(aLd), S(p.q2), S(p.lam)};
    const bk::Cn<F, M> c = [&]() {
      if constexpr (std::is_same<S, F>::value) return cS;
      else return bk::Cn<F, M>{F(p.a), F(p.a * p.a), F(Ld), F(Qd), F(Kd), F(aLd), F(p.q2), F(p.lam)};
    }();

    S y[6];
#pragma unroll
    for (int i = 0; i < 6; ++i) y[i] = ld_s<S>(b.y[i], idx);
    S h = ld_s<S>(b.h, idx);

    int steps = b.steps[idx], rejects = b.rejects[idx], nan_rej = b.nan_rej[idx];
    const double atol_d = p.tol * 0.1, ap_d = p.phi_atol > 0 ? p.phi_atol : atol_d;
    const F at = F(atol_d), rt = F(p.tol), atp = F(ap_d);
    const S r_cap = S(b.r_plus[idx]), rfar = S(b.r_far_eff[idx]);
    const double rout = p.nodisk ? 0.0 : p.rout;
    const bool disk_on = rout > 0.0;
    const S r_rin = S(p.rin), r_rout = S(rout);
    const bool tail_on = p.r_tail > 0.0 && p.lam == 0.0;
    const S rtail_s = S(p.r_tail);
    const S rc_s = S(b.r_c[idx]);

    int fate = 2;
    for (int it = 0; it < max_chunk && steps < p.max_steps; ++it) {
      if (y[5] < S(0.2)) {
        const S curv = fabs(S(2) * bk::Mf(y[2], y[5], cS) + y[2] * bk::dMf(y[2], cS));
        h = fmin(h, S(0.5) * sqrt(fmax(y[5], S(1e-30)) / fmax(curv, S(1e-12))));
      }
      if constexpr (M::kind == 2 || M::kind == -1) {
        if (p.lam > 0.0 && y[1] > S(0)) h = fmin(h, S(0.5) * (rc_s - y[0]) / y[1]);
      }
      S yn[6];
      F k1[6], k7[6];
      const F err = dp45_step_dispatch<S, F, M>(c, y, h, yn, k1, k7, at, rt, atp, smem);
      if (err > F(1) || !isfinite(err)) {
        ++rejects;
        if (!isfinite(err) && ++nan_rej > 40) { fate = 1; break; }
        h *= S(bk::step_factor(err));
        continue;
      }
      ++steps;
      const S yn1 = yn[1], yn3 = yn[3];
      if (yn[5] < S(0.5)) yn[2] = copysign(sqrt(fmax(S(1) - yn[5], S(0))), yn[2]);
      else yn[5] = S(1) - yn[2] * yn[2];
      {
        const S tolr = S(at) + S(rt) * fabs(yn[0]), tolm = S(at) + S(rt) * fabs(yn[2]);
        if (yn1 * yn1 >= S(200) * fabs(S(k7[1])) * tolr) yn[1] = copysign(sqrt(fmax(bk::Rf(yn[0], cS), S(0))), yn1);
        if (yn3 * yn3 >= S(200) * fabs(S(k7[3])) * tolm || yn[5] < S(0.1)) yn[3] = copysign(sqrt(fmax(bk::Mf(yn[2], yn[5], cS), S(0))), yn3);
      }

      if (disk_on && (y[2] > S(0)) != (yn[2] > S(0))) {
        S lo = S(0), hi = S(1);
        const bool pos0 = y[2] > S(0);
        const int iters = sizeof(S) == 8 ? 60 : 28;
        for (int bi = 0; bi < iters; ++bi) {
          const S m = S(0.5) * (lo + hi), s = m, s2 = s * s, s3 = s2 * s;
          const S v = (S(2) * s3 - S(3) * s2 + S(1)) * y[2] + (s3 - S(2) * s2 + s) * h * S(k1[2]) + (S(-2) * s3 + S(3) * s2) * yn[2] + (s3 - s2) * h * S(k7[2]);
          ((v > S(0)) == pos0 ? lo : hi) = m;
        }
        const S s = S(0.5) * (lo + hi), s2 = s * s, s3 = s2 * s;
        const S h00 = S(2) * s3 - S(3) * s2 + S(1), h10 = s3 - S(2) * s2 + s, h01 = S(-2) * s3 + S(3) * s2, h11 = s3 - s2;
        const S rc = h00 * y[0] + h10 * h * S(k1[0]) + h01 * yn[0] + h11 * h * S(k7[0]);
        const S pc = h00 * y[4] + h10 * h * S(k1[4]) + h01 * yn[4] + h11 * h * S(k7[4]);
        if (rc > r_rin && rc < r_rout) {
          b.disk_hit[idx] = 1;
          b.disk_r[idx] = double(rc);
          b.disk_phi[idx] = double(pc);
          b.vr[idx] = double(yn[1]);
          fate = 1;
          break;
        }
      }

      if constexpr (M::kind == 2 || M::kind == -1) {
        if (p.lam > 0.0 && yn[0] > rfar && yn[1] > S(0) && y[0] <= rfar) {
          auto hm = [&](int i, S s) {
            const S s2 = s * s, s3 = s2 * s;
            return (S(2) * s3 - S(3) * s2 + S(1)) * y[i] + (s3 - S(2) * s2 + s) * h * S(k1[i]) + (S(-2) * s3 + S(3) * s2) * yn[i] + (s3 - s2) * h * S(k7[i]);
          };
          S lo = S(0), hi = S(1);
          for (int bi = 0; bi < (sizeof(S) == 8 ? 60 : 28); ++bi) {
            const S m = S(0.5) * (lo + hi);
            (hm(0, m) < rfar ? lo : hi) = m;
          }
          const S s = S(0.5) * (lo + hi);
          b.mu_end[idx] = fmin(1.0, fmax(-1.0, double(hm(2, s))));
          b.phi_end[idx] = double(hm(4, s));
          fate = 0;
          break;
        }
      }

      const S r_prev = y[0];
#pragma unroll
      for (int i = 0; i < 6; ++i) y[i] = yn[i];
      if (y[0] < r_cap) { fate = 1; break; }
      if constexpr (M::kind == 0 || M::kind == 1 || M::kind == -1) {
        if (tail_on && y[0] > rtail_s && y[1] > S(0)) {
          fate = 3;  // pending escape_tail
          break;
        }
      }
      if (y[0] > rfar && y[1] > S(0)) {
        fate = 0;
        b.mu_end[idx] = fmin(1.0, fmax(-1.0, double(y[2])));
        b.phi_end[idx] = double(y[4]);
        break;
      }
      h *= S(bk::step_factor(err));
      if (y[1] > S(0) && rt >= F(1e-6)) h *= fmin(S(1), r_prev / y[0]);
    }

    b.steps[idx] = steps;
    b.rejects[idx] = rejects;
    b.nan_rej[idx] = nan_rej;
    if (fate == 2 && steps < p.max_steps) {
#pragma unroll
      for (int i = 0; i < 6; ++i) st_s<S>(b.y[i], idx, y[i]);
      st_s<S>(b.h, idx, h);
      still_active = true;
    } else {
      b.fate[idx] = fate;
      if (fate == 3) {
#pragma unroll
        for (int i = 0; i < 6; ++i) st_s<S>(b.y[i], idx, y[i]);
        need_tail = true;
      }
    }
  }
  warp_push(still_active, idx, q_out, d_out_cnt);
  if (d_tail_cnt && p.r_tail > 0.0 && p.lam == 0.0) {
    warp_push(need_tail, idx, b.q_tail, d_tail_cnt);
  }
}

template <class S, class F, class M>
__global__ void k_wf_tail(const KP p, Buffers b, int n_tail) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n_tail) return;
  const int idx = b.q_tail[tid];
  const double Ld = b.L[idx], Qd = b.Q[idx], Kd = b.K[idx], aLd = b.aL[idx];
  const bk::Cn<S, M> cS{S(p.a), S(p.a * p.a), S(Ld), S(Qd), S(Kd), S(aLd), S(p.q2), S(p.lam)};
  S y[6];
#pragma unroll
  for (int i = 0; i < 6; ++i) y[i] = ld_s<S>(b.y[i], idx);
  const double atol_d = p.tol * 0.1, ap_d = p.phi_atol > 0 ? p.phi_atol : atol_d;
  bk::escape_tail<S, F, M>(cS, y, F(atol_d), F(p.tol), F(ap_d));
  b.fate[idx] = 0;
  b.mu_end[idx] = fmin(1.0, fmax(-1.0, double(y[2])));
  b.phi_end[idx] = double(y[4]);
}

template <bool USE_FLOAT_SHADE>
__global__ void k_wf_shade(const KP p, Buffers b) {
  const int wf_idx = blockIdx.x * 128 + threadIdx.x;
  const int lane = threadIdx.x & 31;
  const int lq = lane & 3, lx = lq & 1, ly = lq >> 1;

  int pix = -1;
  if (p.active_quads) {
    const int q_global = blockIdx.x * 32 + (threadIdx.x >> 2);
    if (q_global < p.n_active_quads) pix = b.pix_idx[wf_idx];
  } else {
    pix = b.pix_idx[wf_idx];
  }
  const bool inside = pix >= 0;

  using Vec3 = std::conditional_t<USE_FLOAT_SHADE, float3, double3>;
  Vec3 col{};
  float u = 0.f, v = 0.f;
  bool sky_ok = false;
  const int steps = inside ? b.steps[wf_idx] : 0;

  if (inside) {
    if (b.disk_hit[wf_idx]) {
      if constexpr (USE_FLOAT_SHADE) {
        const float r = float(b.disk_r[wf_idx]), dphi = float(b.disk_phi[wf_idx]);
        const float L = float(b.L[wf_idx]), Q = float(b.Q[wf_idx]), vr = float(b.vr[wf_idx]), dop = b.dop[wf_idx];
        float g = p.noshift ? 1.f
                            : (p.lam > 0.0 || (p.q2 > 0.0 && p.a * p.a + p.q2 >= 1.0)) ? 1.f
                            : p.nodoppler ? redshift_f(p, r, 0.f)
                                          : redshift_f(p, r, L) * dop;
        if (p.beaming != 1.0) g = powf(g, p.f.beaming);
        float k;
        float3 c;
        if (p.lp_n > 0) {
          k = 1.f;
          if (p.lp_plunge && r < float(p.lp_risco) && !p.noshift && !p.nodoppler) g = redshift_plunge_f(p, r, L, Q, vr) * dop;
          c = xray_rgb_f((2.f + float(p.lp_gamma)) * log10f(fmaxf(g, 1e-30f)) + lp_log10e_f(p, r) + float(p.lp_lscale),
                         float(p.lp_lo), float(p.lp_hi));
        } else {
          const float Tprof = p.uniform_disk ? 1.f : p.nt ? nt_temp_f(p, r) : disk_temp_f(r, p.f.rin, p.f.fnorm);
          const float T_obs = g * p.f.tpeak * Tprof;
          const float lr = logf(r);
          const float sfac = (p.arm_amp > 0.0 || p.ring_amp > 0.0) ? disk_struct_f(p, r, dphi + p.f.phi, p.f.disk_time) : 1.f;
          k = p.f.exposure * thin_pattern_f(p, dphi + p.f.phi - 2.2f * logf(r / p.f.rin), lr, r);
          if (p.smooth_disk) k = p.f.exposure * 0.85f;
          k *= sfac;
          if (p.limb) k *= limb_eddington_f(emitter_mu_f(p.f.a, r, L, Q));
          c = lut_lookup_f(p.lut, T_obs);
        }
        col = make_float3(k * c.x, k * c.y, k * c.z);
      } else {
        const double r = b.disk_r[wf_idx], dphi = b.disk_phi[wf_idx], L = b.L[wf_idx], Q = b.Q[wf_idx], vr = b.vr[wf_idx], dop = double(b.dop[wf_idx]);
        double g = p.noshift ? 1.0 : (p.lam > 0.0 || (p.q2 > 0.0 && p.a * p.a + p.q2 >= 1.0)) ? 1.0 : p.nodoppler ? redshift(p.a, r, 0.0, p.dist, p.theta, p.q2, p.zamo) : redshift(p.a, r, L, p.dist, p.theta, p.q2, p.zamo) * dop;
        if (p.beaming != 1.0) g = pow(g, p.beaming);
        double k;
        double3 c;
        if (p.lp_n > 0) {
          k = 1.0;
          if (p.lp_plunge && r < p.lp_risco && !p.noshift && !p.nodoppler) g = redshift_plunge(p, r, L, Q, vr) * dop;
          c = xray_rgb((2.0 + p.lp_gamma) * log10(fmax(g, 1e-30)) + lp_log10e(p, r) + p.lp_lscale, p.lp_lo, p.lp_hi);
        } else {
          const double Tprof = p.uniform_disk ? 1.0 : p.nt ? nt_temp(p, r) : disk_temp(r, p.rin, p.fnorm);
          const double T_obs = g * p.tpeak * Tprof;
          const double lr = log(r);
          const double sfac = (p.arm_amp > 0.0 || p.ring_amp > 0.0) ? double(disk_struct_f(p, float(r), float(dphi + p.phi), float(p.disk_time))) : 1.0;
          k = p.exposure * thin_pattern_d(p, dphi + p.phi - 2.2 * log(r / p.rin), lr, r);
          if (p.smooth_disk) k = p.exposure * 0.85;
          k *= sfac;
          if (p.limb) k *= limb_eddington_d(emitter_mu_d(p.a, r, L, Q));
          c = lut_lookup(p.lut, T_obs);
        }
        col = make_double3(k * c.x, k * c.y, k * c.z);
      }
    } else if (b.fate[wf_idx] == 0 && p.use_sky) {
      if constexpr (USE_FLOAT_SHADE) {
        const float ph = float(b.phi_end[wf_idx]) + p.f.phi;
        float uu = 0.5f - ph * 0.15915494309189535f;
        uu -= floorf(uu);
        u = uu;
        v = acosf(fminf(1.f, fmaxf(-1.f, float(b.mu_end[wf_idx])))) * 0.3183098861837907f;
      } else {
        const double ph = b.phi_end[wf_idx] + p.phi;
        double uu = 0.5 - ph / (2.0 * M_PI);
        uu -= floor(uu);
        u = float(uu);
        v = float(acos(b.mu_end[wf_idx]) / M_PI);
      }
      sky_ok = true;
    }
  }
  __syncwarp();
  if (p.use_sky) {
    const unsigned full = 0xffffffffu;
    const float uH = __shfl_xor_sync(full, u, 1), vH = __shfl_xor_sync(full, v, 1);
    const float uV = __shfl_xor_sync(full, u, 2), vV = __shfl_xor_sync(full, v, 2);
    const int okH = __shfl_xor_sync(full, int(sky_ok), 1), okV = __shfl_xor_sync(full, int(sky_ok), 2);
    if (sky_ok) {
      const float sx = lx ? -1.f : 1.f, sy = ly ? -1.f : 1.f;
      auto wrap = [](float d) { return d - rintf(d); };
      float2 gx = okH ? make_float2(sx * wrap(uH - u), sx * (vH - v)) : make_float2(0.f, 0.f);
      float2 gy = okV ? make_float2(sy * wrap(uV - u), sy * (vV - v)) : make_float2(0.f, 0.f);
      const float4 s = p.sky_raw ? tex2DLod<float4>(p.sky, u, v, 0.f) : tex2DGrad<float4>(p.sky, u, v, gx, gy);
      if constexpr (USE_FLOAT_SHADE) {
        const float se = float(p.sky_exposure);
        col = make_float3(se * s.x, se * s.y, se * s.z);
      } else {
        col = make_double3(p.sky_exposure * s.x, p.sky_exposure * s.y, p.sky_exposure * s.z);
      }
    }
  }
  if (p.stats && inside && steps >= p.max_steps) {
    atomicAdd(&p.stats[5], 1ull);
    atomicMax(&p.stats[4], (unsigned long long)pix + 1ull);
  }
  if (p.stats) {
    const int wm = __reduce_max_sync(0xffffffffu, steps);
    const int ws = __reduce_add_sync(0xffffffffu, steps);
    if (lane == 0) {
      atomicAdd(&p.stats[0], (unsigned long long)ws);
      atomicAdd(&p.stats[1], (unsigned long long)wm * 32ull);
      atomicMax(&p.stats[2], (unsigned long long)wm);
    }
  }
  if (!inside) return;
  if (p.adapt_aux) {
    p.adapt_aux[pix] = (uint32_t(b.fate[wf_idx] & 3) << 28) | (uint32_t(b.disk_hit[wf_idx] != 0) << 27) | uint32_t(min(steps, 0xFFFFFF));
  }

  if constexpr (USE_FLOAT_SHADE) {
    if (!(isfinite(col.x) && isfinite(col.y) && isfinite(col.z))) {
      col = make_float3(0.f, 0.f, 0.f);
      if (p.stats) atomicAdd(&p.stats[3], 1ull);
    }
    float L = 0.2126f * col.x + 0.7152f * col.y + 0.0722f * col.z;
    if (p.clamp_lum > 0.0) {
      const float cl = float(p.clamp_lum);
      if (L > cl) {
        const float s = cl / L;
        col.x *= s; col.y *= s; col.z *= s;
        L = cl;
      }
    }
    if (p.alb) {
      const float m = fmaxf(col.x, fmaxf(col.y, col.z));
      const float k = m > 1e-6f ? (1.f / m) : 0.f;
      float4& al = p.alb[pix];
      al.x += col.x * k; al.y += col.y * k; al.z += col.z * k;
    }
    if (p.ldr) {
      const float t = 1.f / (1.f + L);
      col.x *= t; col.y *= t; col.z *= t;
    }
    float4& acc = p.accum[pix];
    acc.x += col.x; acc.y += col.y; acc.z += col.z;
  } else {
    if (!(isfinite(col.x) && isfinite(col.y) && isfinite(col.z))) {
      col = make_double3(0, 0, 0);
      if (p.stats) atomicAdd(&p.stats[3], 1ull);
    }
    double L = 0.2126 * col.x + 0.7152 * col.y + 0.0722 * col.z;
    if (p.clamp_lum > 0 && L > p.clamp_lum) {
      const double s = p.clamp_lum / L;
      col.x *= s; col.y *= s; col.z *= s;
      L = p.clamp_lum;
    }
    if (p.alb) {
      const double m = fmax(col.x, fmax(col.y, col.z));
      const float k = m > 1e-6 ? float(1.0 / m) : 0.f;
      float4& al = p.alb[pix];
      al.x += float(col.x) * k; al.y += float(col.y) * k; al.z += float(col.z) * k;
    }
    if (p.ldr) {
      const double t = 1.0 / (1.0 + L);
      col.x *= t; col.y *= t; col.z *= t;
    }
    float4& acc = p.accum[pix];
    acc.x += float(col.x); acc.y += float(col.y); acc.z += float(col.z);
  }
}

template <class S, class F, bool USE_FLOAT_SHADE, class M>
static void run_m(const KP& kp, Buffers& b, int blocks_shade) {
  const int n_rays = kp.active_quads ? 4 * kp.n_active_quads : blocks_shade * 128;
  if (n_rays <= 0 || blocks_shade <= 0) return;

  CK(cudaMemset(b.d_count, 0, 3 * sizeof(int)));
  k_raygen<S, F><<<blocks_shade, 128>>>(kp, b);
  CK(cudaMemcpy(b.h_count, b.d_count, sizeof(int), cudaMemcpyDeviceToHost));
  int active = b.h_count[0];
  int* qa = b.q_a;
  int* qb = b.q_b;
  int slot = 1;
  int wave_idx = 0;
  constexpr int kStepBlk = (std::is_same<S, bk::df64>::value && std::is_same<F, bk::df64>::value) ? 64 : 128;
  while (active > 0) {
    const int max_chunk = (wave_idx == 0) ? 64 : 32;
    CK(cudaMemset(&b.d_count[slot], 0, sizeof(int)));
    k_wf_step<S, F, M><<<(active + kStepBlk - 1) / kStepBlk, kStepBlk>>>(
        kp, b, qa, active, qb, &b.d_count[slot], &b.d_count[2], max_chunk);
    CK(cudaMemcpy(&b.h_count[slot], &b.d_count[slot], sizeof(int), cudaMemcpyDeviceToHost));
    active = b.h_count[slot];
    std::swap(qa, qb);
    slot ^= 1;
    ++wave_idx;
  }
  if (kp.r_tail > 0.0 && kp.lam == 0.0) {
    CK(cudaMemcpy(&b.h_count[2], &b.d_count[2], sizeof(int), cudaMemcpyDeviceToHost));
    const int n_tail = b.h_count[2];
    if (n_tail > 0) {
      k_wf_tail<S, F, M><<<(n_tail + 127) / 128, 128>>>(kp, b, n_tail);
    }
  }
  k_wf_shade<USE_FLOAT_SHADE><<<blocks_shade, 128>>>(kp, b);
}

template <class S, class F, bool USE_FLOAT_SHADE>
static void run_p(const KP& kp, Buffers& b, int blocks_shade) {
  if (kp.lam != 0.0) run_m<S, F, USE_FLOAT_SHADE, bk::SdSM>(kp, b, blocks_shade);
  else if (kp.q2 != 0.0) run_m<S, F, USE_FLOAT_SHADE, bk::KerrNewmanM>(kp, b, blocks_shade);
  else run_m<S, F, USE_FLOAT_SHADE, bk::KerrM>(kp, b, blocks_shade);
}

static void launch(const KP& kp, Buffers& b, int blocks_shade) {
  const int n_rays = kp.active_quads ? 4 * kp.n_active_quads : blocks_shade * 128;
  if (n_rays <= 0 || blocks_shade <= 0) return;
  if (kp.prec == 0) { b.ensure(n_rays, sizeof(double)); run_p<double, double, false>(kp, b, blocks_shade); }
  else if (kp.prec == 1) { b.ensure(n_rays, sizeof(float)); run_p<float, float, true>(kp, b, blocks_shade); }
  else if (kp.prec == 2) { b.ensure(n_rays, sizeof(double)); run_p<double, float, false>(kp, b, blocks_shade); }
  else if (kp.prec == 3) { b.ensure(n_rays, sizeof(bk::df64)); run_p<bk::df64, bk::df64, false>(kp, b, blocks_shade); }
  else { b.ensure(n_rays, sizeof(bk::df64)); run_p<bk::df64, float, true>(kp, b, blocks_shade); }
}

}  // namespace wf
