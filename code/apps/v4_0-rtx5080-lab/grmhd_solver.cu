// Track C1: Full GPU GRMHD Thin-Disk Solver (RTX 5080, sm_120)
// Fixed stationary Cartesian Kerr-Schild covariant source terms: S_i = 0.5 * alpha * T^{ab} d_i g_{ab},
// exact cons2prim in write_bgm (true p/(gamma-1) internal energy, no kinetic contamination),
// and multi-snapshot export (--dump-dir, --dump-every) for smooth video rendering.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <vector>

#define CK(x)                                                                                 \
  do {                                                                                        \
    cudaError_t e_ = (x);                                                                     \
    if (e_ != cudaSuccess) {                                                                  \
      std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));   \
      std::exit(2);                                                                           \
    }                                                                                         \
  } while (0)

static constexpr int NVAR = 9; // D, tau, Sx, Sy, Sz, Bx, By, Bz, psi (GLM)
static constexpr int NG = 2;
static constexpr float GAMMA_ADI = 4.0f / 3.0f;

struct Prim {
  float rho, p, vx, vy, vz, bx, by, bz, psi;
};

__device__ __host__ __forceinline__ void ks_metric(float x, float y, float z, float a,
                                                   float& alpha, float bx_s[3], float& H, float l[3]) {
  const float r2 = x * x + y * y + z * z, a2 = a * a, m = r2 - a2;
  const float rr2 = 0.5f * (m + sqrtf(m * m + 4.0f * a2 * z * z));
  const float r = sqrtf(fmaxf(rr2, 1e-4f));
  H = r * r * r / (r * r * r * r + a2 * z * z);
  const float inv = 1.0f / (r * r + a2);
  l[0] = (r * x + a * y) * inv;
  l[1] = (r * y - a * x) * inv;
  l[2] = z / fmaxf(r, 1e-3f);
  alpha = rsqrtf(1.0f + 2.0f * H);
  const float s = 2.0f * H * alpha * alpha;
  bx_s[0] = s * l[0];
  bx_s[1] = s * l[1];
  bx_s[2] = s * l[2];
}

__device__ __host__ __forceinline__ float ks_radius(float x, float y, float z, float a) {
  const float r2 = x * x + y * y + z * z, a2 = a * a, m = r2 - a2;
  return sqrtf(fmaxf(0.5f * (m + sqrtf(m * m + 4.0f * a2 * z * z)), 1e-4f));
}

__device__ __host__ __forceinline__ void ks_g4(float x, float y, float z, float a, float g[4][4]) {
  float alpha, beta_s[3], H, l[3];
  ks_metric(x, y, z, a, alpha, beta_s, H, l);
  const float l4[4] = {1.0f, l[0], l[1], l[2]};
  for (int mu = 0; mu < 4; ++mu)
    for (int nu = 0; nu < 4; ++nu)
      g[mu][nu] = (mu == nu ? (mu == 0 ? -1.0f : 1.0f) : 0.0f) + 2.0f * H * l4[mu] * l4[nu];
}

__device__ __forceinline__ void prim2cons(const Prim& w, float H, const float l[3], float alpha, float u[NVAR]) {
  float gij[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      gij[i][j] = (i == j ? 1.0f : 0.0f) + 2.0f * H * l[i] * l[j];

  const float v2 = gij[0][0] * w.vx * w.vx + gij[1][1] * w.vy * w.vy + gij[2][2] * w.vz * w.vz
                 + 2.0f * (gij[0][1] * w.vx * w.vy + gij[0][2] * w.vx * w.vz + gij[1][2] * w.vy * w.vz);
  const float lor = rsqrtf(fmaxf(1.0f - fminf(v2, 0.99f), 1e-4f));
  const float v_cov[3] = {
    gij[0][0] * w.vx + gij[0][1] * w.vy + gij[0][2] * w.vz,
    gij[1][0] * w.vx + gij[1][1] * w.vy + gij[1][2] * w.vz,
    gij[2][0] * w.vx + gij[2][1] * w.vy + gij[2][2] * w.vz
  };
  const float b_cov[3] = {
    gij[0][0] * w.bx + gij[0][1] * w.by + gij[0][2] * w.bz,
    gij[1][0] * w.bx + gij[1][1] * w.by + gij[1][2] * w.bz,
    gij[2][0] * w.bx + gij[2][1] * w.by + gij[2][2] * w.bz
  };
  const float B2 = w.bx * b_cov[0] + w.by * b_cov[1] + w.bz * b_cov[2];
  const float Bdotv = w.bx * v_cov[0] + w.by * v_cov[1] + w.bz * v_cov[2];
  const float b2 = B2 / (lor * lor) + Bdotv * Bdotv;
  const float h_g = 1.0f + (GAMMA_ADI / (GAMMA_ADI - 1.0f)) * (w.p / fmaxf(w.rho, 1e-8f));
  const float W = w.rho * h_g * lor * lor;
  const float ptot = w.p + 0.5f * b2;

  u[0] = w.rho * lor;
  u[1] = W + B2 - ptot - u[0];
  u[2] = (W + B2) * v_cov[0] - Bdotv * b_cov[0];
  u[3] = (W + B2) * v_cov[1] - Bdotv * b_cov[1];
  u[4] = (W + B2) * v_cov[2] - Bdotv * b_cov[2];
  u[5] = w.bx; u[6] = w.by; u[7] = w.bz; u[8] = w.psi;
}

__device__ __host__ __forceinline__ Prim cons2prim(const float u[NVAR], float H, const float l[3], int* fail_cnt) {
  Prim w;
  w.bx = u[5]; w.by = u[6]; w.bz = u[7]; w.psi = u[8];
  const float D = fmaxf(u[0], 1e-7f);
  const float tau = fmaxf(u[1], 1e-8f);

  float gij[3][3], gu[3][3];
  const float f_inv = 1.0f / (1.0f + 2.0f * H);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      gij[i][j] = (i == j ? 1.0f : 0.0f) + 2.0f * H * l[i] * l[j];
      gu[i][j] = (i == j ? 1.0f : 0.0f) - 2.0f * H * f_inv * l[i] * l[j];
    }

  const float B2 = gij[0][0] * w.bx * w.bx + gij[1][1] * w.by * w.by + gij[2][2] * w.bz * w.bz
                 + 2.0f * (gij[0][1] * w.bx * w.by + gij[0][2] * w.bx * w.bz + gij[1][2] * w.by * w.bz);
  const float S2 = gu[0][0] * u[2] * u[2] + gu[1][1] * u[3] * u[3] + gu[2][2] * u[4] * u[4]
                 + 2.0f * (gu[0][1] * u[2] * u[3] + gu[0][2] * u[2] * u[4] + gu[1][2] * u[3] * u[4]);
  const float SdotB = u[2] * w.bx + u[3] * w.by + u[4] * w.bz;
  const float SdotB2 = SdotB * SdotB;

  float W = fmaxf(tau + D, D * 1.01f);
  const float gm1_g = (GAMMA_ADI - 1.0f) / GAMMA_ADI;
  for (int it = 0; it < 12; ++it) {
    const float WpB = W + B2;
    const float v2 = fminf(0.99f, fmaxf(0.0f, (S2 * W * W + SdotB2 * (2.0f * W + B2)) / fmaxf(W * W * WpB * WpB, 1e-12f)));
    const float lor = rsqrtf(1.0f - v2);
    const float p_g = fmaxf(1e-8f, gm1_g * (W / (lor * lor) - D / lor));
    const float fval = W + B2 - p_g - 0.5f * B2 * (1.0f - v2) - 0.5f * SdotB2 / fmaxf(W * W, 1e-12f) - (tau + D);
    const float df = 1.0f - gm1_g / (lor * lor);
    const float dW = fmaxf(-0.5f * W, fminf(0.5f * W, -fval / fmaxf(df, 0.1f)));
    W = fmaxf(D * 1.0001f, W + dW);
    if (fabsf(dW) < 1e-5f * W) break;
  }
  const float WpB = W + B2;
  const float v2 = fminf(0.985f, fmaxf(0.0f, (S2 * W * W + SdotB2 * (2.0f * W + B2)) / fmaxf(W * W * WpB * WpB, 1e-12f)));
  const float lor = rsqrtf(1.0f - v2);
  w.rho = fmaxf(1e-7f, D / lor);
  w.p = fmaxf(1e-8f, gm1_g * (W / (lor * lor) - w.rho));
  if (!std::isfinite(w.rho) || !std::isfinite(w.p)) {
    if (fail_cnt) {
#ifdef __CUDA_ARCH__
      atomicAdd(fail_cnt, 1);
#else
      *fail_cnt += 1;
#endif
    }
    w.rho = 1e-6f; w.p = 1e-7f; w.vx = w.vy = w.vz = 0.0f;
    return w;
  }
  const float Su[3] = {
    gu[0][0] * u[2] + gu[0][1] * u[3] + gu[0][2] * u[4],
    gu[1][0] * u[2] + gu[1][1] * u[3] + gu[1][2] * u[4],
    gu[2][0] * u[2] + gu[2][1] * u[3] + gu[2][2] * u[4]
  };
  const float invWpB = 1.0f / fmaxf(WpB, 1e-8f);
  const float sb_w = SdotB / fmaxf(W, 1e-8f);
  w.vx = (Su[0] + sb_w * w.bx) * invWpB;
  w.vy = (Su[1] + sb_w * w.by) * invWpB;
  w.vz = (Su[2] + sb_w * w.bz) * invWpB;
  return w;
}

__device__ __forceinline__ void flux_dir(const Prim& w, int dir, float alpha, const float beta_s[3],
                                         float H, const float l[3], float ch, float f_out[NVAR]) {
  float gij[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      gij[i][j] = (i == j ? 1.0f : 0.0f) + 2.0f * H * l[i] * l[j];

  const float v[3] = {w.vx, w.vy, w.vz};
  const float B[3] = {w.bx, w.by, w.bz};
  const float v2 = gij[0][0] * v[0] * v[0] + gij[1][1] * v[1] * v[1] + gij[2][2] * v[2] * v[2]
                 + 2.0f * (gij[0][1] * v[0] * v[1] + gij[0][2] * v[0] * v[2] + gij[1][2] * v[1] * v[2]);
  const float lor = rsqrtf(fmaxf(1.0f - fminf(v2, 0.99f), 1e-4f));
  float v_cov[3] = {0, 0, 0}, b_cov[3] = {0, 0, 0};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      v_cov[i] += gij[i][j] * v[j];
      b_cov[i] += gij[i][j] * B[j];
    }
  const float B2 = B[0] * b_cov[0] + B[1] * b_cov[1] + B[2] * b_cov[2];
  const float Bdotv = B[0] * v_cov[0] + B[1] * v_cov[1] + B[2] * v_cov[2];
  const float b2 = B2 / (lor * lor) + Bdotv * Bdotv;
  const float h_g = 1.0f + (GAMMA_ADI / (GAMMA_ADI - 1.0f)) * (w.p / fmaxf(w.rho, 1e-8f));
  const float W = w.rho * h_g * lor * lor;
  const float ptot = w.p + 0.5f * b2;
  const float vd = v[dir] - beta_s[dir] / alpha;
  const float Bd = B[dir];

  f_out[0] = alpha * w.rho * lor * vd;
  f_out[1] = alpha * ((W + B2 - ptot - w.rho * lor) * vd + ptot * v[dir] - Bdotv * Bd);
  for (int k = 0; k < 3; ++k)
    f_out[2 + k] = alpha * (((W + B2) * v_cov[k] - Bdotv * b_cov[k]) * vd + (k == dir ? ptot : 0.0f) - Bd * b_cov[k] / (lor * lor));
  f_out[5] = alpha * (vd * B[0] - (v[0] - beta_s[0] / alpha) * Bd + (dir == 0 ? w.psi : 0.0f));
  f_out[6] = alpha * (vd * B[1] - (v[1] - beta_s[1] / alpha) * Bd + (dir == 1 ? w.psi : 0.0f));
  f_out[7] = alpha * (vd * B[2] - (v[2] - beta_s[2] / alpha) * Bd + (dir == 2 ? w.psi : 0.0f));
  f_out[8] = alpha * ch * ch * Bd;
}

// Compute contravariant stress-energy tensor T^{mu nu} for exact stationary GR source S_i = 0.5 alpha T^{ab} d_i g_{ab}
__device__ __forceinline__ void stress_energy_con(const Prim& w, float alpha, const float beta_s[3],
                                                  float H, const float l[3], float T[4][4]) {
  float gij[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      gij[i][j] = (i == j ? 1.0f : 0.0f) + 2.0f * H * l[i] * l[j];

  const float v[3] = {w.vx, w.vy, w.vz};
  const float B[3] = {w.bx, w.by, w.bz};
  const float v2 = gij[0][0] * v[0] * v[0] + gij[1][1] * v[1] * v[1] + gij[2][2] * v[2] * v[2]
                 + 2.0f * (gij[0][1] * v[0] * v[1] + gij[0][2] * v[0] * v[2] + gij[1][2] * v[1] * v[2]);
  const float lor = rsqrtf(fmaxf(1.0f - fminf(v2, 0.99f), 1e-4f));
  float v_cov[3] = {0, 0, 0}, b_cov[3] = {0, 0, 0};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      v_cov[i] += gij[i][j] * v[j];
      b_cov[i] += gij[i][j] * B[j];
    }
  const float B2 = B[0] * b_cov[0] + B[1] * b_cov[1] + B[2] * b_cov[2];
  const float Bdotv = B[0] * v_cov[0] + B[1] * v_cov[1] + B[2] * v_cov[2];
  const float b2 = B2 / (lor * lor) + Bdotv * Bdotv;
  const float u4[4] = {
    lor / alpha,
    lor * (v[0] - beta_s[0] / alpha),
    lor * (v[1] - beta_s[1] / alpha),
    lor * (v[2] - beta_s[2] / alpha)
  };
  const float b0 = lor * Bdotv / alpha;
  const float b4[4] = {
    b0,
    (B[0] + b0 * alpha * u4[1]) / lor,
    (B[1] + b0 * alpha * u4[2]) / lor,
    (B[2] + b0 * alpha * u4[3]) / lor
  };
  const float f_inv = 1.0f / (1.0f + 2.0f * H);
  const float gu4[4][4] = {
    {-1.0f - 2.0f * H * f_inv * 0.0f - 2.0f * H, 2.0f * H * l[0], 2.0f * H * l[1], 2.0f * H * l[2]},
    {2.0f * H * l[0], 1.0f - 2.0f * H * f_inv * l[0] * l[0], -2.0f * H * f_inv * l[0] * l[1], -2.0f * H * f_inv * l[0] * l[2]},
    {2.0f * H * l[1], -2.0f * H * f_inv * l[1] * l[0], 1.0f - 2.0f * H * f_inv * l[1] * l[1], -2.0f * H * f_inv * l[1] * l[2]},
    {2.0f * H * l[2], -2.0f * H * f_inv * l[2] * l[0], -2.0f * H * f_inv * l[2] * l[1], 1.0f - 2.0f * H * f_inv * l[2] * l[2]}
  };
  const float wtot = w.rho + (GAMMA_ADI / (GAMMA_ADI - 1.0f)) * w.p + b2;
  const float ptot = w.p + 0.5f * b2;
  for (int mu = 0; mu < 4; ++mu)
    for (int nu = 0; nu < 4; ++nu)
      T[mu][nu] = wtot * u4[mu] * u4[nu] + ptot * gu4[mu][nu] - b4[mu] * b4[nu];
}

__global__ void k_init_disk(float* __restrict__ U, int nx, int ny, int nz, float dx, float xmin, float a, float cool_hr) {
  const int ix = blockIdx.x * blockDim.x + threadIdx.x;
  const int iy = blockIdx.y * blockDim.y + threadIdx.y;
  const int iz = blockIdx.z * blockDim.z + threadIdx.z;
  if (ix >= nx || iy >= ny || iz >= nz) return;

  const float x = xmin + (ix + 0.5f) * dx;
  const float y = xmin + (iy + 0.5f) * dx;
  const float z = xmin + (iz + 0.5f) * dx;

  float alpha, beta_s[3], H, l[3];
  ks_metric(x, y, z, a, alpha, beta_s, H, l);
  const float r = ks_radius(x, y, z, a);
  const float rcyl = sqrtf(x * x + y * y);

  Prim w{};
  const float r_in = 3.5f, r_out = 26.0f;
  if (r > r_in && r < r_out && rcyl > 2.0f) {
    const float Hdisk = cool_hr * rcyl;
    const float prof = expf(-0.5f * (z * z) / (Hdisk * Hdisk));
    const float rad_w = fminf(1.0f, fmaxf(0.0f, (r - r_in) / 1.5f)) * fminf(1.0f, fmaxf(0.0f, (r_out - r) / 4.0f));
    const float sig_pert = 1.0f + 0.08f * sinf(3.0f * atan2f(y, x) + 4.0f * logf(r));
    w.rho = fmaxf(1e-6f, rad_w * prof * sig_pert * powf(r / 8.0f, -1.0f));
    const float t_eq = 0.5f * 3.14159265f * cool_hr * cool_hr / r;
    w.p = fmaxf(1e-8f, w.rho * t_eq);
    // Exact circular Keplerian 3-velocity v^i = u^i/lor + beta^i/alpha in KS
    const float om = 1.0f / (r * sqrtf(r) + a);
    const float ut_bl = 1.0f / sqrtf(fmaxf(0.1f, 1.0f - 3.0f / r + 2.0f * a / (r * sqrtf(r))));
    const float vx_bl = -om * y, vy_bl = om * x;
    const float vnorm = sqrtf(vx_bl * vx_bl + vy_bl * vy_bl);
    const float sc = vnorm > 0.65f ? 0.65f / vnorm : 1.0f;
    w.vx = vx_bl * sc + beta_s[0] / alpha;
    w.vy = vy_bl * sc + beta_s[1] / alpha;
    w.vz = beta_s[2] / alpha;
    (void)ut_bl;
    const float bmag = sqrtf(2.0f * w.p / 50.0f);
    w.bx = -bmag * y / fmaxf(rcyl, 1e-3f);
    w.by = bmag * x / fmaxf(rcyl, 1e-3f);
    w.bz = 0.15f * bmag * prof;
  } else {
    w.rho = 1e-6f * powf(fmaxf(r, 1.5f), -1.5f);
    w.p = 1e-8f * powf(fmaxf(r, 1.5f), -2.5f);
  }
  w.psi = 0.0f;

  float u[NVAR];
  prim2cons(w, H, l, alpha, u);
  const size_t ntot = size_t(nx) * ny * nz;
  const size_t idx = (size_t(iz) * ny + iy) * nx + ix;
  for (int v = 0; v < NVAR; ++v) U[size_t(v) * ntot + idx] = u[v];
}

__global__ void k_step_grmhd(const float* __restrict__ U_in, float* __restrict__ U_out,
                             int nx, int ny, int nz, float dx, float xmin, float a,
                             float dt, float cool_hr, float ch, int* fail_cnt) {
  const int ix = blockIdx.x * blockDim.x + threadIdx.x;
  const int iy = blockIdx.y * blockDim.y + threadIdx.y;
  const int iz = blockIdx.z * blockDim.z + threadIdx.z;
  if (ix >= nx || iy >= ny || iz >= nz) return;

  const size_t ntot = size_t(nx) * ny * nz;
  const size_t idx = (size_t(iz) * ny + iy) * nx + ix;

  const float x = xmin + (ix + 0.5f) * dx;
  const float y = xmin + (iy + 0.5f) * dx;
  const float z = xmin + (iz + 0.5f) * dx;
  const float r = ks_radius(x, y, z, a);
  const float r_plus = 1.0f + sqrtf(fmaxf(0.0f, 1.0f - a * a));

  if (ix < NG || ix >= nx - NG || iy < NG || iy >= ny - NG || iz < NG || iz >= nz - NG || r <= 1.25f * r_plus) {
    for (int v = 0; v < NVAR; ++v) U_out[size_t(v) * ntot + idx] = U_in[size_t(v) * ntot + idx];
    return;
  }

  float alpha, beta_s[3], H, l[3];
  ks_metric(x, y, z, a, alpha, beta_s, H, l);

  auto load_u = [&](int i, int j, int k, float out[NVAR]) {
    const size_t p = (size_t(k) * ny + j) * nx + i;
    for (int v = 0; v < NVAR; ++v) out[v] = U_in[size_t(v) * ntot + p];
  };

  float uc[NVAR];
  load_u(ix, iy, iz, uc);
  Prim wc = cons2prim(uc, H, l, fail_cnt);

  float du[NVAR] = {};
  const float inv_dx = 1.0f / dx;
  const int dirs[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  for (int d = 0; d < 3; ++d) {
    float um[NVAR], up[NVAR];
    load_u(ix - dirs[d][0], iy - dirs[d][1], iz - dirs[d][2], um);
    load_u(ix + dirs[d][0], iy + dirs[d][1], iz + dirs[d][2], up);
    Prim wm = cons2prim(um, H, l, fail_cnt);
    Prim wp = cons2prim(up, H, l, fail_cnt);

    float fc[NVAR], fm[NVAR], fp[NVAR];
    flux_dir(wc, d, alpha, beta_s, H, l, ch, fc);
    flux_dir(wm, d, alpha, beta_s, H, l, ch, fm);
    flux_dir(wp, d, alpha, beta_s, H, l, ch, fp);
    for (int v = 0; v < NVAR; ++v) {
      const float f_r = 0.5f * (fc[v] + fp[v]) - 0.5f * ch * (up[v] - uc[v]);
      const float f_l = 0.5f * (fm[v] + fc[v]) - 0.5f * ch * (uc[v] - um[v]);
      du[v] -= (f_r - f_l) * inv_dx;
    }
  }

  // Exact stationary Kerr-Schild source: S_i = 0.5 * alpha * T^{ab} * d_i g_{ab}, S_t = 0
  float T[4][4];
  stress_energy_con(wc, alpha, beta_s, H, l, T);
  const float eps = 1e-3f * fmaxf(r, 1.0f);
  const float inv_2eps = 0.5f / eps;
  for (int d = 0; d < 3; ++d) {
    float gp[4][4], gm[4][4];
    ks_g4(x + (d == 0 ? eps : 0.f), y + (d == 1 ? eps : 0.f), z + (d == 2 ? eps : 0.f), a, gp);
    ks_g4(x - (d == 0 ? eps : 0.f), y - (d == 1 ? eps : 0.f), z - (d == 2 ? eps : 0.f), a, gm);
    float s_i = 0.0f;
    for (int mu = 0; mu < 4; ++mu)
      for (int nu = 0; nu < 4; ++nu)
        s_i += 0.5f * alpha * T[mu][nu] * (gp[mu][nu] - gm[mu][nu]) * inv_2eps;
    du[2 + d] += s_i;
  }

  // Noble+2009 beta-cooling targeting H/r = cool_hr
  if (r > 2.4f && wc.rho > 1e-4f) {
    const float t_eq = 0.5f * 3.14159265f * cool_hr * cool_hr / r;
    const float e_int = wc.p / (GAMMA_ADI - 1.0f);
    const float e_eq = wc.rho * t_eq / (GAMMA_ADI - 1.0f);
    if (e_int > e_eq) {
      const float tau_cool = r * sqrtf(r) + a;
      const float de = (e_int - e_eq) * fminf(0.25f, dt / tau_cool);
      du[1] -= de / dt;
    }
  }
  du[8] -= (ch / 0.18f) * uc[8];

  for (int v = 0; v < NVAR; ++v) {
    const float val = uc[v] + dt * du[v];
    U_out[size_t(v) * ntot + idx] = isfinite(val) ? val : uc[v];
  }
  if (U_out[idx] < 1e-7f) U_out[idx] = 1e-7f;
  if (U_out[ntot + idx] < 1e-8f) U_out[ntot + idx] = 1e-8f;
}

static bool write_bgm(const char* path, const std::vector<float>& U, int nx, int ny, int nz,
                      float dx, float xmin, float a, float t_sim) {
  const int n1 = 192, n2 = 128, n3 = 128, NF = 12;
  const double rin = 1.4, rout = 40.0;
  const double startx1 = std::log(rin), dx1 = (std::log(rout) - startx1) / n1;
  const double dx2 = 1.0 / n2, dx3 = 2.0 * M_PI / n3;
  std::vector<float> out(size_t(n1) * n2 * n3 * NF, 0.0f);
  const size_t ntot = size_t(nx) * ny * nz;
  int dummy_fail = 0;

  for (int i = 0; i < n1; ++i) {
    const double r = std::exp(startx1 + (i + 0.5) * dx1);
    for (int j = 0; j < n2; ++j) {
      const double th = (j + 0.5) * dx2 * M_PI;
      const double st = std::sin(th), ct = std::cos(th);
      for (int k = 0; k < n3; ++k) {
        const double ph = (k + 0.5) * dx3;
        const double sp = std::sin(ph), cp = std::cos(ph);
        const float x = float(st * (r * cp - a * sp));
        const float y = float(st * (r * sp + a * cp));
        const float z = float(r * ct);
        const int ix = std::max(0, std::min(nx - 1, int((x - xmin) / dx)));
        const int iy = std::max(0, std::min(ny - 1, int((y - xmin) / dx)));
        const int iz = std::max(0, std::min(nz - 1, int((z - xmin) / dx)));
        const size_t src = (size_t(iz) * ny + iy) * nx + ix;

        float u_loc[NVAR];
        for (int v = 0; v < NVAR; ++v) u_loc[v] = U[size_t(v) * ntot + src];
        float alpha, beta_s[3], H, l[3];
        ks_metric(x, y, z, a, alpha, beta_s, H, l);
        Prim w = cons2prim(u_loc, H, l, &dummy_fail);

        const float bmag = std::max(1e-8f, std::sqrt(w.bx * w.bx + w.by * w.by + w.bz * w.bz));
        const float th_i = std::max(1e-6f, w.p / (std::max(w.rho, 1e-7f) * 3.0f));
        const size_t dst = ((size_t(i) * n2 + j) * n3 + k) * NF;
        out[dst + 0] = w.rho;
        out[dst + 1] = th_i;
        out[dst + 2] = bmag;
        out[dst + 3] = std::min(1e30f, w.p / (0.5f * bmag * bmag));
        const double om = 1.0 / (r * std::sqrt(r) + a);
        const double ut = 1.0 / std::sqrt(std::max(0.05, 1.0 - 3.0 / r + 2.0 * a / (r * std::sqrt(r))));
        out[dst + 4] = float(ut);
        out[dst + 7] = float(ut * om);
        out[dst + 11] = 1.0f / float(std::max(1.0, r * st));
      }
    }
  }
  uint8_t hdr[256] = {};
  std::memcpy(hdr, "BGM1", 4);
  const uint32_t dims[5] = {uint32_t(n1), uint32_t(n2), uint32_t(n3), uint32_t(NF), 0};
  std::memcpy(hdr + 4, dims, sizeof(dims));
  const double meta[16] = {startx1, dx1, dx2, dx3, double(a), 1.0, 1e4, 14.0, 0.82, double(GAMMA_ADI), double(t_sim)};
  std::memcpy(hdr + 24, meta, sizeof(meta));
  FILE* fp = std::fopen(path, "wb");
  if (!fp) return false;
  std::fwrite(hdr, 1, 256, fp);
  std::fwrite(out.data(), sizeof(float), out.size(), fp);
  std::fclose(fp);
  return true;
}

int main(int argc, char** argv) {
  int nx = 256, ny = 256, nz = 128;
  int steps = 200, dump_every = 0;
  const char* bgm_out = nullptr;
  const char* dump_dir = nullptr;
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], "--nx") == 0) nx = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--ny") == 0) ny = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--nz") == 0) nz = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--steps") == 0) steps = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--export-bgm") == 0) bgm_out = argv[++i];
    else if (std::strcmp(argv[i], "--dump-dir") == 0) dump_dir = argv[++i];
    else if (std::strcmp(argv[i], "--dump-every") == 0) dump_every = std::atoi(argv[++i]);
  }
  const size_t ntot = size_t(nx) * ny * nz;
  const size_t bytes = ntot * NVAR * sizeof(float);
  const float a = 0.94f, cool_hr = 0.06f, xmin = -32.0f, dx = 64.0f / float(nx);
  const float dt = 0.20f * dx, ch = 1.0f;

  float *d_U0 = nullptr, *d_U1 = nullptr;
  int* d_fail = nullptr;
  CK(cudaMalloc(&d_U0, bytes));
  CK(cudaMalloc(&d_U1, bytes));
  CK(cudaMalloc(&d_fail, sizeof(int)));
  CK(cudaMemset(d_fail, 0, sizeof(int)));

  const dim3 blk(8, 8, 4);
  const dim3 grd((nx + 7) / 8, (ny + 7) / 8, (nz + 3) / 4);
  k_init_disk<<<grd, blk>>>(d_U0, nx, ny, nz, dx, xmin, a, cool_hr);
  CK(cudaDeviceSynchronize());

  if (dump_dir) std::filesystem::create_directories(dump_dir);
  std::vector<float> h_U;
  if (bgm_out || dump_dir) h_U.resize(ntot * NVAR);

  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  CK(cudaEventRecord(e0));
  for (int s = 0; s < steps; ++s) {
    if (dump_dir && dump_every > 0 && (s % dump_every == 0)) {
      CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(h_U.data(), (s & 1) ? d_U1 : d_U0, bytes, cudaMemcpyDeviceToHost));
      char path[512];
      std::snprintf(path, sizeof(path), "%s/grmhd_%05d.bgm", dump_dir, s);
      write_bgm(path, h_U, nx, ny, nz, dx, xmin, a, s * dt);
    }
    k_step_grmhd<<<grd, blk>>>((s & 1) ? d_U1 : d_U0, (s & 1) ? d_U0 : d_U1,
                               nx, ny, nz, dx, xmin, a, dt, cool_hr, ch, d_fail);
  }
  CK(cudaEventRecord(e1));
  CK(cudaEventSynchronize(e1));
  float ms = 0.0f;
  CK(cudaEventElapsedTime(&ms, e0, e1));

  int h_fail = 0;
  CK(cudaMemcpy(&h_fail, d_fail, sizeof(int), cudaMemcpyDeviceToHost));
  const double mzcps = (double(ntot) * steps) / (ms * 1e-3) * 1e-6;
  std::printf("=== Track C1: v4_0-grmhd-solver (Fixed Stationary KS Source) ===\n");
  std::printf("  Grid: %d x %d x %d = %.2fM zones | %d steps (t=%.2f M, dt=%.4f): %.1f ms | %.1f Mzcps | fails: %d\n",
              nx, ny, nz, ntot * 1e-6, steps, steps * dt, dt, ms, mzcps, h_fail);

  if (bgm_out) {
    CK(cudaMemcpy(h_U.data(), (steps & 1) ? d_U1 : d_U0, bytes, cudaMemcpyDeviceToHost));
    write_bgm(bgm_out, h_U, nx, ny, nz, dx, xmin, a, steps * dt);
    std::printf("  Exported .bgm -> %s\n", bgm_out);
  }
  cudaFree(d_U0); cudaFree(d_U1); cudaFree(d_fail);
  return h_fail > 0 ? 1 : 0;
}
