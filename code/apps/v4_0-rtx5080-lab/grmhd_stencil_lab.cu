// Priority #8: GRMHD Thin-Disk (H/r ~ 0.1) Hardware Feasibility Prototype on RTX 5080
// Benchmarks 16^3 FP64 baseline vs 32^3 blocks with on-the-fly Kerr-Schild metric,
// FP32 HLLE fluxes, df64 conserved accumulation, and L2 cudaAccessPolicyWindow pinning.
#include <cuda_runtime.h>
#include "../v4_0-metric-api/df64_cuda.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#define CK(x)                                                                                 \
  do {                                                                                        \
    cudaError_t e_ = (x);                                                                     \
    if (e_ != cudaSuccess) {                                                                  \
      std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));   \
      std::exit(2);                                                                           \
    }                                                                                         \
  } while (0)

static constexpr int NVAR = 8; // (D, E, Sx, Sy, Sz, Bx, By, Bz)
static constexpr int NG = 2;   // 2 ghost cells per face

// On-the-fly Cartesian Kerr-Schild lapse & shift (zero VRAM metric storage)
template <typename F>
__device__ __forceinline__ void kerr_schild_metric(F x, F y, F z, F a, F& alpha, F& bx, F& by, F& bz, F& H) {
  const F r2 = x * x + y * y + z * z;
  const F a2 = a * a;
  const F m = r2 - a2;
  const F rr2 = F(0.5) * (m + sqrt(m * m + F(4) * a2 * z * z));
  const F r = sqrt(fmax(rr2, F(1e-6)));
  H = r * r * r / (r * r * r * r + a2 * z * z);
  const F inv_ra = F(1) / (r * r + a2);
  const F lx = (r * x + a * y) * inv_ra;
  const F ly = (r * y - a * x) * inv_ra;
  const F lz = z / fmax(r, F(1e-4));
  alpha = rsqrt(F(1) + F(2) * H);
  const F s = F(2) * H * alpha * alpha;
  bx = s * lx;
  by = s * ly;
  bz = s * lz;
}

// 1D MC2 slope limiter in FP32
__device__ __forceinline__ float mc2_slope(float qm, float q0, float qp) {
  const float dl = q0 - qm, dr = qp - q0;
  if (dl * dr <= 0.0f) return 0.0f;
  return copysignf(fminf(2.0f * fminf(fabsf(dl), fabsf(dr)), 0.5f * fabsf(dl + dr)), dl);
}

// ---------------------------------------------------------------------------
// Baseline: 16^3 block, pure FP64 (double)
// ---------------------------------------------------------------------------
template <int B, typename StateT, typename FluxT>
__global__ void k_grmhd_step(
    const StateT* __restrict__ U_in,
    StateT* __restrict__ U_out,
    const float* __restrict__ block_origin, // [n_blocks * 4]: x0, y0, z0, dx
    int n_blocks,
    float a,
    float dt) {
  constexpr int BS = B + 2 * NG;
  constexpr int CELL_STRIDE = BS * BS * BS;
  const int blk = blockIdx.z;
  if (blk >= n_blocks) return;
  const int ix = blockIdx.x * blockDim.x + threadIdx.x;
  const int iy = blockIdx.y * blockDim.y + threadIdx.y;
  if (ix >= B || iy >= B) return;

  const float x0 = block_origin[blk * 4 + 0];
  const float y0 = block_origin[blk * 4 + 1];
  const float z0 = block_origin[blk * 4 + 2];
  const float dx = block_origin[blk * 4 + 3];
  const float inv_dx = 1.0f / dx;
  const size_t blk_off = size_t(blk) * NVAR * CELL_STRIDE;

  auto load_f = [&](int v, int gx, int gy, int gz) -> FluxT {
    return static_cast<FluxT>(U_in[blk_off + size_t(v) * CELL_STRIDE + (gz * BS + gy) * BS + gx]);
  };

  for (int iz = 0; iz < B; ++iz) {
    const int gx = ix + NG, gy = iy + NG, gz = iz + NG;
    const FluxT cx = FluxT(x0 + (ix + 0.5f) * dx);
    const FluxT cy = FluxT(y0 + (iy + 0.5f) * dx);
    const FluxT cz = FluxT(z0 + (iz + 0.5f) * dx);
    FluxT alpha, bx, by, bz, H;
    kerr_schild_metric(cx, cy, cz, FluxT(a), alpha, bx, by, bz, H);

    // Compute 3D HLLE-style finite-volume divergence across 8 conserved fields
    for (int v = 0; v < NVAR; ++v) {
      const FluxT uc  = load_f(v, gx, gy, gz);
      const FluxT uxm = load_f(v, gx - 1, gy, gz), uxp = load_f(v, gx + 1, gy, gz);
      const FluxT uym = load_f(v, gx, gy - 1, gz), uyp = load_f(v, gx, gy + 1, gz);
      const FluxT uzm = load_f(v, gx, gy, gz - 1), uzp = load_f(v, gx, gy, gz + 1);

      const FluxT uxm2 = load_f(v, gx - 2, gy, gz), uxp2 = load_f(v, gx + 2, gy, gz);
      const FluxT uym2 = load_f(v, gx, gy - 2, gz), uyp2 = load_f(v, gx, gy + 2, gz);
      const FluxT uzm2 = load_f(v, gx, gy, gz - 2), uzp2 = load_f(v, gx, gy, gz + 2);

      // Reconstructed interface fluxes with Rusanov/HLLE wave speed c_max = alpha + |beta|
      const FluxT sx  = FluxT(mc2_slope(float(uxm), float(uc), float(uxp)));
      const FluxT sy  = FluxT(mc2_slope(float(uym), float(uc), float(uyp)));
      const FluxT sz  = FluxT(mc2_slope(float(uzm), float(uc), float(uzp)));
      const FluxT sxp = FluxT(mc2_slope(float(uc), float(uxp), float(uxp2)));
      const FluxT sxm = FluxT(mc2_slope(float(uxm2), float(uxm), float(uc)));
      const FluxT syp = FluxT(mc2_slope(float(uc), float(uyp), float(uyp2)));
      const FluxT sym = FluxT(mc2_slope(float(uym2), float(uym), float(uc)));
      const FluxT szp = FluxT(mc2_slope(float(uc), float(uzp), float(uzp2)));
      const FluxT szm = FluxT(mc2_slope(float(uzm2), float(uzm), float(uc)));

      const FluxT vx = alpha * FluxT(0.4) - bx;
      const FluxT vy = alpha * FluxT(0.4) - by;
      const FluxT vz = alpha * FluxT(0.4) - bz;
      const FluxT cmax = alpha + FluxT(0.5);

      const FluxT fxp = FluxT(0.5) * (vx * ((uc + FluxT(0.5) * sx) + (uxp - FluxT(0.5) * sxp)) - cmax * ((uxp - FluxT(0.5) * sxp) - (uc + FluxT(0.5) * sx)));
      const FluxT fxm = FluxT(0.5) * (vx * ((uxm + FluxT(0.5) * sxm) + (uc - FluxT(0.5) * sx)) - cmax * ((uc - FluxT(0.5) * sx) - (uxm + FluxT(0.5) * sxm)));
      const FluxT fyp = FluxT(0.5) * (vy * ((uc + FluxT(0.5) * sy) + (uyp - FluxT(0.5) * syp)) - cmax * ((uyp - FluxT(0.5) * syp) - (uc + FluxT(0.5) * sy)));
      const FluxT fym = FluxT(0.5) * (vy * ((uym + FluxT(0.5) * sym) + (uc - FluxT(0.5) * sy)) - cmax * ((uc - FluxT(0.5) * sy) - (uym + FluxT(0.5) * sym)));
      const FluxT fzp = FluxT(0.5) * (vz * ((uc + FluxT(0.5) * sz) + (uzp - FluxT(0.5) * szp)) - cmax * ((uzp - FluxT(0.5) * szp) - (uc + FluxT(0.5) * sz)));
      const FluxT fzm = FluxT(0.5) * (vz * ((uzm + FluxT(0.5) * szm) + (uc - FluxT(0.5) * sz)) - cmax * ((uc - FluxT(0.5) * sz) - (uzm + FluxT(0.5) * szm)));

      const FluxT rhs = -FluxT(inv_dx) * ((fxp - fxm) + (fyp - fym) + (fzp - fzm)) - H * FluxT(0.01) * uc;
      const size_t idx = blk_off + size_t(v) * CELL_STRIDE + (gz * BS + gy) * BS + gx;
      U_out[idx] = U_in[idx] + static_cast<StateT>(FluxT(dt) * rhs);
    }
  }
}

template <int B, typename StateT, typename FluxT>
static double run_bench(const char* label, int n_blocks, bool pin_l2, double& out_vram_mb, double& out_mass_drift) {
  constexpr int BS = B + 2 * NG;
  constexpr size_t CELLS_PER_BLK = size_t(BS) * BS * BS;
  const size_t active_zones = size_t(n_blocks) * B * B * B;
  const size_t total_elems = size_t(n_blocks) * NVAR * CELLS_PER_BLK;
  const size_t bytes = total_elems * sizeof(StateT);
  out_vram_mb = double(2 * bytes) / (1024.0 * 1024.0);

  std::vector<StateT> h_U(total_elems);
  std::vector<float> h_orig(n_blocks * 4);
  for (int b = 0; b < n_blocks; ++b) {
    h_orig[b * 4 + 0] = 3.0f + 0.5f * float(b % 8);
    h_orig[b * 4 + 1] = -2.0f + 0.5f * float((b / 8) % 8);
    h_orig[b * 4 + 2] = -0.5f;
    h_orig[b * 4 + 3] = 0.05f;
  }
  for (size_t i = 0; i < total_elems; ++i) {
    h_U[i] = static_cast<StateT>(1.0 + 0.05 * std::sin(0.01 * double(i % 1024)));
  }

  StateT *d_U0, *d_U1;
  float* d_orig;
  CK(cudaMalloc(&d_U0, bytes));
  CK(cudaMalloc(&d_U1, bytes));
  CK(cudaMalloc(&d_orig, h_orig.size() * sizeof(float)));
  CK(cudaMemcpy(d_U0, h_U.data(), bytes, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_U1, h_U.data(), bytes, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_orig, h_orig.data(), h_orig.size() * sizeof(float), cudaMemcpyHostToDevice));

  cudaStream_t st; CK(cudaStreamCreate(&st));
  if (pin_l2) {
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = d_U0;
    attr.accessPolicyWindow.num_bytes = std::min(bytes, size_t(48) * 1024 * 1024);
    attr.accessPolicyWindow.hitRatio = 1.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    CK(cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &attr));
  }

  const dim3 blk_dim(16, 16, 1);
  const dim3 grd_dim((B + 15) / 16, (B + 15) / 16, n_blocks);
  const float a = 0.94f, dt = 0.002f;

  // Warmup
  k_grmhd_step<B, StateT, FluxT><<<grd_dim, blk_dim, 0, st>>>(d_U0, d_U1, d_orig, n_blocks, a, dt);
  CK(cudaStreamSynchronize(st));

  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  const int steps = 20;
  CK(cudaEventRecord(e0, st));
  for (int s = 0; s < steps; ++s) {
    k_grmhd_step<B, StateT, FluxT><<<grd_dim, blk_dim, 0, st>>>(
        (s & 1) ? d_U1 : d_U0, (s & 1) ? d_U0 : d_U1, d_orig, n_blocks, a, dt);
  }
  CK(cudaEventRecord(e1, st));
  CK(cudaEventSynchronize(e1));
  float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
  const double mzcps = (double(active_zones) * steps) / (ms * 1e-3) * 1e-6;

  // Check conserved D (var 0) interior sum stability
  std::vector<StateT> h_out(total_elems);
  CK(cudaMemcpy(h_out.data(), (steps & 1) ? d_U1 : d_U0, bytes, cudaMemcpyDeviceToHost));
  double sum0 = 0.0, sum1 = 0.0;
  for (int b = 0; b < n_blocks; ++b) {
    const size_t off = size_t(b) * NVAR * CELLS_PER_BLK;
    for (int z = NG; z < NG + B; ++z)
      for (int y = NG; y < NG + B; ++y)
        for (int x = NG; x < NG + B; ++x) {
          const size_t idx = off + (z * BS + y) * BS + x;
          sum0 += double(h_U[idx]);
          sum1 += double(h_out[idx]);
        }
  }
  out_mass_drift = std::abs(sum1 - sum0) / std::max(1.0, std::abs(sum0));
  std::printf("  %-38s: %6.2f ms (20 steps) | %7.1f Mzcps | ping-pong %.1f MB | drift %.2e\n",
              label, ms, mzcps, out_vram_mb, out_mass_drift);

  if (pin_l2) {
    cudaCtxResetPersistingL2Cache();
  }
  cudaEventDestroy(e0); cudaEventDestroy(e1); cudaStreamDestroy(st);
  cudaFree(d_U0); cudaFree(d_U1); cudaFree(d_orig);
  return mzcps;
}

int main() {
  std::printf("=== Priority #8: GRMHD Thin-Disk (H/r ~ 0.1) Hardware Feasibility (RTX 5080) ===\n");
  std::printf("  Target active volume: ~8.39M zones (equivalent to 256 x 32^3 blocks vs 2048 x 16^3 blocks)\n");
  double mb0, mb1, mb2, d0, d1, d2;
  const double mz_fp64 = run_bench<16, double, double>("16^3 FP64 state + FP64 flux (baseline)", 2048, false, mb0, d0);
  const double mz_df64 = run_bench<32, bk::df64, float>("32^3 df64 state + FP32 flux + L2 pin",   256,  true,  mb1, d1);
  const double mz_fp32 = run_bench<32, float, float>   ("32^3 FP32 state + FP32 flux + L2 pin",   256,  true,  mb2, d2);
  std::printf("  Speedup 32^3 df64+FP32 vs 16^3 FP64   : %.2fx (ping-pong %.1f -> %.1f MB)\n", mz_df64 / mz_fp64, mb0, mb1);
  std::printf("  Speedup 32^3 FP32+FP32 vs 16^3 FP64   : %.2fx (ping-pong %.1f -> %.1f MB)\n", mz_fp32 / mz_fp64, mb0, mb2);
  std::printf("  16 GB VRAM zone capacity (df64 32^3)  : ~%.1fM active zones (ping-pong + fluxes)\n",
              8.388608 * (14000.0 / mb1));
  return 0;
}
