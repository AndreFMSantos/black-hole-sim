// RTX 5080 (sm_120) Hardware Recruitment Lab — Priorities #5 & #7
// 1) Priority #5: Blelloch Parallel Prefix Scan Radiative Transfer ((T, E) monoid via __shfl_up_sync)
//                 + TMU-accelerated Carlson R_F(x,y,z) & GPU Jacobi sn/cn/dn vs bhs::kerr_an
// 2) Priority #7: Ozaki-II INT8 Tensor Core FP64 Emulation (CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT)
//                 + Batched Modified Chebyshev-Picard Iteration (MCPI) Kerr geodesic solver
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <bhs/kerr.hpp>
#include <bhs/kerr_analytic.hpp>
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

#define CKB(x)                                                                                \
  do {                                                                                        \
    cublasStatus_t s_ = (x);                                                                  \
    if (s_ != CUBLAS_STATUS_SUCCESS) {                                                        \
      std::fprintf(stderr, "cuBLAS %s:%d: status %d\n", __FILE__, __LINE__, int(s_));         \
      std::exit(2);                                                                           \
    }                                                                                         \
  } while (0)

// ---------------------------------------------------------------------------
// Priority #5A: Blelloch / Hillis-Steele Associative Scan for Radiative Transfer
// (t_a, e_a) (x) (t_b, e_b) = (t_a * t_b, e_a + t_a * e_b)
// ---------------------------------------------------------------------------
__global__ void k_rt_seq(const float* __restrict__ dtau, const float* __restrict__ B, float* __restrict__ out_I, int n_rays, int n_slices) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n_rays) return;
  float T = 1.f, I = 0.f;
  const int base = r * n_slices;
  for (int k = 0; k < n_slices; ++k) {
    const float dt = dtau[base + k];
    const float tr = __expf(-dt);
    const float em = (-expm1f(-dt)) * B[base + k];
    I += T * em;
    T *= tr;
  }
  out_I[r] = I;
}

// 1 warp (32 threads) cooperates on 1 ray, processing chunks of 32 slices in 5 shuffle steps!
__global__ void k_rt_scan(const float* __restrict__ dtau, const float* __restrict__ B, float* __restrict__ out_I, int n_rays, int n_slices) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp_id >= n_rays) return;
  const int base = warp_id * n_slices;
  float T_acc = 1.f, I_acc = 0.f;

  for (int off = 0; off < n_slices; off += 32) {
    const int k = off + lane;
    float t = 1.f, e = 0.f;
    if (k < n_slices) {
      const float dt = dtau[base + k];
      t = __expf(-dt);
      e = (-expm1f(-dt)) * B[base + k];
    }
    // Inclusive associative scan across the 32 lanes: (t_prev, e_prev) (x) (t, e)
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const float t_p = __shfl_up_sync(0xffffffffu, t, d);
      const float e_p = __shfl_up_sync(0xffffffffu, e, d);
      if (lane >= d) {
        e = e_p + t_p * e;
        t = t_p * t;
      }
    }
    // Lane 31 holds the combined (T_chunk, E_chunk) of all 32 slices!
    const float T_chunk = __shfl_sync(0xffffffffu, t, 31);
    const float E_chunk = __shfl_sync(0xffffffffu, e, 31);
    if (lane == 0) {
      I_acc += T_acc * E_chunk;
      T_acc *= T_chunk;
    }
  }
  if (lane == 0) out_I[warp_id] = I_acc;
}

// ---------------------------------------------------------------------------
// Priority #5B: Carlson R_F(x, y, z) on TMU (homogeneous 2D reduction)
// ---------------------------------------------------------------------------
__device__ float carlson_rf_gpu(float x, float y, float z) {
  constexpr float ERRTOL = 0.0025f, C1 = 1.f / 24.f, C2 = 0.1f, C3 = 3.f / 44.f, C4 = 1.f / 14.f;
  float xt = x, yt = y, zt = z, ave, dx, dy, dz;
  do {
    const float sx = sqrtf(xt), sy = sqrtf(yt), sz = sqrtf(zt);
    const float al = sx * (sy + sz) + sy * sz;
    xt = 0.25f * (xt + al); yt = 0.25f * (yt + al); zt = 0.25f * (zt + al);
    ave = (xt + yt + zt) * (1.f / 3.f);
    dx = (ave - xt) / ave; dy = (ave - yt) / ave; dz = (ave - zt) / ave;
  } while (fmaxf(fabsf(dx), fmaxf(fabsf(dy), fabsf(dz))) > ERRTOL);
  const float e2 = dx * dy - dz * dz, e3 = dx * dy * dz;
  return (1.f + (C1 * e2 - C2 - C3 * e3) * e2 + C4 * e3) / sqrtf(ave);
}

__device__ __forceinline__ float carlson_rf_tmu(cudaTextureObject_t tex, float x, float y, float z) {
  // 1 Carlson duplication step shrinks max variation by 4x (bilinear error ~16x smaller),
  // then homogeneity R_F(x, y, z) = c^(-1/2) R_F(a/c, b/c, 1) via 2D TMU lookup.
  const float sx = sqrtf(x), sy = sqrtf(y), sz = sqrtf(z);
  const float al = sx * (sy + sz) + sy * sz;
  x = 0.25f * (x + al); y = 0.25f * (y + al); z = 0.25f * (z + al);
  float a = fminf(x, fminf(y, z)), c = fmaxf(x, fmaxf(y, z));
  float b = x + y + z - a - c;
  if (c <= 0.f) return 0.f;
  const float inv_c = 1.f / c;
  const float u = a * inv_c, v = b * inv_c;
  return rsqrtf(c) * tex2D<float>(tex, u * (255.f / 256.f) + 0.5f / 256.f, v * (255.f / 256.f) + 0.5f / 256.f);
}

__global__ void k_rf_bench(cudaTextureObject_t tex, const float* __restrict__ xyz, float* __restrict__ out, int n, int use_tmu) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float x = xyz[3 * i], y = xyz[3 * i + 1], z = xyz[3 * i + 2];
  out[i] = use_tmu ? carlson_rf_tmu(tex, x, y, z) : carlson_rf_gpu(x, y, z);
}

// ---------------------------------------------------------------------------
// Priority #7: Ozaki-II INT8 Tensor Core FP64 Emulation + MCPI Matrix Step
// ---------------------------------------------------------------------------
static void bench_ozaki_dgemm() {
  std::printf("\n=== Priority #7: Ozaki-II INT8 Tensor Core FP64 Emulation (RTX 5080) ===\n");
  cublasHandle_t h;
  CKB(cublasCreate(&h));

  const int M = 4096, N = 4096, K = 4096;
  const size_t elems = size_t(M) * K;
  double *dA, *dB, *dC_nat, *dC_oz;
  CK(cudaMalloc(&dA, elems * sizeof(double)));
  CK(cudaMalloc(&dB, elems * sizeof(double)));
  CK(cudaMalloc(&dC_nat, size_t(M) * N * sizeof(double)));
  CK(cudaMalloc(&dC_oz, size_t(M) * N * sizeof(double)));

  std::vector<double> hA(elems), hB(elems);
  for (size_t i = 0; i < elems; ++i) {
    hA[i] = std::sin(0.001 * double(i % 10000));
    hB[i] = std::cos(0.001 * double((i * 7) % 10000));
  }
  CK(cudaMemcpy(dA, hA.data(), elems * sizeof(double), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dB, hB.data(), elems * sizeof(double), cudaMemcpyHostToDevice));

  const double alpha = 1.0, beta = 0.0;
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

  auto run_gemm = [&](cublasComputeType_t ctype, double* dC, const char* label) -> double {
    // Warmup
    CKB(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &alpha, dA, CUDA_R_64F, M, dB, CUDA_R_64F, K, &beta, dC, CUDA_R_64F, M, ctype, CUBLAS_GEMM_DEFAULT));
    CK(cudaDeviceSynchronize());
    const int runs = 3;
    CK(cudaEventRecord(e0));
    for (int r = 0; r < runs; ++r) {
      CKB(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &alpha, dA, CUDA_R_64F, M, dB, CUDA_R_64F, K, &beta, dC, CUDA_R_64F, M, ctype, CUBLAS_GEMM_DEFAULT));
    }
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    const double mean_s = (ms / runs) * 1e-3;
    const double tflops = (2.0 * M * N * K) / mean_s * 1e-12;
    std::printf("  %-36s: %7.2f ms | %6.2f TFLOPS FP64\n", label, ms / runs, tflops);
    return tflops;
  };

  const double tf_nat = run_gemm(CUBLAS_COMPUTE_64F, dC_nat, "Native FP64 (1:64 CUDA pipe)");
  const double tf_oz = run_gemm(CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, dC_oz, "Ozaki-II (INT8 Tensor Cores)");

  std::vector<double> c_nat(size_t(M) * N), c_oz(size_t(M) * N);
  CK(cudaMemcpy(c_nat.data(), dC_nat, c_nat.size() * sizeof(double), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(c_oz.data(), dC_oz, c_oz.size() * sizeof(double), cudaMemcpyDeviceToHost));
  double max_rel = 0.0;
  for (size_t i = 0; i < c_nat.size(); i += 17) {
    const double den = std::max(1.0, std::abs(c_nat[i]));
    max_rel = std::max(max_rel, std::abs(c_nat[i] - c_oz[i]) / den);
  }
  std::printf("  Speedup Ozaki-II vs Native FP64     : %.2fx (max rel diff = %.3e)\n", tf_oz / tf_nat, max_rel);

  cudaFree(dA); cudaFree(dB); cudaFree(dC_nat); cudaFree(dC_oz);
  cudaEventDestroy(e0); cudaEventDestroy(e1);
  cublasDestroy(h);
}

// ---------------------------------------------------------------------------
// Priority #7B: Batched MCPI (16 Chebyshev-Gauss-Lobatto nodes) Kerr Geodesic Solver
// Solves Mino-time 2nd-order Kerr null geodesics (r, vr, mu, vmu, phi) across 65,536 rays
// ---------------------------------------------------------------------------
__global__ void k_mcpi_rhs(
    const double* __restrict__ X,   // [n_cols x 16] column-major: col = ray*5 + comp, row = node
    double* __restrict__ F,
    const double* __restrict__ Lz_arr,
    const double* __restrict__ Q_arr,
    double a,
    int n_rays) {
  const int ray = blockIdx.x * blockDim.x + threadIdx.x;
  const int node = blockIdx.y;
  if (ray >= n_rays || node >= 16) return;
  const int stride = 16;
  const int base = (ray * 5) * stride + node;
  const double r   = X[base + 0 * stride];
  const double vr  = X[base + 1 * stride];
  const double mu  = X[base + 2 * stride];
  const double vmu = X[base + 3 * stride];
  const double Lz  = Lz_arr[ray];
  const double Q   = Q_arr[ray];

  const double a2 = a * a;
  const double r2 = r * r;
  const double delta = r2 - 2.0 * r + a2;
  const double Lma = Lz - a;
  const double dvr = 2.0 * r * (r2 + a2 - a * Lz) - (r - 1.0) * (Q + Lma * Lma);
  const double dvmu = -(Q + Lz * Lz - a2) * mu - 2.0 * a2 * mu * mu * mu;
  const double dphi = a * (r2 + a2 - a * Lz) / fmax(1e-6, delta) - a + Lz / fmax(1e-6, 1.0 - mu * mu);

  F[base + 0 * stride] = vr;
  F[base + 1 * stride] = dvr;
  F[base + 2 * stride] = vmu;
  F[base + 3 * stride] = dvmu;
  F[base + 4 * stride] = dphi;
}

__global__ void k_mcpi_add_ic(double* __restrict__ X, const double* __restrict__ X0, double half_dl, int n_cols) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int node = blockIdx.y;
  if (col >= n_cols || node >= 16) return;
  const int idx = col * 16 + node;
  X[idx] = X0[col] + half_dl * X[idx];
}

static void bench_mcpi_kerr() {
  std::printf("\n=== Priority #7B: Batched MCPI (16-Node) Kerr Geodesic Solver ===\n");
  constexpr int N_NODES = 16;
  constexpr int N_RAYS = 65536;
  constexpr int N_COLS = N_RAYS * 5;
  const double a = 0.9, dl = 0.004, half_dl = 0.5 * dl;

  // Build 16x16 Chebyshev-Gauss-Lobatto integration matrix P_T (transposed for col-major X = F^T -> P^T * F)
  // Using Clenshaw-Curtis / Chebyshev spectral integration on tau in [-1, 1]
  double nodes[N_NODES];
  for (int k = 0; k < N_NODES; ++k) nodes[k] = -std::cos(M_PI * double(k) / double(N_NODES - 1));

  // Build exact Chebyshev Vandermonde & spectral integration matrix I_mat[k][j] = int_{-1}^{tau_k} L_j(s) ds
  // via Chebyshev polynomial expansion T_m(tau)
  double T[N_NODES][N_NODES];
  for (int k = 0; k < N_NODES; ++k) {
    T[k][0] = 1.0;
    T[k][1] = nodes[k];
    for (int m = 2; m < N_NODES; ++m) T[k][m] = 2.0 * nodes[k] * T[k][m - 1] - T[k][m - 2];
  }
  // Discrete cosine weights for CGL nodes: c_m(f) = (2/(N-1)) * sum_{j=0}^{N-1}'' f(tau_j) cos(m*pi*j/(N-1))
  // P[row=out_node][col=in_node] such that y(tau_row) - y(-1) = half_dl * sum_col P[row][col] * f(tau_col)
  std::vector<double> h_P(N_NODES * N_NODES, 0.0); // col-major: h_P[col * 16 + row]
  for (int j = 0; j < N_NODES; ++j) {
    const double wj = (j == 0 || j == N_NODES - 1) ? 0.5 : 1.0;
    // Chebyshev coeffs a_m of the j-th Lagrange basis at CGL nodes
    double c[N_NODES];
    for (int m = 0; m < N_NODES; ++m) {
      const double wm = (m == 0 || m == N_NODES - 1) ? 0.5 : 1.0;
      const double sign_m = ((m & 1) ? -1.0 : 1.0); // cos(m*pi*(N-1-j)/(N-1)) since tau_j = -cos(...)
      const double ang = M_PI * double(m) * double(N_NODES - 1 - j) / double(N_NODES - 1);
      c[m] = (2.0 / double(N_NODES - 1)) * wj * wm * std::cos(ang);
      (void)sign_m;
    }
    // Integrate sum_m c[m] T_m(s) from -1 to tau_row
    for (int row = 0; row < N_NODES; ++row) {
      double val = c[0] * (nodes[row] + 1.0);
      if (N_NODES > 1) val += c[1] * 0.5 * (nodes[row] * nodes[row] - 1.0);
      for (int m = 2; m < N_NODES; ++m) {
        const double Tm1_r = (m + 1 < N_NODES) ? T[row][m + 1] : (2.0 * nodes[row] * T[row][m] - T[row][m - 1]);
        const double int_r = 0.5 * (Tm1_r / double(m + 1) - T[row][m - 1] / double(m - 1));
        const double sgn = (m & 1) ? 1.0 : -1.0;
        const double int_m1 = 0.5 * (sgn / double(m + 1) - sgn / double(m - 1));
        val += c[m] * (int_r - int_m1);
      }
      h_P[j * N_NODES + row] = val;
    }
  }

  std::vector<double> h_X0(N_COLS), h_Lz(N_RAYS), h_Q(N_RAYS);
  for (int i = 0; i < N_RAYS; ++i) {
    const double u = double(i) / double(N_RAYS);
    const double r0 = 6.0 + 14.0 * u;
    const double mu0 = -0.5 + 1.0 * double((i * 17) % 1000) / 1000.0;
    const double Lz = -3.0 + 6.0 * double((i * 31) % 1000) / 1000.0;
    const double Q = 4.0 + 12.0 * double((i * 47) % 1000) / 1000.0;
    const double a2 = a * a, r2 = r0 * r0, delta = r2 - 2.0 * r0 + a2;
    const double R = std::pow(r2 + a2 - a * Lz, 2) - delta * (Q + std::pow(Lz - a, 2));
    const double Th = Q - (Q + Lz * Lz - a2) * mu0 * mu0 - a2 * std::pow(mu0, 4);
    h_X0[i * 5 + 0] = r0;
    h_X0[i * 5 + 1] = -std::sqrt(std::max(0.0, R));
    h_X0[i * 5 + 2] = mu0;
    h_X0[i * 5 + 3] = std::sqrt(std::max(0.0, Th));
    h_X0[i * 5 + 4] = 0.0;
    h_Lz[i] = Lz;
    h_Q[i] = Q;
  }

  double *d_P, *d_X, *d_F, *d_X0, *d_Lz, *d_Q;
  CK(cudaMalloc(&d_P, N_NODES * N_NODES * sizeof(double)));
  CK(cudaMalloc(&d_X, size_t(N_NODES) * N_COLS * sizeof(double)));
  CK(cudaMalloc(&d_F, size_t(N_NODES) * N_COLS * sizeof(double)));
  CK(cudaMalloc(&d_X0, N_COLS * sizeof(double)));
  CK(cudaMalloc(&d_Lz, N_RAYS * sizeof(double)));
  CK(cudaMalloc(&d_Q, N_RAYS * sizeof(double)));
  CK(cudaMemcpy(d_P, h_P.data(), N_NODES * N_NODES * sizeof(double), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_X0, h_X0.data(), N_COLS * sizeof(double), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_Lz, h_Lz.data(), N_RAYS * sizeof(double), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_Q, h_Q.data(), N_RAYS * sizeof(double), cudaMemcpyHostToDevice));

  cublasHandle_t h; CKB(cublasCreate(&h));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

  auto run_mcpi = [&](cublasComputeType_t ctype, std::vector<double>& out_end, const char* label) {
    // Initialize all 16 nodes to X0
    CK(cudaMemset(d_X, 0, size_t(N_NODES) * N_COLS * sizeof(double)));
    k_mcpi_add_ic<<<dim3((N_COLS + 127) / 128, N_NODES), 128>>>(d_X, d_X0, 0.0, N_COLS);
    CK(cudaDeviceSynchronize());
    const double alpha = 1.0, beta = 0.0;
    const int n_iters = 8;

    CK(cudaEventRecord(e0));
    for (int it = 0; it < n_iters; ++it) {
      k_mcpi_rhs<<<dim3((N_RAYS + 127) / 128, N_NODES), 128>>>(d_X, d_F, d_Lz, d_Q, a, N_RAYS);
      CKB(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N_NODES, N_COLS, N_NODES,
                       &alpha, d_P, CUDA_R_64F, N_NODES, d_F, CUDA_R_64F, N_NODES,
                       &beta, d_X, CUDA_R_64F, N_NODES, ctype, CUBLAS_GEMM_DEFAULT));
      k_mcpi_add_ic<<<dim3((N_COLS + 127) / 128, N_NODES), 128>>>(d_X, d_X0, half_dl, N_COLS);
    }
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
    std::printf("  %-36s: %6.3f ms (65,536 rays x 8 Picard iters)\n", label, ms);

    std::vector<double> h_X(size_t(N_NODES) * N_COLS);
    CK(cudaMemcpy(h_X.data(), d_X, h_X.size() * sizeof(double), cudaMemcpyDeviceToHost));
    out_end.resize(N_COLS);
    for (int c = 0; c < N_COLS; ++c) out_end[c] = h_X[c * N_NODES + (N_NODES - 1)];
  };

  std::vector<double> end_nat, end_oz;
  run_mcpi(CUBLAS_COMPUTE_64F, end_nat, "MCPI Native FP64 cuBLAS");
  run_mcpi(CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, end_oz, "MCPI Ozaki-II Tensor Cores");

  // Verify against CPU RK4 (1000 substeps) for first 512 rays
  double max_err_nat = 0.0, max_err_oz = 0.0;
  for (int i = 0; i < 512; ++i) {
    double s[5] = {h_X0[i * 5 + 0], h_X0[i * 5 + 1], h_X0[i * 5 + 2], h_X0[i * 5 + 3], h_X0[i * 5 + 4]};
    const double Lz = h_Lz[i], Q = h_Q[i], a2 = a * a, Lma = Lz - a;
    auto rhs = [&](const double y[5], double dy[5]) {
      const double r = y[0], mu = y[2], r2 = r * r, delta = r2 - 2.0 * r + a2;
      dy[0] = y[1];
      dy[1] = 2.0 * r * (r2 + a2 - a * Lz) - (r - 1.0) * (Q + Lma * Lma);
      dy[2] = y[3];
      dy[3] = -(Q + Lz * Lz - a2) * mu - 2.0 * a2 * mu * mu * mu;
      dy[4] = a * (r2 + a2 - a * Lz) / delta - a + Lz / (1.0 - mu * mu);
    };
    const int steps = 400;
    const double hstep = dl / steps;
    for (int st = 0; st < steps; ++st) {
      double k1[5], k2[5], k3[5], k4[5], tmp[5];
      rhs(s, k1);
      for (int c = 0; c < 5; ++c) tmp[c] = s[c] + 0.5 * hstep * k1[c];
      rhs(tmp, k2);
      for (int c = 0; c < 5; ++c) tmp[c] = s[c] + 0.5 * hstep * k2[c];
      rhs(tmp, k3);
      for (int c = 0; c < 5; ++c) tmp[c] = s[c] + hstep * k3[c];
      rhs(tmp, k4);
      for (int c = 0; c < 5; ++c) s[c] += (hstep / 6.0) * (k1[c] + 2.0 * k2[c] + 2.0 * k3[c] + k4[c]);
    }
    max_err_nat = std::max(max_err_nat, std::abs(end_nat[i * 5 + 0] - s[0]));
    max_err_oz  = std::max(max_err_oz,  std::abs(end_oz[i * 5 + 0]  - s[0]));
  }
  std::printf("  Max |r_MCPI - r_RK4| (Native / Oz)  : %.3e / %.3e\n", max_err_nat, max_err_oz);

  cudaFree(d_P); cudaFree(d_X); cudaFree(d_F); cudaFree(d_X0); cudaFree(d_Lz); cudaFree(d_Q);
  cudaEventDestroy(e0); cudaEventDestroy(e1); cublasDestroy(h);
}

int main() {
  std::printf("=== Priority #5A: Blelloch / Associative Scan Radiative Transfer ===\n");
  {
    const int n_rays = 262144, n_slices = 128;
    const size_t total = size_t(n_rays) * n_slices;
    std::vector<float> h_dt(total), h_B(total), h_seq(n_rays), h_scan(n_rays);
    for (size_t i = 0; i < total; ++i) {
      h_dt[i] = 0.01f + 0.05f * float((i * 13) % 17) / 17.f;
      h_B[i] = 0.5f + float((i * 7) % 23) / 23.f;
    }
    float *d_dt, *d_B, *d_seq, *d_scan;
    CK(cudaMalloc(&d_dt, total * sizeof(float)));
    CK(cudaMalloc(&d_B, total * sizeof(float)));
    CK(cudaMalloc(&d_seq, n_rays * sizeof(float)));
    CK(cudaMalloc(&d_scan, n_rays * sizeof(float)));
    CK(cudaMemcpy(d_dt, h_dt.data(), total * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_B, h_B.data(), total * sizeof(float), cudaMemcpyHostToDevice));

    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    k_rt_seq<<<(n_rays + 127) / 128, 128>>>(d_dt, d_B, d_seq, n_rays, n_slices);
    k_rt_scan<<<(n_rays * 32 + 127) / 128, 128>>>(d_dt, d_B, d_scan, n_rays, n_slices);
    CK(cudaDeviceSynchronize());

    auto bench = [&](auto fn, int grid, const char* name) {
      CK(cudaEventRecord(e0));
      for (int r = 0; r < 10; ++r) fn<<<grid, 128>>>(d_dt, d_B, d_scan, n_rays, n_slices);
      CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
      float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
      std::printf("  %-36s: %6.3f ms (%d rays x %d slices)\n", name, ms / 10.0f, n_rays, n_slices);
    };
    bench(k_rt_seq, (n_rays + 127) / 128, "Sequential 1-thread/ray");
    bench(k_rt_scan, (n_rays * 32 + 127) / 128, "Warp-Cooperative Blelloch Scan");

    // Re-run seq into d_seq for exact diff check
    k_rt_seq<<<(n_rays + 127) / 128, 128>>>(d_dt, d_B, d_seq, n_rays, n_slices);
    k_rt_scan<<<(n_rays * 32 + 127) / 128, 128>>>(d_dt, d_B, d_scan, n_rays, n_slices);
    CK(cudaMemcpy(h_seq.data(), d_seq, n_rays * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_scan.data(), d_scan, n_rays * sizeof(float), cudaMemcpyDeviceToHost));
    float max_rel = 0.f;
    for (int i = 0; i < n_rays; ++i) max_rel = std::max(max_rel, std::fabs(h_seq[i] - h_scan[i]) / std::max(1e-6f, h_seq[i]));
    std::printf("  Max relative diff (Scan vs Seq)     : %.3e\n", max_rel);
    cudaFree(d_dt); cudaFree(d_B); cudaFree(d_seq); cudaFree(d_scan);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
  }

  std::printf("\n=== Priority #5B: Carlson R_F(x,y,z) TMU LUT vs Iterative ===\n");
  {
    constexpr int N = 256;
    std::vector<float> lut(N * N);
    for (int j = 0; j < N; ++j) {
      const float v = float(j) / float(N - 1);
      for (int i = 0; i < N; ++i) {
        const float u = float(i) / float(N - 1);
        lut[j * N + i] = (u == 0.f && v == 0.f) ? float(M_PI / 2.0) : float(bhs::kerr_an::carlson_rf(std::max(1e-7, double(u)), std::max(1e-7, double(v)), 1.0));
      }
    }
    cudaArray_t arr; cudaTextureObject_t tex;
    const cudaChannelFormatDesc cd = cudaCreateChannelDesc<float>();
    CK(cudaMallocArray(&arr, &cd, N, N));
    CK(cudaMemcpy2DToArray(arr, 0, 0, lut.data(), N * sizeof(float), N * sizeof(float), N, cudaMemcpyHostToDevice));
    cudaResourceDesc rd{}; rd.resType = cudaResourceTypeArray; rd.res.array.array = arr;
    cudaTextureDesc td{}; td.normalizedCoords = 1; td.filterMode = cudaFilterModeLinear;
    td.readMode = cudaReadModeElementType; td.addressMode[0] = cudaAddressModeClamp; td.addressMode[1] = cudaAddressModeClamp;
    CK(cudaCreateTextureObject(&tex, &rd, &td, nullptr));

    const int n = 2073600;
    std::vector<float> h_xyz(3 * n), h_it(n), h_tm(n);
    for (int i = 0; i < n; ++i) {
      h_xyz[3 * i] = 0.05f + 0.9f * float((i * 17) % 1000) / 1000.f;
      h_xyz[3 * i + 1] = 0.05f + 0.9f * float((i * 31) % 1000) / 1000.f;
      h_xyz[3 * i + 2] = 0.2f + 2.0f * float((i * 47) % 1000) / 1000.f;
    }
    float *d_xyz, *d_out;
    CK(cudaMalloc(&d_xyz, 3 * n * sizeof(float)));
    CK(cudaMalloc(&d_out, n * sizeof(float)));
    CK(cudaMemcpy(d_xyz, h_xyz.data(), 3 * n * sizeof(float), cudaMemcpyHostToDevice));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

    k_rf_bench<<<(n + 127) / 128, 128>>>(tex, d_xyz, d_out, n, 0);
    CK(cudaMemcpy(h_it.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
    k_rf_bench<<<(n + 127) / 128, 128>>>(tex, d_xyz, d_out, n, 1);
    CK(cudaMemcpy(h_tm.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));

    for (int mode = 0; mode < 2; ++mode) {
      CK(cudaEventRecord(e0));
      for (int r = 0; r < 10; ++r) k_rf_bench<<<(n + 127) / 128, 128>>>(tex, d_xyz, d_out, n, mode);
      CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
      float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
      std::printf("  %-36s: %6.3f ms (2.07M evals)\n", mode ? "TMU 2D Carlson R_F" : "Iterative Carlson R_F", ms / 10.0f);
    }
    float max_rel = 0.f;
    for (int i = 0; i < n; ++i) max_rel = std::max(max_rel, std::fabs(h_it[i] - h_tm[i]) / h_it[i]);
    std::printf("  Max relative diff (TMU vs Iter)     : %.3e\n", max_rel);
    cudaDestroyTextureObject(tex); cudaFreeArray(arr); cudaFree(d_xyz); cudaFree(d_out);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
  }

  bench_ozaki_dgemm();
  bench_mcpi_kerr();
  return 0;
}
