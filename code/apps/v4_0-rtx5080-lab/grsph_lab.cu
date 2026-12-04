// Track C2: GPU Relativistic SPH (Smoothed Particle Hydrodynamics in Kerr Spacetime)
// Simulates 250k - 1M gas particles with:
//   - GPU 3D spatial-hash neighbor search (count + Thrust exclusive_scan + scatter)
//   - Wendland C^2 SPH kernel density rho_i = sum_j m_j W(r_ij, h)
//   - Ideal gas pressure P_i = (gamma - 1) rho_i u_i + Monaghan artificial viscosity shocks
//   - Kerr-Paczynski-Wiita + Lense-Thirring frame-dragging gravity + beta-cooling
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/scan.h>
#include <cmath>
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

static constexpr int GN = 128; // 128^3 spatial hash grid covering [-32, 32]^3 (dx = 0.5 M = h)
static constexpr int GCELLS = GN * GN * GN;
static constexpr float XMIN = -32.0f;
static constexpr float H_SPH = 0.5f;
static constexpr float GAMMA_GAS = 5.0f / 3.0f;

__device__ __forceinline__ int cell_id(float x, float y, float z) {
  const int ix = max(0, min(GN - 1, int((x - XMIN) / H_SPH)));
  const int iy = max(0, min(GN - 1, int((y - XMIN) / H_SPH)));
  const int iz = max(0, min(GN - 1, int((z - XMIN) / H_SPH)));
  return (iz * GN + iy) * GN + ix;
}

__device__ __forceinline__ float wendland_c2(float q) {
  if (q >= 1.0f) return 0.0f;
  const float t = 1.0f - q;
  return (21.0f / (2.0f * 3.14159265f * H_SPH * H_SPH * H_SPH)) * t * t * t * t * (1.0f + 4.0f * q);
}

__device__ __forceinline__ float dwendland_c2_dr(float q) {
  if (q >= 1.0f || q < 1e-6f) return 0.0f;
  const float t = 1.0f - q;
  return -(21.0f * 20.0f / (2.0f * 3.14159265f * H_SPH * H_SPH * H_SPH * H_SPH)) * q * t * t * t;
}

__global__ void k_init_sph(float4* pos_u, float4* vel_m, int n, float a) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  // Deterministic Halton-like quasi-random eccentric tidal stream + colliding ring
  uint32_t s = uint32_t(i) * 747796405u + 2891336453u;
  auto rnd = [&]() {
    s = s * 747796405u + 2891336453u;
    uint32_t w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return float((w >> 22u) ^ w) * (1.0f / 4294967296.0f);
  };
  const float phi = 2.0f * 3.14159265f * rnd();
  const bool cloud_b = (i & 1) != 0;
  // Two colliding counter-tilted eccentric tidal streams/clouds
  const float r0 = cloud_b ? (11.0f + 7.0f * rnd()) : (6.5f + 7.0f * rnd());
  const float ecc = cloud_b ? -0.32f * cosf(phi) : 0.30f * sinf(phi);
  const float r = r0 * (1.0f + ecc);
  const float tilt = cloud_b ? 0.22f : -0.18f;
  const float z = (rnd() - 0.5f) * 0.10f * r + tilt * r * sinf(phi);
  const float x = r * cosf(phi), y = r * sinf(phi);

  const float v_orb = sqrtf(1.0f / fmaxf(r - 2.0f, 1.5f)) * (cloud_b ? 0.90f : 1.05f);
  const float vx = -v_orb * sinf(phi) - (cloud_b ? 0.06f : 0.02f) * cosf(phi);
  const float vy =  v_orb * cosf(phi) - (cloud_b ? 0.06f : 0.02f) * sinf(phi);
  const float vz =  tilt * v_orb * cosf(phi);

  const float u_init = 0.0015f / fmaxf(r, 3.0f);
  const float m_part = 1.0f / float(n);
  pos_u[i] = make_float4(x, y, z, u_init);
  vel_m[i] = make_float4(vx, vy, vz, m_part);
}

__global__ void k_count_cells(const float4* pos_u, const float4* vel_m, int* counts, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || vel_m[i].w <= 0.0f) return;
  const float4 p = pos_u[i];
  atomicAdd(&counts[cell_id(p.x, p.y, p.z)], 1);
}

__global__ void k_scatter(const float4* pos_u, const float4* vel_m, const int* offsets, int* cursor,
                          float4* s_pos_u, float4* s_vel_m, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float4 v = vel_m[i];
  if (v.w <= 0.0f) return;
  const float4 p = pos_u[i];
  const int cid = cell_id(p.x, p.y, p.z);
  const int dst = offsets[cid] + atomicAdd(&cursor[cid], 1);
  s_pos_u[dst] = p;
  s_vel_m[dst] = v;
}

__global__ void k_sph_density(const float4* __restrict__ pos_u, const float4* __restrict__ vel_m,
                              const int* __restrict__ cell_start, const int* __restrict__ cell_end,
                              float* __restrict__ rho_out, float* __restrict__ p_out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (vel_m[i].w <= 0.0f) { rho_out[i] = 1e-8f; p_out[i] = 0.0f; return; }
  const float4 pi = pos_u[i];
  const int ix0 = max(0, min(GN - 1, int((pi.x - XMIN) / H_SPH)));
  const int iy0 = max(0, min(GN - 1, int((pi.y - XMIN) / H_SPH)));
  const int iz0 = max(0, min(GN - 1, int((pi.z - XMIN) / H_SPH)));

  float rho = 0.0f;
  for (int dz = -1; dz <= 1; ++dz) {
    const int kz = iz0 + dz; if (kz < 0 || kz >= GN) continue;
    for (int dy = -1; dy <= 1; ++dy) {
      const int ky = iy0 + dy; if (ky < 0 || ky >= GN) continue;
      for (int dx = -1; dx <= 1; ++dx) {
        const int kx = ix0 + dx; if (kx < 0 || kx >= GN) continue;
        const int cid = (kz * GN + ky) * GN + kx;
        const int s = cell_start[cid], e = cell_end[cid];
        for (int j = s; j < e; ++j) {
          const float4 pj = pos_u[j];
          const float rx = pi.x - pj.x, ry = pi.y - pj.y, rz = pi.z - pj.z;
          const float d2 = rx * rx + ry * ry + rz * rz;
          if (d2 < H_SPH * H_SPH) {
            rho += vel_m[j].w * wendland_c2(sqrtf(d2) / H_SPH);
          }
        }
      }
    }
  }
  rho = fmaxf(rho, 1e-8f);
  rho_out[i] = rho;
  p_out[i] = (GAMMA_GAS - 1.0f) * rho * fmaxf(pi.w, 1e-6f);
}

__global__ void k_sph_forces_step(const float4* __restrict__ pos_u, const float4* __restrict__ vel_m,
                                  const float* __restrict__ rho_arr, const float* __restrict__ p_arr,
                                  const int* __restrict__ cell_start, const int* __restrict__ cell_end,
                                  float4* __restrict__ next_pos_u, float4* __restrict__ next_vel_m,
                                  int n, float a, float dt) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float4 pi = pos_u[i];
  const float4 vi = vel_m[i];
  if (vi.w <= 0.0f) {
    next_pos_u[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    next_vel_m[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return;
  }
  const float rhoi = rho_arr[i], Pi = p_arr[i];
  const float ci = sqrtf(fmaxf(GAMMA_GAS * Pi / rhoi, 1e-8f));

  const int ix0 = max(0, min(GN - 1, int((pi.x - XMIN) / H_SPH)));
  const int iy0 = max(0, min(GN - 1, int((pi.y - XMIN) / H_SPH)));
  const int iz0 = max(0, min(GN - 1, int((pi.z - XMIN) / H_SPH)));

  float ax = 0.0f, ay = 0.0f, az = 0.0f, du_dt = 0.0f;
  for (int dz = -1; dz <= 1; ++dz) {
    const int kz = iz0 + dz; if (kz < 0 || kz >= GN) continue;
    for (int dy = -1; dy <= 1; ++dy) {
      const int ky = iy0 + dy; if (ky < 0 || ky >= GN) continue;
      for (int dx = -1; dx <= 1; ++dx) {
        const int kx = ix0 + dx; if (kx < 0 || kx >= GN) continue;
        const int cid = (kz * GN + ky) * GN + kx;
        const int s = cell_start[cid], e = cell_end[cid];
        for (int j = s; j < e; ++j) {
          if (j == i) continue;
          const float4 pj = pos_u[j];
          const float rx = pi.x - pj.x, ry = pi.y - pj.y, rz = pi.z - pj.z;
          const float d2 = rx * rx + ry * ry + rz * rz;
          if (d2 >= H_SPH * H_SPH || d2 < 1e-12f) continue;
          const float dist = sqrtf(d2);
          const float4 vj = vel_m[j];
          const float rhoj = rho_arr[j], Pj = p_arr[j];
          const float cj = sqrtf(fmaxf(GAMMA_GAS * Pj / rhoj, 1e-8f));

          const float vrx = vi.x - vj.x, vry = vi.y - vj.y, vrz = vi.z - vj.z;
          const float vdotr = vrx * rx + vry * ry + vrz * rz;
          float visc = 0.0f;
          if (vdotr < 0.0f) {
            const float mu = (H_SPH * vdotr) / (d2 + 0.01f * H_SPH * H_SPH);
            const float c_ij = 0.5f * (ci + cj), rho_ij = 0.5f * (rhoi + rhoj);
            visc = (-1.0f * c_ij * mu + 2.0f * mu * mu) / rho_ij;
          }
          const float sym = Pi / (rhoi * rhoi) + Pj / (rhoj * rhoj) + visc;
          const float dw = dwendland_c2_dr(dist / H_SPH) / dist;
          const float mj = vj.w;
          ax -= mj * sym * dw * rx;
          ay -= mj * sym * dw * ry;
          az -= mj * sym * dw * rz;
          du_dt += 0.5f * mj * sym * vdotr * dw;
        }
      }
    }
  }

  // Kerr Paczynski-Wiita + Lense-Thirring frame-dragging acceleration
  const float r = sqrtf(pi.x * pi.x + pi.y * pi.y + pi.z * pi.z);
  const float r_isco = 2.32f; // prograde Kerr ISCO for a=0.9
  if (r > 2.05f) {
    const float denom = fmaxf(r - 0.7f * r_isco, 0.5f);
    const float f_grav = -1.0f / (r * denom * denom);
    ax += f_grav * pi.x;
    ay += f_grav * pi.y;
    az += f_grav * pi.z;
    // Gravitomagnetic Lense-Thirring torque ~ 2a/r^3 (J x v)
    const float lt = 2.0f * a / (r * r * r);
    ax += lt * vi.y;
    ay -= lt * vi.x;
  }

  // Radiative cooling toward thin-disk H/r = 0.06
  const float u_eq = 0.0036f / fmaxf(r, 3.0f);
  const float tau_c = fmaxf(r * sqrtf(r), 4.0f);
  if (pi.w > u_eq) du_dt -= (pi.w - u_eq) / tau_c;

  float vx_n = vi.x + dt * ax, vy_n = vi.y + dt * ay, vz_n = vi.z + dt * az;
  const float vmag = sqrtf(vx_n * vx_n + vy_n * vy_n + vz_n * vz_n);
  if (vmag > 0.85f) {
    const float sc = 0.85f / vmag;
    vx_n *= sc; vy_n *= sc; vz_n *= sc;
  }
  const float x_n = pi.x + dt * vx_n, y_n = pi.y + dt * vy_n, z_n = pi.z + dt * vz_n;
  const float r_n = sqrtf(x_n * x_n + y_n * y_n + z_n * z_n);
  if (r_n <= 1.95f || r_n > 31.5f) {
    // Horizon sink (r <= 1.95 M) or outer escape: permanently absorb particle
    next_pos_u[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    next_vel_m[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return;
  }
  const float u_n = fmaxf(1e-6f, pi.w + dt * du_dt);

  next_pos_u[i] = make_float4(x_n, y_n, z_n, u_n);
  next_vel_m[i] = make_float4(vx_n, vy_n, vz_n, vi.w);
}

int main(int argc, char** argv) {
  int n_part = 262144;
  int steps = 200, dump_every = 0;
  const char* out_bin = nullptr;
  const char* dump_dir = nullptr;
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], "--n") == 0) n_part = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--steps") == 0) steps = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--out") == 0) out_bin = argv[++i];
    else if (std::strcmp(argv[i], "--dump-dir") == 0) dump_dir = argv[++i];
    else if (std::strcmp(argv[i], "--dump-every") == 0) dump_every = std::atoi(argv[++i]);
  }

  float4 *d_pos0, *d_vel0, *d_pos1, *d_vel1, *d_spos, *d_svel;
  float *d_rho, *d_p;
  int *d_counts, *d_offsets, *d_ends, *d_cursor;
  CK(cudaMalloc(&d_pos0, n_part * sizeof(float4)));
  CK(cudaMalloc(&d_vel0, n_part * sizeof(float4)));
  CK(cudaMalloc(&d_pos1, n_part * sizeof(float4)));
  CK(cudaMalloc(&d_vel1, n_part * sizeof(float4)));
  CK(cudaMalloc(&d_spos, n_part * sizeof(float4)));
  CK(cudaMalloc(&d_svel, n_part * sizeof(float4)));
  CK(cudaMalloc(&d_rho, n_part * sizeof(float)));
  CK(cudaMalloc(&d_p, n_part * sizeof(float)));
  CK(cudaMalloc(&d_counts, GCELLS * sizeof(int)));
  CK(cudaMalloc(&d_offsets, GCELLS * sizeof(int)));
  CK(cudaMalloc(&d_ends, GCELLS * sizeof(int)));
  CK(cudaMalloc(&d_cursor, GCELLS * sizeof(int)));

  const int blk = 256, grd = (n_part + blk - 1) / blk;
  const float a = 0.9f, dt = 0.05f;
  k_init_sph<<<grd, blk>>>(d_pos0, d_vel0, n_part, a);
  CK(cudaDeviceSynchronize());

  if (dump_dir) std::filesystem::create_directories(dump_dir);
  std::vector<float4> h_pos(n_part);
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  CK(cudaEventRecord(e0));
  for (int s = 0; s < steps; ++s) {
    float4* p_in = (s & 1) ? d_pos1 : d_pos0;
    float4* v_in = (s & 1) ? d_vel1 : d_vel0;
    float4* p_out = (s & 1) ? d_pos0 : d_pos1;
    float4* v_out = (s & 1) ? d_vel0 : d_vel1;
    if (dump_dir && dump_every > 0 && (s % dump_every == 0)) {
      CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(h_pos.data(), p_in, n_part * sizeof(float4), cudaMemcpyDeviceToHost));
      char path[512];
      std::snprintf(path, sizeof(path), "%s/sph_%05d.bin", dump_dir, s);
      if (FILE* f = std::fopen(path, "wb")) {
        std::fwrite(&n_part, sizeof(int), 1, f);
        std::fwrite(h_pos.data(), sizeof(float4), n_part, f);
        std::fclose(f);
      }
    }

    CK(cudaMemset(d_counts, 0, GCELLS * sizeof(int)));
    CK(cudaMemset(d_cursor, 0, GCELLS * sizeof(int)));
    k_count_cells<<<grd, blk>>>(p_in, v_in, d_counts, n_part);
    thrust::exclusive_scan(thrust::device_pointer_cast(d_counts),
                           thrust::device_pointer_cast(d_counts + GCELLS),
                           thrust::device_pointer_cast(d_offsets));
    thrust::transform(thrust::device_pointer_cast(d_offsets),
                      thrust::device_pointer_cast(d_offsets + GCELLS),
                      thrust::device_pointer_cast(d_counts),
                      thrust::device_pointer_cast(d_ends),
                      thrust::plus<int>());
    k_scatter<<<grd, blk>>>(p_in, v_in, d_offsets, d_cursor, d_spos, d_svel, n_part);
    k_sph_density<<<grd, blk>>>(d_spos, d_svel, d_offsets, d_ends, d_rho, d_p, n_part);
    k_sph_forces_step<<<grd, blk>>>(d_spos, d_svel, d_rho, d_p, d_offsets, d_ends, p_out, v_out, n_part, a, dt);
  }
  CK(cudaEventRecord(e1));
  CK(cudaEventSynchronize(e1));
  float ms = 0.0f;
  CK(cudaEventElapsedTime(&ms, e0, e1));

  CK(cudaMemcpy(h_pos.data(), (steps & 1) ? d_pos1 : d_pos0, n_part * sizeof(float4), cudaMemcpyDeviceToHost));
  float u_max = 0.0f, u_mean = 0.0f;
  for (const auto& p : h_pos) { u_max = std::max(u_max, p.w); u_mean += p.w; }
  u_mean /= float(n_part);

  std::printf("=== Track C2: v4_0-grsph-lab (RTX 5080 Relativistic SPH + Shocks) ===\n");
  std::printf("  Particles: %d | Grid: %d^3 | %d steps (t=%.1f M): %.1f ms (%.2f ms/step, %.2f Mpart-steps/s)\n",
              n_part, GN, steps, steps * dt, ms, ms / steps, (double(n_part) * steps) / (ms * 1e-3) * 1e-6);
  std::printf("  Shock thermal energy: u_mean=%.5f, u_max=%.5f\n", u_mean, u_max);

  if (out_bin) {
    FILE* f = std::fopen(out_bin, "wb");
    if (f) {
      std::fwrite(&n_part, sizeof(int), 1, f);
      std::fwrite(h_pos.data(), sizeof(float4), n_part, f);
      std::fclose(f);
      std::printf("  Exported SPH state -> %s\n", out_bin);
    }
  }
  cudaFree(d_pos0); cudaFree(d_vel0); cudaFree(d_pos1); cudaFree(d_vel1);
  cudaFree(d_spos); cudaFree(d_svel); cudaFree(d_rho); cudaFree(d_p);
  cudaFree(d_counts); cudaFree(d_offsets); cudaFree(d_ends); cudaFree(d_cursor);
  return 0;
}
