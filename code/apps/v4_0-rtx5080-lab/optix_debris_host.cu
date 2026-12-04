// Priority #6: Hardware RT Cores (OptiX 9.1 Sphere BVH) vs CUDA 64^3 Uniform-Grid Ray-Debris Traversal
#include <cuda.h>
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#define CK(x)                                                                                 \
  do {                                                                                        \
    cudaError_t e_ = (x);                                                                     \
    if (e_ != cudaSuccess) {                                                                  \
      std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));   \
      std::exit(2);                                                                           \
    }                                                                                         \
  } while (0)

#define CKO(x)                                                                                \
  do {                                                                                        \
    OptixResult r_ = (x);                                                                     \
    if (r_ != OPTIX_SUCCESS) {                                                                \
      std::fprintf(stderr, "OptiX %s:%d: %s (%d)\n", __FILE__, __LINE__, optixGetErrorName(r_), int(r_)); \
      std::exit(2);                                                                           \
    }                                                                                         \
  } while (0)

struct LaunchParams {
  OptixTraversableHandle handle;
  const float4* rays_o;
  const float4* rays_d;
  float2* out_hit;
  unsigned int width;
  unsigned int height;
};

template <typename T>
struct SbtRecord {
  __align__(OPTIX_SBT_RECORD_ALIGNMENT) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
  T data;
};
struct EmptyData {};

// ---------------------------------------------------------------------------
// CUDA Uniform-Grid (64^3 DDA) Sphere Traversal Baseline for Comparison
// ---------------------------------------------------------------------------
static constexpr int GRID_N = 64;
static constexpr float GRID_MIN = -32.0f;
static constexpr float GRID_MAX = 32.0f;
static constexpr float CELL_SZ = (GRID_MAX - GRID_MIN) / float(GRID_N);

__device__ __forceinline__ float intersect_sphere(float3 ro, float3 rd, float tmin, float tmax, float3 c, float r) {
  const float3 oc = make_float3(ro.x - c.x, ro.y - c.y, ro.z - c.z);
  const float b = oc.x * rd.x + oc.y * rd.y + oc.z * rd.z;
  const float cval = oc.x * oc.x + oc.y * oc.y + oc.z * oc.z - r * r;
  const float disc = b * b - cval;
  if (disc < 0.0f) return -1.0f;
  const float sd = sqrtf(disc);
  float t = -b - sd;
  if (t >= tmin && t <= tmax) return t;
  t = -b + sd;
  if (t >= tmin && t <= tmax) return t;
  return -1.0f;
}

__global__ void k_cuda_dda_spheres(
    const float4* __restrict__ rays_o,
    const float4* __restrict__ rays_d,
    const float3* __restrict__ centers,
    const float* __restrict__ radii,
    const int* __restrict__ cell_start,
    const int* __restrict__ cell_end,
    const int* __restrict__ cell_prims,
    float2* __restrict__ out_hit,
    unsigned int n_rays) {
  const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_rays) return;
  const float4 o4 = rays_o[i];
  const float4 d4 = rays_d[i];
  const float3 ro = make_float3(o4.x, o4.y, o4.z);
  const float3 rd = make_float3(d4.x, d4.y, d4.z);
  float t_best = d4.w;
  unsigned int best_id = 0xFFFFFFFFu;

  // Ray-box clip against [GRID_MIN, GRID_MAX]^3
  float t0 = o4.w, t1 = d4.w;
  const float invx = (fabsf(rd.x) > 1e-8f) ? (1.0f / rd.x) : 1e8f;
  const float invy = (fabsf(rd.y) > 1e-8f) ? (1.0f / rd.y) : 1e8f;
  const float invz = (fabsf(rd.z) > 1e-8f) ? (1.0f / rd.z) : 1e8f;
  auto clip_axis = [&](float o, float inv, float& tmin, float& tmax) {
    float a = (GRID_MIN - o) * inv;
    float b = (GRID_MAX - o) * inv;
    if (a > b) { float tmp = a; a = b; b = tmp; }
    tmin = fmaxf(tmin, a);
    tmax = fminf(tmax, b);
  };
  clip_axis(ro.x, invx, t0, t1);
  clip_axis(ro.y, invy, t0, t1);
  clip_axis(ro.z, invz, t0, t1);

  if (t0 <= t1) {
    const float3 p = make_float3(ro.x + rd.x * (t0 + 1e-4f), ro.y + rd.y * (t0 + 1e-4f), ro.z + rd.z * (t0 + 1e-4f));
    int ix = min(GRID_N - 1, max(0, int(floorf((p.x - GRID_MIN) / CELL_SZ))));
    int iy = min(GRID_N - 1, max(0, int(floorf((p.y - GRID_MIN) / CELL_SZ))));
    int iz = min(GRID_N - 1, max(0, int(floorf((p.z - GRID_MIN) / CELL_SZ))));
    const int sx = (rd.x >= 0.0f) ? 1 : -1;
    const int sy = (rd.y >= 0.0f) ? 1 : -1;
    const int sz = (rd.z >= 0.0f) ? 1 : -1;
    float tmx = (GRID_MIN + float(ix + (sx > 0 ? 1 : 0)) * CELL_SZ - ro.x) * invx;
    float tmy = (GRID_MIN + float(iy + (sy > 0 ? 1 : 0)) * CELL_SZ - ro.y) * invy;
    float tmz = (GRID_MIN + float(iz + (sz > 0 ? 1 : 0)) * CELL_SZ - ro.z) * invz;
    const float tdx = fabsf(CELL_SZ * invx);
    const float tdy = fabsf(CELL_SZ * invy);
    const float tdz = fabsf(CELL_SZ * invz);

    for (int step = 0; step < 3 * GRID_N; ++step) {
      const int cid = (iz * GRID_N + iy) * GRID_N + ix;
      const int s = cell_start[cid], e = cell_end[cid];
      for (int k = s; k < e; ++k) {
        const unsigned int pid = unsigned(cell_prims[k]);
        const float t = intersect_sphere(ro, rd, o4.w, t_best, centers[pid], radii[pid]);
        if (t > 0.0f && t < t_best) {
          t_best = t;
          best_id = pid;
        }
      }
      const float t_next = fminf(tmx, fminf(tmy, tmz));
      if (t_next > t_best || t_next > t1) break;
      if (tmx <= tmy && tmx <= tmz) { ix += sx; tmx += tdx; if (ix < 0 || ix >= GRID_N) break; }
      else if (tmy <= tmz)          { iy += sy; tmy += tdy; if (iy < 0 || iy >= GRID_N) break; }
      else                          { iz += sz; tmz += tdz; if (iz < 0 || iz >= GRID_N) break; }
    }
  }
  out_hit[i] = make_float2((best_id == 0xFFFFFFFFu) ? -1.0f : t_best, __uint_as_float(best_id));
}

int main() {
  std::printf("=== Priority #6: Hardware RT Cores (OptiX 9.1 Sphere BVH) vs CUDA 64^3 DDA ===\n");
  constexpr unsigned int W = 1920, H = 1080, N_RAYS = W * H;
  constexpr unsigned int N_SPHERES = 200000;

  // Generate 200,000 tidal debris test particles along a relativistic stream r in [3, 25]
  std::vector<float3> h_centers(N_SPHERES);
  std::vector<float> h_radii(N_SPHERES);
  for (unsigned int i = 0; i < N_SPHERES; ++i) {
    const float u = float(i) / float(N_SPHERES);
    const float phi = u * 18.0f * 3.14159265f;
    const float r = 3.2f + 22.0f * u + 0.8f * std::sin(7.0f * phi);
    const float y = 1.8f * std::sin(2.0f * phi + float(i % 13)) * std::exp(-0.04f * r);
    const float jx = 0.35f * std::sin(float(i * 17));
    const float jz = 0.35f * std::cos(float(i * 31));
    h_centers[i] = make_float3(r * std::cos(phi) + jx, y, r * std::sin(phi) + jz);
    h_radii[i] = 0.04f + 0.06f * float(i % 7) / 6.0f;
  }

  // Generate 1920x1080 camera rays from (0, 6, -30) looking at origin
  std::vector<float4> h_ro(N_RAYS), h_rd(N_RAYS);
  const float3 cam = make_float3(0.0f, 6.0f, -30.0f);
  const float3 fwd = make_float3(0.0f, -6.0f / std::sqrt(36.0f + 900.0f), 30.0f / std::sqrt(36.0f + 900.0f));
  const float3 right = make_float3(1.0f, 0.0f, 0.0f);
  const float3 up = make_float3(0.0f, fwd.z, -fwd.y);
  const float aspect = float(W) / float(H);
  const float fov_scale = std::tan(0.5f * 45.0f * 3.14159265f / 180.0f);
  for (unsigned int y = 0; y < H; ++y) {
    const float ny = (1.0f - 2.0f * (float(y) + 0.5f) / float(H)) * fov_scale;
    for (unsigned int x = 0; x < W; ++x) {
      const float nx = (2.0f * (float(x) + 0.5f) / float(W) - 1.0f) * aspect * fov_scale;
      float dx = fwd.x + nx * right.x + ny * up.x;
      float dy = fwd.y + nx * right.y + ny * up.y;
      float dz = fwd.z + nx * right.z + ny * up.z;
      const float inv = 1.0f / std::sqrt(dx * dx + dy * dy + dz * dz);
      const unsigned int idx = y * W + x;
      h_ro[idx] = make_float4(cam.x, cam.y, cam.z, 0.01f);
      h_rd[idx] = make_float4(dx * inv, dy * inv, dz * inv, 100.0f);
    }
  }

  float3* d_centers; float* d_radii;
  float4 *d_ro, *d_rd;
  float2 *d_out_rt, *d_out_dda;
  CK(cudaMalloc(&d_centers, N_SPHERES * sizeof(float3)));
  CK(cudaMalloc(&d_radii, N_SPHERES * sizeof(float)));
  CK(cudaMalloc(&d_ro, N_RAYS * sizeof(float4)));
  CK(cudaMalloc(&d_rd, N_RAYS * sizeof(float4)));
  CK(cudaMalloc(&d_out_rt, N_RAYS * sizeof(float2)));
  CK(cudaMalloc(&d_out_dda, N_RAYS * sizeof(float2)));
  CK(cudaMemcpy(d_centers, h_centers.data(), N_SPHERES * sizeof(float3), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_radii, h_radii.data(), N_SPHERES * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_ro, h_ro.data(), N_RAYS * sizeof(float4), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_rd, h_rd.data(), N_RAYS * sizeof(float4), cudaMemcpyHostToDevice));

  // Build CPU 64^3 uniform grid for CUDA DDA comparison
  const int n_cells = GRID_N * GRID_N * GRID_N;
  std::vector<std::vector<int>> buckets(n_cells);
  for (unsigned int i = 0; i < N_SPHERES; ++i) {
    const float3 c = h_centers[i];
    const float r = h_radii[i];
    int x0 = std::max(0, int(std::floor((c.x - r - GRID_MIN) / CELL_SZ)));
    int x1 = std::min(GRID_N - 1, int(std::floor((c.x + r - GRID_MIN) / CELL_SZ)));
    int y0 = std::max(0, int(std::floor((c.y - r - GRID_MIN) / CELL_SZ)));
    int y1 = std::min(GRID_N - 1, int(std::floor((c.y + r - GRID_MIN) / CELL_SZ)));
    int z0 = std::max(0, int(std::floor((c.z - r - GRID_MIN) / CELL_SZ)));
    int z1 = std::min(GRID_N - 1, int(std::floor((c.z + r - GRID_MIN) / CELL_SZ)));
    for (int z = z0; z <= z1; ++z)
      for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x)
          buckets[(z * GRID_N + y) * GRID_N + x].push_back(int(i));
  }
  std::vector<int> h_start(n_cells), h_end(n_cells), h_prims;
  for (int c = 0; c < n_cells; ++c) {
    h_start[c] = int(h_prims.size());
    h_prims.insert(h_prims.end(), buckets[c].begin(), buckets[c].end());
    h_end[c] = int(h_prims.size());
  }
  int *d_start, *d_end, *d_prims;
  CK(cudaMalloc(&d_start, n_cells * sizeof(int)));
  CK(cudaMalloc(&d_end, n_cells * sizeof(int)));
  CK(cudaMalloc(&d_prims, h_prims.size() * sizeof(int)));
  CK(cudaMemcpy(d_start, h_start.data(), n_cells * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_end, h_end.data(), n_cells * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_prims, h_prims.data(), h_prims.size() * sizeof(int), cudaMemcpyHostToDevice));

  // Initialize OptiX 9.1
  CK(cudaFree(0));
  CKO(optixInit());
  CUcontext cu_ctx = 0;
  OptixDeviceContext ctx = nullptr;
  OptixDeviceContextOptions ctx_opts{};
  CKO(optixDeviceContextCreate(cu_ctx, &ctx_opts, &ctx));

  // Build Sphere BVH on RT Cores
  CUdeviceptr d_vbuf = reinterpret_cast<CUdeviceptr>(d_centers);
  CUdeviceptr d_rbuf = reinterpret_cast<CUdeviceptr>(d_radii);
  unsigned int sphere_flags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
  OptixBuildInput bi{};
  bi.type = OPTIX_BUILD_INPUT_TYPE_SPHERES;
  bi.sphereArray.vertexBuffers = &d_vbuf;
  bi.sphereArray.numVertices = N_SPHERES;
  bi.sphereArray.radiusBuffers = &d_rbuf;
  bi.sphereArray.singleRadius = 0;
  bi.sphereArray.flags = &sphere_flags;
  bi.sphereArray.numSbtRecords = 1;

  OptixAccelBuildOptions accel_opts{};
  accel_opts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
  accel_opts.operation = OPTIX_BUILD_OPERATION_BUILD;

  OptixAccelBufferSizes bvh_sizes{};
  CKO(optixAccelComputeMemoryUsage(ctx, &accel_opts, &bi, 1, &bvh_sizes));
  void *d_temp = nullptr, *d_bvh_raw = nullptr, *d_bvh = nullptr;
  size_t* d_compacted_size = nullptr;
  CK(cudaMalloc(&d_temp, bvh_sizes.tempSizeInBytes));
  CK(cudaMalloc(&d_bvh_raw, bvh_sizes.outputSizeInBytes));
  CK(cudaMalloc(&d_compacted_size, sizeof(size_t)));

  OptixAccelEmitDesc emit{};
  emit.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
  emit.result = reinterpret_cast<CUdeviceptr>(d_compacted_size);

  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  CK(cudaEventRecord(e0));
  OptixTraversableHandle gas_handle = 0;
  CKO(optixAccelBuild(ctx, 0, &accel_opts, &bi, 1, reinterpret_cast<CUdeviceptr>(d_temp), bvh_sizes.tempSizeInBytes,
                      reinterpret_cast<CUdeviceptr>(d_bvh_raw), bvh_sizes.outputSizeInBytes, &gas_handle, &emit, 1));
  CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
  float build_ms = 0; CK(cudaEventElapsedTime(&build_ms, e0, e1));
  size_t compacted_bytes = 0;
  CK(cudaMemcpy(&compacted_bytes, d_compacted_size, sizeof(size_t), cudaMemcpyDeviceToHost));
  CK(cudaMalloc(&d_bvh, compacted_bytes));
  CKO(optixAccelCompact(ctx, 0, gas_handle, reinterpret_cast<CUdeviceptr>(d_bvh), compacted_bytes, &gas_handle));
  CK(cudaDeviceSynchronize());
  std::printf("  Sphere BVH (%u spheres)       : build %.3f ms, compacted %.2f MB (raw %.2f MB)\n",
              N_SPHERES, build_ms, double(compacted_bytes) / (1024.0 * 1024.0), double(bvh_sizes.outputSizeInBytes) / (1024.0 * 1024.0));

  // Load PTX next to executable
  const std::string ptx_path = OPTIX_DEBRIS_PTX_PATH;
  std::ifstream ifs(ptx_path, std::ios::binary);
  if (!ifs) { std::fprintf(stderr, "Cannot open PTX: %s\n", ptx_path.c_str()); return 2; }
  std::string ptx((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());

  OptixModuleCompileOptions mco{};
  OptixPipelineCompileOptions pco{};
  pco.usesMotionBlur = 0;
  pco.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
  pco.numPayloadValues = 2;
  pco.numAttributeValues = 2;
  pco.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
  pco.pipelineLaunchParamsVariableName = "params";
  pco.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_SPHERE;

  OptixModule mod = nullptr, sphere_is_mod = nullptr;
  char log[4096]; size_t log_sz = sizeof(log);
  CKO(optixModuleCreate(ctx, &mco, &pco, ptx.c_str(), ptx.size(), log, &log_sz, &mod));
  OptixBuiltinISOptions bis{};
  bis.builtinISModuleType = OPTIX_PRIMITIVE_TYPE_SPHERE;
  CKO(optixBuiltinISModuleGet(ctx, &mco, &pco, &bis, &sphere_is_mod));

  OptixProgramGroupOptions pgo{};
  OptixProgramGroupDesc rg_desc{}; rg_desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
  rg_desc.raygen.module = mod; rg_desc.raygen.entryFunctionName = "__raygen__debris";
  OptixProgramGroupDesc ms_desc{}; ms_desc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
  ms_desc.miss.module = mod; ms_desc.miss.entryFunctionName = "__miss__debris";
  OptixProgramGroupDesc hg_desc{}; hg_desc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
  hg_desc.hitgroup.moduleCH = mod; hg_desc.hitgroup.entryFunctionNameCH = "__closesthit__debris";
  hg_desc.hitgroup.moduleIS = sphere_is_mod; hg_desc.hitgroup.entryFunctionNameIS = nullptr;

  OptixProgramGroup rg_pg, ms_pg, hg_pg;
  log_sz = sizeof(log); CKO(optixProgramGroupCreate(ctx, &rg_desc, 1, &pgo, log, &log_sz, &rg_pg));
  log_sz = sizeof(log); CKO(optixProgramGroupCreate(ctx, &ms_desc, 1, &pgo, log, &log_sz, &ms_pg));
  log_sz = sizeof(log); CKO(optixProgramGroupCreate(ctx, &hg_desc, 1, &pgo, log, &log_sz, &hg_pg));

  OptixProgramGroup pgs[3] = {rg_pg, ms_pg, hg_pg};
  OptixPipelineLinkOptions plo{}; plo.maxTraceDepth = 1;
  OptixPipeline pipe = nullptr;
  log_sz = sizeof(log); CKO(optixPipelineCreate(ctx, &pco, &plo, pgs, 3, log, &log_sz, &pipe));

  SbtRecord<EmptyData> h_rg{}, h_ms{}, h_hg{};
  CKO(optixSbtRecordPackHeader(rg_pg, &h_rg));
  CKO(optixSbtRecordPackHeader(ms_pg, &h_ms));
  CKO(optixSbtRecordPackHeader(hg_pg, &h_hg));
  void *d_rg, *d_ms, *d_hg;
  CK(cudaMalloc(&d_rg, sizeof(h_rg))); CK(cudaMemcpy(d_rg, &h_rg, sizeof(h_rg), cudaMemcpyHostToDevice));
  CK(cudaMalloc(&d_ms, sizeof(h_ms))); CK(cudaMemcpy(d_ms, &h_ms, sizeof(h_ms), cudaMemcpyHostToDevice));
  CK(cudaMalloc(&d_hg, sizeof(h_hg))); CK(cudaMemcpy(d_hg, &h_hg, sizeof(h_hg), cudaMemcpyHostToDevice));
  OptixShaderBindingTable sbt{};
  sbt.raygenRecord = reinterpret_cast<CUdeviceptr>(d_rg);
  sbt.missRecordBase = reinterpret_cast<CUdeviceptr>(d_ms);
  sbt.missRecordStrideInBytes = sizeof(h_ms); sbt.missRecordCount = 1;
  sbt.hitgroupRecordBase = reinterpret_cast<CUdeviceptr>(d_hg);
  sbt.hitgroupRecordStrideInBytes = sizeof(h_hg); sbt.hitgroupRecordCount = 1;

  LaunchParams h_lp{gas_handle, d_ro, d_rd, d_out_rt, W, H};
  LaunchParams* d_lp; CK(cudaMalloc(&d_lp, sizeof(h_lp)));
  CK(cudaMemcpy(d_lp, &h_lp, sizeof(h_lp), cudaMemcpyHostToDevice));

  // Warmup + Benchmark OptiX RT Cores
  CKO(optixLaunch(pipe, 0, reinterpret_cast<CUdeviceptr>(d_lp), sizeof(h_lp), &sbt, W, H, 1));
  CK(cudaDeviceSynchronize());
  CK(cudaEventRecord(e0));
  for (int r = 0; r < 20; ++r) CKO(optixLaunch(pipe, 0, reinterpret_cast<CUdeviceptr>(d_lp), sizeof(h_lp), &sbt, W, H, 1));
  CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
  float rt_ms = 0; CK(cudaEventElapsedTime(&rt_ms, e0, e1));
  rt_ms /= 20.0f;
  std::printf("  OptiX 9.1 RT Cores (1080p)    : %6.3f ms (%.1f MRays/s)\n", rt_ms, (double(N_RAYS) / (rt_ms * 1e-3)) * 1e-6);

  // Warmup + Benchmark CUDA 64^3 DDA
  k_cuda_dda_spheres<<<(N_RAYS + 127) / 128, 128>>>(d_ro, d_rd, d_centers, d_radii, d_start, d_end, d_prims, d_out_dda, N_RAYS);
  CK(cudaDeviceSynchronize());
  CK(cudaEventRecord(e0));
  for (int r = 0; r < 20; ++r)
    k_cuda_dda_spheres<<<(N_RAYS + 127) / 128, 128>>>(d_ro, d_rd, d_centers, d_radii, d_start, d_end, d_prims, d_out_dda, N_RAYS);
  CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
  float dda_ms = 0; CK(cudaEventElapsedTime(&dda_ms, e0, e1));
  dda_ms /= 20.0f;
  std::printf("  CUDA 64^3 Grid DDA (1080p)    : %6.3f ms (%.1f MRays/s)\n", dda_ms, (double(N_RAYS) / (dda_ms * 1e-3)) * 1e-6);
  std::printf("  Speedup RT Cores vs CUDA DDA  : %.2fx\n", dda_ms / rt_ms);

  // Verify hits match
  std::vector<float2> h_rt(N_RAYS), h_dda(N_RAYS);
  CK(cudaMemcpy(h_rt.data(), d_out_rt, N_RAYS * sizeof(float2), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h_dda.data(), d_out_dda, N_RAYS * sizeof(float2), cudaMemcpyDeviceToHost));
  int hits = 0, exact_id = 0, mismatches = 0;
  float max_dt = 0.0f;
  for (unsigned int i = 0; i < N_RAYS; ++i) {
    if (h_rt[i].x > 0.0f) ++hits;
    if (h_rt[i].x > 0.0f && h_dda[i].x > 0.0f) {
      if (h_rt[i].y == h_dda[i].y) ++exact_id;
      max_dt = std::max(max_dt, std::fabs(h_rt[i].x - h_dda[i].x));
    } else if ((h_rt[i].x > 0.0f) != (h_dda[i].x > 0.0f)) {
      ++mismatches;
    }
  }
  std::printf("  Hits: %d / %u | exact_id_match=%d | hit_miss_diff=%d | max_dt=%.2e\n", hits, N_RAYS, exact_id, mismatches, max_dt);
  return 0;
}
