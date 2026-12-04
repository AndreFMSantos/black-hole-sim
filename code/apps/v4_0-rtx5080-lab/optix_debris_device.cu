#include <optix.h>
#include <cuda_runtime.h>

struct LaunchParams {
  OptixTraversableHandle handle;
  const float4* rays_o;   // (ox, oy, oz, tmin)
  const float4* rays_d;   // (dx, dy, dz, tmax)
  float2* out_hit;        // (t_hit or -1, uint_as_float(prim_id))
  unsigned int width;
  unsigned int height;
};

extern "C" {
__constant__ LaunchParams params;
}

extern "C" __global__ void __raygen__debris() {
  const uint3 idx = optixGetLaunchIndex();
  if (idx.x >= params.width || idx.y >= params.height) return;
  const unsigned int pix = idx.y * params.width + idx.x;
  const float4 o = params.rays_o[pix];
  const float4 d = params.rays_d[pix];
  unsigned int p0 = __float_as_uint(-1.0f);
  unsigned int p1 = 0xFFFFFFFFu;
  optixTrace(
      params.handle,
      make_float3(o.x, o.y, o.z),
      make_float3(d.x, d.y, d.z),
      o.w,
      d.w,
      0.0f,
      OptixVisibilityMask(255),
      OPTIX_RAY_FLAG_DISABLE_ANYHIT,
      0, 1, 0,
      p0, p1);
  params.out_hit[pix] = make_float2(__uint_as_float(p0), __uint_as_float(p1));
}

extern "C" __global__ void __miss__debris() {
  optixSetPayload_0(__float_as_uint(-1.0f));
  optixSetPayload_1(0xFFFFFFFFu);
}

extern "C" __global__ void __closesthit__debris() {
  optixSetPayload_0(__float_as_uint(optixGetRayTmax()));
  optixSetPayload_1(optixGetPrimitiveIndex());
}
