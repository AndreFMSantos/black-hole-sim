#pragma once
// Double-float (df64) arithmetic for CUDA (sm_120 / Blackwell) using IEEE-754 Error-Free Transformations (EFT).
// Uses explicit __fadd_rn / __fsub_rn / __fmul_rn / __fmaf_rn / __fdiv_rn / __fsqrt_rn intrinsics so nvcc/ptxas
// cannot contract or reassociate EFT sequences. Provides ~48 bits of mantissa (~1.4e-14 relative) on the FP32 pipe.
#include <cuda_runtime.h>
#include <cmath>

namespace bk {

struct df64 {
  float hi;
  float lo;

  __host__ __device__ __forceinline__ constexpr df64() : hi(0.0f), lo(0.0f) {}
  __host__ __device__ __forceinline__ constexpr explicit df64(float h, float l = 0.0f) : hi(h), lo(l) {}
  __host__ __device__ __forceinline__ constexpr explicit df64(int i) : hi(static_cast<float>(i)), lo(0.0f) {}
  __host__ __device__ __forceinline__ constexpr explicit df64(double d)
      : hi(static_cast<float>(d)),
        lo(static_cast<float>(d - static_cast<double>(static_cast<float>(d)))) {}

  __host__ __device__ __forceinline__ explicit operator float() const {
#ifdef __CUDA_ARCH__
    return __fadd_rn(hi, lo);
#else
    return hi + lo;
#endif
  }
  __host__ __device__ __forceinline__ explicit operator double() const {
    return static_cast<double>(hi) + static_cast<double>(lo);
  }
};

__device__ __forceinline__ df64 quick_two_sum(float a, float b) {
  const float s = __fadd_rn(a, b);
  const float e = __fsub_rn(b, __fsub_rn(s, a));
  return df64(s, e);
}

__device__ __forceinline__ df64 two_sum(float a, float b) {
  const float s = __fadd_rn(a, b);
  const float v = __fsub_rn(s, a);
  const float e = __fadd_rn(__fsub_rn(a, __fsub_rn(s, v)), __fsub_rn(b, v));
  return df64(s, e);
}

__device__ __forceinline__ df64 two_prod(float a, float b) {
  const float p = __fmul_rn(a, b);
  const float e = __fmaf_rn(a, b, -p);
  return df64(p, e);
}

__device__ __forceinline__ df64 operator-(df64 a) { return df64(-a.hi, -a.lo); }

__device__ __forceinline__ df64 operator+(df64 a, df64 b) {
  df64 s = two_sum(a.hi, b.hi);
  const df64 t = two_sum(a.lo, b.lo);
  s.lo = __fadd_rn(s.lo, t.hi);
  s = quick_two_sum(s.hi, s.lo);
  s.lo = __fadd_rn(s.lo, t.lo);
  return quick_two_sum(s.hi, s.lo);
}

__device__ __forceinline__ df64 operator-(df64 a, df64 b) { return a + (-b); }

__device__ __forceinline__ df64 operator*(df64 a, df64 b) {
  df64 p = two_prod(a.hi, b.hi);
  p.lo = __fmaf_rn(a.hi, b.lo, __fmaf_rn(a.lo, b.hi, p.lo));
  return quick_two_sum(p.hi, p.lo);
}

__device__ __forceinline__ df64 operator/(df64 a, df64 b) {
  const float q1 = __fdiv_rn(a.hi, b.hi);
  df64 r = a - df64(q1) * b;
  const float q2 = __fdiv_rn(r.hi, b.hi);
  r = r - df64(q2) * b;
  const float q3 = __fdiv_rn(r.hi, b.hi);
  return quick_two_sum(q1, q2) + df64(q3);
}

__device__ __forceinline__ df64& operator+=(df64& a, df64 b) { a = a + b; return a; }
__device__ __forceinline__ df64& operator-=(df64& a, df64 b) { a = a - b; return a; }
__device__ __forceinline__ df64& operator*=(df64& a, df64 b) { a = a * b; return a; }
__device__ __forceinline__ df64& operator/=(df64& a, df64 b) { a = a / b; return a; }

__device__ __forceinline__ bool operator==(df64 a, df64 b) { return a.hi == b.hi && a.lo == b.lo; }
__device__ __forceinline__ bool operator!=(df64 a, df64 b) { return !(a == b); }
__device__ __forceinline__ bool operator<(df64 a, df64 b) { return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo); }
__device__ __forceinline__ bool operator>(df64 a, df64 b) { return a.hi > b.hi || (a.hi == b.hi && a.lo > b.lo); }
__device__ __forceinline__ bool operator<=(df64 a, df64 b) { return !(a > b); }
__device__ __forceinline__ bool operator>=(df64 a, df64 b) { return !(a < b); }

using std::copysign;
using std::fabs;
using std::fmax;
using std::fmin;
using std::isfinite;
using std::pow;
using std::sqrt;

__device__ __forceinline__ df64 fabs(df64 a) { return a.hi < 0.0f ? -a : a; }
__device__ __forceinline__ df64 fmax(df64 a, df64 b) { return a < b ? b : a; }
__device__ __forceinline__ df64 fmin(df64 a, df64 b) { return a > b ? b : a; }
__device__ __forceinline__ df64 copysign(df64 a, df64 b) {
  const df64 aa = fabs(a);
  return b.hi < 0.0f ? -aa : aa;
}
__device__ __forceinline__ bool isfinite(df64 a) { return ::isfinite(a.hi) && ::isfinite(a.lo); }

__device__ __forceinline__ df64 sqrt(df64 a) {
  if (a.hi <= 0.0f) return df64(0.0f);
  const float ax = __fsqrt_rn(a.hi);
  const float x = __fdiv_rn(1.0f, ax);
  const df64 ax2 = two_prod(ax, ax);
  const float d = (a - ax2).hi;
  return two_sum(ax, __fmul_rn(0.5f, __fmul_rn(d, x)));
}

// Used only in adaptive step_factor (needs ~6 digits, not 14).
__device__ __forceinline__ df64 pow(df64 a, df64 b) {
  return df64(powf(static_cast<float>(a), static_cast<float>(b)));
}

}  // namespace bk
