#pragma once
// Bounded shear advection of a surface pattern.
//
// A pattern advected by a differential Omega(r), psi = phi - Omega(r) t, has d psi / dr = -t dOmega/dr: the radial wavelength shrinks as 1/t and the pattern
// winds into thinner and thinner rings (then into a flat disk, once they are thinner than a pixel). Real turbulent structures do not live that long: they are
// torn apart and replaced. This scheme (a flow map with two phases) lets each copy of the pattern be sheared only for |t_i| <= kCycle / 2 and cross-fades
// between two copies half a cycle apart; each copy jumps back only while its weight is zero. Result: (1 - w1) f(t0) + w1 f(t1). At t = 0: w1 = 1, t1 = 0.
//
// A visual model of the surface pattern, not gas dynamics. Used by the thin disk (interfaces.cuh); the 3D filaments use the radial clocks below.
#include <cmath>

#ifdef __CUDACC__
#define BHS_SHEAR_HD __host__ __device__
#else
#define BHS_SHEAR_HD
#endif

namespace bhs::shear {

constexpr double kCycle = 28.0;  // M of disk time; the maximum shear applied to a copy is Omega(r) kCycle / 2

template <class F> struct Phases { F t0, t1, w1; int k0, k1; };

template <class F> BHS_SHEAR_HD inline Phases<F> phases(F t) {
  using std::fabs; using std::floor;
  const F cyc = F(kCycle), q = t / cyc;
  const F ph0 = q - floor(q);
  const F ph1 = ph0 < F(0.5) ? ph0 + F(0.5) : ph0 - F(0.5);
  const F u = fabs(F(2) * ph0 - F(1));
  return {(ph0 - F(0.5)) * cyc, (ph1 - F(0.5)) * cyc, u * u * (F(3) - F(2) * u), int(floor(q)), int(floor(q + F(0.5)))};
}

// Noise offset of a copy during one of its lives (k = k0 or k1 of Phases): every rebirth samples another region of the noise, so the animation does not
// loop every kCycle. seed(0, 1) = 0 is the static image. The lives wrap after kLives (kLives kCycle = 1792 M) to keep the offset small enough for float.
constexpr int kLives = 64;
BHS_SHEAR_HD inline double seed(int k, int copy) { return 137.31 * (2 * (((k % kLives) + kLives) % kLives) + (copy == 0 ? 1 : 0)); }

// Cross-fade of the two copies, (1 - w1) v0 + w1 v1, rescaled about their common mean so that the variance of the pattern is kept: a plain average of two
// independent copies loses contrast (std x 0.71 half way), which reads as the pattern going out of focus once per half cycle. Exact only if v0 and v1 are
// independent samples with the same mean and variance: the caller samples copy 0 in another region of the noise (copy 1 is the static image at t = 0).
template <class F> BHS_SHEAR_HD inline F blend(F w1, F v0, F v1, F mean) {
  using std::sqrt;
  if (w1 >= F(1)) return v1;  // bit-exact static image
  const F w0 = F(1) - w1;
  return mean + (w0 * (v0 - mean) + w1 * (v1 - mean)) / sqrt(w0 * w0 + w1 * w1);
}

// ---- radial clocks (3D filaments) ----
// One clock for all radii renews the whole disk at the same instants, and outside a structure is replaced after turning very little: in motion this reads as
// the disk being reset. Here overlapping bands in ln r (spacing kBandSpacing) have their own clocks: a copy lives while the gas at the band centre turns
// kLifeRad radians (life ∝ 1/Omega, as the correlation time of Lee & Gammie 2021), the bands are offset by the golden ratio, and each band has kCopies
// copies a third of a life apart. A point mixes 2 bands x kCopies copies, w = (band weight) sin^2(pi phase): a copy is born and dies with w = 0.
// The caller shears the noise with the Omega of the POINT, phi - Omega(r) age, and sums the copies as mean + sum w (n - mean) / sqrt(sum w^2).
// Omega = 1 / (r^1.5 + a), M = 1. There is no instant that shows a single copy: t = 0 is a mix like any other.
constexpr int kCopies = 3;
constexpr double kBandSpacing = 0.25;  // in ln r
constexpr double kLifeRad = 3.0;

template <class F> struct Copy { F weight, age, seed; };  // age (M) in [-life/2, life/2]; seed: offset along a noise coordinate

template <class F> BHS_SHEAR_HD inline Copy<F> radial_copy(F lnr, F t, F a, int band, int c) {  // band 0: the one at or below the point, 1: above
  using std::exp; using std::floor; using std::sin;
  const F x = lnr / F(kBandSpacing), x0 = floor(x), f = x - x0, hi = f * f * (F(3) - F(2) * f);
  const int j = int(x0) + band;
  const F rj = exp(F(j) * F(kBandSpacing)), life = F(kLifeRad) * (rj * rj / exp(F(0.5) * F(j) * F(kBandSpacing)) + a);  // kLifeRad / Omega(rj)
  const F offset = F(j) * F(0.6180339887498949), q = t / life + (offset - floor(offset)) + F(c) / F(kCopies);
  const F born = floor(q), phase = q - born, s = sin(F(3.141592653589793) * phase);
  // 192 noise regions: (life mod 32, copy, parity of the band) keeps the 6 copies mixed at a point different and every life new (the lives wrap after 32)
  const int life_id = ((int(born) % 32) + 32) % 32, id = (life_id * kCopies + c) * 2 + (((j % 2) + 2) % 2);
  return {(band == 0 ? F(1) - hi : hi) * s * s, (phase - F(0.5)) * life, F(17.31) * F(id + 1)};
}

}  // namespace bhs::shear
