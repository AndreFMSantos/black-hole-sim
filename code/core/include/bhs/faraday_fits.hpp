#pragma once
// The two dimensionless fits of the thermal Faraday coefficients, in one place for the core library and the CUDA kernel.
//   f(X) multiplies the CONVERSION coefficient r_Q: Shcherbakov 2008 eq. 37, replaced for X >~ 120 by its low-frequency limit -C X^(-8/3) through the
//        smooth switch of Dexter 2016 eq. B13. f changes sign (the first time near X = 24), so it is not clamped.
//   g(X) multiplies the ROTATION coefficient r_V: Shcherbakov 2008 eq. 38.
//   X = Theta_e sqrt(sqrt(2) sin(theta_B) 1e3 nu_B / nu)
// Dexter's arXiv preprint prints X^(1/2) in the second exponent of f (eq. B6); Shcherbakov's original has X^1.2.
#include <cmath>

#ifdef __CUDACC__
#define BHS_FARADAY_HD __host__ __device__
#else
#define BHS_FARADAY_HD
#endif

namespace bhs::pol {

template <class F> struct FaradayFits { F f, g; };

template <class F> BHS_FARADAY_HD inline FaradayFits<F> faraday_fits(F X) {
  using std::cos; using std::exp; using std::log; using std::log1p; using std::pow; using std::tanh;
  const F tail = F(0.011) * exp(-X / F(47.2));
  F f = F(2.011) * exp(-pow(X, F(1.035)) / F(4.7)) - cos(F(0.5) * X) * exp(-pow(X, F(1.2)) / F(2.73)) - tail;
  if (X > F(30)) {  // the switch is below 1e-12 here and is skipped lower down, so that X -> 0 stays finite
    constexpr F low = F(369.69342869090815);  // 2^(-1/3) / 3^(23/6) * 1e4 pi
    const F on = F(0.5) * (F(1) + tanh(F(10) * log(X / F(120))));
    f += (tail - low * pow(X, F(-8.0 / 3.0))) * on;
  }
  return {f, F(1) - F(0.11) * log1p(F(0.035) * X)};
}

}  // namespace bhs::pol
