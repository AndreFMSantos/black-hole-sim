// Bounded shear advection (shear.hpp): patterns advected by a differential Omega(r) must not wind up as the time grows.
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <set>

#include "bhs/shear.hpp"

using bhs::shear::phases;
using bhs::shear::kCycle;

TEST_CASE("shear: at t = 0 only one phase counts and its time is exactly 0 (the static image is unchanged)") {
  const auto s = phases(0.0);
  CHECK(s.w1 == 1.0);
  CHECK(s.t1 == 0.0);
}

TEST_CASE("shear: the advection time stays within half a cycle and the weight within [0, 1], also for large and negative times") {
  double tmax = 0, wlo = 1, whi = 0;
  for (double t = -500.0; t <= 1e5; t += 0.37) {  // negative: slow light emits before the disk time
    const auto s = phases(t);
    tmax = std::max({tmax, std::fabs(s.t0), std::fabs(s.t1)});
    wlo = std::min(wlo, s.w1); whi = std::max(whi, s.w1);
  }
  CHECK(tmax <= 0.5 * kCycle + 1e-9);
  CHECK(wlo >= 0.0);
  CHECK(whi <= 1.0);
}

TEST_CASE("shear: the blended pattern is continuous in time (a phase only jumps while its weight is zero)") {
  // a sheared test pattern: with a bounded time it changes by at most omega * dt per step, except for the 4x faster crossfade
  auto f = [](double t) {
    const double om = 0.3;  // fastest orbit of interest
    const auto s = phases(t);
    return (1.0 - s.w1) * std::sin(2.0 - om * s.t0) + s.w1 * std::sin(2.0 - om * s.t1);
  };
  const double dt = 1e-3;
  double step = 0;
  for (double t = -2.0 * kCycle; t <= 3.0 * kCycle; t += dt) step = std::max(step, std::fabs(f(t + dt) - f(t)));
  CHECK(step < 2.0 * dt * (0.3 + 6.0 / kCycle));
}

TEST_CASE("shear: the float version used by the kernel agrees with the double one") {
  for (float t : {0.f, 7.f, 14.f, 100.f, 507.f, 2000.f, -33.f}) {
    const auto f = phases(t);
    const auto d = phases(double(t));
    CHECK(f.t0 == doctest::Approx(d.t0).epsilon(1e-4));
    CHECK(f.t1 == doctest::Approx(d.t1).epsilon(1e-4));
    CHECK(f.w1 == doctest::Approx(d.w1).epsilon(1e-4));
  }
}

TEST_CASE("shear: cross-fading two independent copies keeps the contrast, and a weight of 1 returns that copy exactly") {
  CHECK(bhs::shear::blend(1.0, 0.123, 0.789, 0.5) == 0.789);
  CHECK(bhs::shear::blend(0.0, 0.123, 0.789, 0.5) == doctest::Approx(0.123));
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  for (double w : {0.2, 0.5, 0.8}) {
    double m = 0, m2 = 0;
    const int n = 200000;
    for (int i = 0; i < n; ++i) { const double v = bhs::shear::blend(w, u(rng), u(rng), 0.5); m += v; m2 += v * v; }
    m /= n;
    CHECK(m == doctest::Approx(0.5).epsilon(0.01));
    CHECK(std::sqrt(m2 / n - m * m) == doctest::Approx(std::sqrt(1.0 / 12.0)).epsilon(0.01));  // std of one uniform copy
  }
}

TEST_CASE("shear: each copy is reborn as a new one (no loop), and its identity only changes while its weight is zero") {
  using bhs::shear::seed;
  CHECK(seed(phases(0.0).k1, 1) == 0.0);  // the static image
  for (double t : {14.0, 28.0, 280.0, 1000.0}) CHECK(seed(phases(t).k1, 1) + seed(phases(t).k0, 0) != seed(phases(0.0).k1, 1) + seed(phases(0.0).k0, 0));
  CHECK(seed(phases(28.0).k1, 1) != 0.0);
  auto prev = phases(-100.0);
  int bad = 0;
  for (double t = -100.0; t < 400.0; t += 1e-3) {
    const auto s = phases(t);
    if (s.k0 != prev.k0 && 1.0 - s.w1 > 1e-3) ++bad;
    if (s.k1 != prev.k1 && s.w1 > 1e-3) ++bad;
    if (seed(s.k0, 0) == seed(s.k1, 1)) ++bad;  // the two copies must stay independent
    if (bad) break;
    prev = s;
  }
  CHECK(bad == 0);
}

// ---- radial clocks (3D filaments): each radial band has its own clock, a copy lives while its band turns kLifeRad radians ----
namespace {
double om_k(double r, double a) { return 1.0 / (std::pow(r, 1.5) + a); }
// a synthetic sheared field built exactly as the kernel does it: copies sheared by the Omega of the point, variance-preserving sum
double radial_field(double r, double t, double a = 0.9) {
  double num = 0, den = 0;
  for (int b = 0; b < 2; ++b)
    for (int c = 0; c < bhs::shear::kCopies; ++c) {
      const auto k = bhs::shear::radial_copy(std::log(r), t, a, b, c);
      num += k.weight * std::sin(k.seed + 1.0 - om_k(r, a) * k.age);
      den += k.weight * k.weight;
    }
  return num / std::sqrt(den);
}
}  // namespace

TEST_CASE("radial clocks: the weights are valid and the sum of their squares never gets near zero") {
  double wmin = 1, dmin = 1e9;
  for (double r = 1.3; r < 40; r *= 1.013)
    for (double t = -50; t < 600; t += 1.7) {
      double den = 0;
      for (int b = 0; b < 2; ++b)
        for (int c = 0; c < bhs::shear::kCopies; ++c) { const auto k = bhs::shear::radial_copy(std::log(r), t, 0.9, b, c); wmin = std::min(wmin, k.weight); den += k.weight * k.weight; }
      dmin = std::min(dmin, den);
    }
  CHECK(wmin >= 0.0);
  CHECK(dmin > 0.3);
}

TEST_CASE("radial clocks: no copy is sheared by more than half of its life, and the life is a fixed angle of the local orbit") {
  double worst = 0;
  for (double r = 1.5; r < 40; r *= 1.02)
    for (double t = 0; t < 5000; t += 3.1)
      for (int b = 0; b < 2; ++b)
        for (int c = 0; c < bhs::shear::kCopies; ++c) {
          const auto k = bhs::shear::radial_copy(std::log(r), t, 0.9, b, c);
          if (k.weight > 0) worst = std::max(worst, std::fabs(k.age) * om_k(r, 0.9));
        }
  // half a life is 1.5 rad at the centre of the band; a point sits within one band spacing of it: (e^{0.25})^{1.5} = 1.455
  CHECK(worst <= 0.5 * bhs::shear::kLifeRad * 1.46);
}

TEST_CASE("radial clocks: the field is continuous in time and across the band boundaries") {
  double dt_max = 0, dr_max = 0;
  for (double r : {2.5, 4.0, 6.0, 9.0, 15.0})
    for (double t = 0; t < 200; t += 1e-2) dt_max = std::max(dt_max, std::fabs(radial_field(r, t + 1e-2) - radial_field(r, t)));
  for (double t : {0.0, 13.0, 77.7, 507.0})
    for (double r = 2.0; r < 20; r += 1e-3) dr_max = std::max(dr_max, std::fabs(radial_field(r + 1e-3, t) - radial_field(r, t)));
  CHECK(dt_max < 0.02);
  CHECK(dr_max < 0.05);
}

TEST_CASE("radial clocks: no instant renews the whole disk, and the six copies at a point are different noise samples") {
  // rebirths of one copy of the ten bands 3 .. 12 (r from 2 to 20): in no 1 M window are more than half of those bands reborn
  int worst = 0, same = 0;
  for (double t = 0; t < 500; t += 1.0) {
    int n = 0;
    for (int j = 3; j <= 12; ++j) {
      const double lr = (j + 1e-6) * bhs::shear::kBandSpacing;
      if (bhs::shear::radial_copy(lr, t + 1.0, 0.9, 0, 0).age < bhs::shear::radial_copy(lr, t, 0.9, 0, 0).age) ++n;  // the age jumps back: a new life
    }
    worst = std::max(worst, n);
    std::set<double> s;
    for (int b = 0; b < 2; ++b)
      for (int c = 0; c < bhs::shear::kCopies; ++c) s.insert(bhs::shear::radial_copy(std::log(6.0), t, 0.9, b, c).seed);
    if (int(s.size()) != 2 * bhs::shear::kCopies) ++same;
  }
  CHECK(worst <= 5);
  CHECK(same == 0);
}

TEST_CASE("radial clocks: the float version used by the kernel agrees with the double one") {
  for (float t : {0.f, 7.f, 100.f, 507.f, 2000.f, -33.f})
    for (float r : {2.5f, 6.f, 15.f})
      for (int b = 0; b < 2; ++b)
        for (int c = 0; c < bhs::shear::kCopies; ++c) {
          const auto f = bhs::shear::radial_copy(std::log(r), t, 0.9f, b, c);
          const auto d = bhs::shear::radial_copy(std::log(double(r)), double(t), 0.9, b, c);
          CHECK(std::abs(f.weight - d.weight) < 5e-5);  // a weight in [0, 1]: absolute bound (measured: 1.8e-5)
          if (d.weight > 0.01) { CHECK(f.age == doctest::Approx(d.age).epsilon(1e-3)); CHECK(f.seed == doctest::Approx(d.seed)); }
        }
}

TEST_CASE("radial clocks: every life of a copy samples new noise (no loop)") {
  for (double r : {2.5, 6.0, 15.0}) {
    auto prev = bhs::shear::radial_copy(std::log(r), 0.0, 0.9, 0, 0);
    int lives = 0, repeated = 0;
    for (double t = 0.05; lives < 12; t += 0.05) {
      const auto k = bhs::shear::radial_copy(std::log(r), t, 0.9, 0, 0);
      if (k.age < prev.age) { ++lives; if (k.seed == prev.seed) ++repeated; }
      prev = k;
    }
    CHECK(repeated == 0);
  }
}
