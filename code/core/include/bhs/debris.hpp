#pragma once
// Debris: clouds of test particles (no gas, no pressure, no collisions) on Kerr timelike geodesics, M = 1.
//
// Each particle is a pilot::Pilot (the exact Kerr geodesic integrator of the flight mode, thrust never applied), so
// E, L and Q are conserved and the periapsis advance, frame dragging and Lense-Thirring precession come for free.
// This is NOT a fluid: where real gas would shock (a tidal stream crossing itself after the precession) these
// particles pass through each other. It is the honest cheap version of "what orbits the hole".
//
// Initial conditions:
//  - equatorial orbit from its apsides (rp, ra): constants (E, L) from R(rp) = R(ra) = 0 with Q = 0
//    (closed form for a = 0, Newton from the Schwarzschild values for a != 0);
//  - ring: near-circular orbits between r_in and r_out with a scatter in inclination and speed;
//  - stream: orbits sharing the periapsis with different apoapsides (the energy spread of a disrupted star).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

#include "lorentz.hpp"
#include "pilot.hpp"

namespace bhs::debris {

struct Rng {  // splitmix64: deterministic and portable (same seed -> same cloud on every machine)
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  double uniform() { return (next() >> 11) * (1.0 / 9007199254740992.0); }  // [0, 1)
  double normal() {
    const double u1 = std::max(uniform(), 1e-300), u2 = uniform();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2);
  }
};

// Constants of an equatorial geodesic (Q = 0) with turning points rp < ra. prograde: L has the sign of the spin (L > 0 for a = 0).
inline pilot::Consts equatorial_constants(double a, double rp, double ra, bool prograde = true) {
  // a < 0 is the mirrored spin: solve for |a| and flip the sign of L
  const double aa = std::abs(a);
  // Schwarzschild closed form (p = 2 rp ra / (rp + ra), e = (ra - rp) / (ra + rp)): the starting point of the Newton iteration
  const double p = 2.0 * rp * ra / (rp + ra), e = (ra - rp) / (ra + rp);
  double E = std::sqrt(((p - 2.0 - 2.0 * e) * (p - 2.0 + 2.0 * e)) / (p * (p - 3.0 - e * e)));
  double L = p / std::sqrt(p - 3.0 - e * e);
  if (!prograde) L = -L;
  if (aa > 0.0) {
    auto res = [&](double En, double Ln, double& f1, double& f2) {
      const pilot::Consts c{aa, En, Ln, 0.0};
      f1 = pilot::R(rp, c) / (rp * rp * rp * rp);
      f2 = pilot::R(ra, c) / (ra * ra * ra * ra);
    };
    for (int it = 0; it < 60; ++it) {
      double f1, f2, g1, g2, h1, h2;
      res(E, L, f1, f2);
      if (std::abs(f1) + std::abs(f2) < 1e-15) break;
      const double dE = 1e-7, dL = 1e-7;
      res(E + dE, L, g1, g2);
      res(E, L + dL, h1, h2);
      const double a11 = (g1 - f1) / dE, a12 = (h1 - f1) / dL, a21 = (g2 - f2) / dE, a22 = (h2 - f2) / dL;
      const double det = a11 * a22 - a12 * a21;
      if (std::abs(det) < 1e-300) break;
      E -= (a22 * f1 - a12 * f2) / det;
      L -= (-a21 * f1 + a11 * f2) / det;
    }
  }
  return {a, E, (a < 0.0 ? -L : L), 0.0};
}

// A particle at the apoapsis of an equatorial orbit, azimuth phi0.
inline pilot::Pilot at_apsides(double a, double rp, double ra, double phi0, bool prograde = true) {
  const auto c = equatorial_constants(a, rp, ra, prograde);
  const auto z = pilot::zamo(a, ra, M_PI / 2);
  const double gamma = (c.E - z.omega * c.L) / z.alpha;
  return pilot::Pilot(a, ra, M_PI / 2, phi0, {0.0, 0.0, c.L / (z.varpi * gamma)});
}

struct RingSpec {
  double a = 0.9, r_in = 8.0, r_out = 20.0;
  double incl_sigma_deg = 2.0;  // scatter of the latitude around the equator (a thick or warped ring)
  double speed_sigma = 0.0;     // relative scatter of the circular speed (eccentric orbits)
  bool prograde = true;         // false: the ring turns against the spin
};

inline std::vector<pilot::Pilot> ring(const RingSpec& s, int n, uint32_t seed) {
  Rng rng(seed);
  std::vector<pilot::Pilot> v;
  v.reserve(n);
  const double sig = s.incl_sigma_deg * M_PI / 180.0, lim = 0.45;
  for (int i = 0; i < n; ++i) {
    const double r = s.r_in + (s.r_out - s.r_in) * rng.uniform();
    const double dth = std::clamp(sig * rng.normal(), -lim, lim);
    const double th = M_PI / 2 + dth, phi = 2.0 * M_PI * rng.uniform();
    const double b = lorentz::circular_beta(s.a, r, th) * (1.0 + s.speed_sigma * rng.normal());
    v.emplace_back(s.a, r, th, phi, Vec3{0.0, 0.0, (s.prograde ? 1.0 : -1.0) * std::min(b, 0.99)});
  }
  return v;
}

struct StreamSpec {
  double a = 0.0, r_peri = 12.0, r_apo_min = 150.0, r_apo_max = 900.0;
  double phi0 = 0.0;  // azimuth where the stream starts (all particles at their own apoapsis)
  bool prograde = true;
};

inline std::vector<pilot::Pilot> stream(const StreamSpec& s, int n, uint32_t seed) {
  Rng rng(seed);
  std::vector<pilot::Pilot> v;
  v.reserve(n);
  for (int i = 0; i < n; ++i) {
    const double ra = s.r_apo_min + (s.r_apo_max - s.r_apo_min) * rng.uniform();
    v.push_back(at_apsides(s.a, s.r_peri, ra, s.phi0, s.prograde));
  }
  return v;
}

// A star cluster: isotropic positions (uniform in ln r and cos theta), isotropic velocity directions, speed = kappa x the circular speed with kappa uniform in
// [kappa_min, kappa_max] <= 1 (so every orbit is bound; eccentric, all inclinations: the cluster precesses in every plane).
struct ClusterSpec {
  double a = 0.0, r_min = 15.0, r_max = 60.0, kappa_min = 0.75, kappa_max = 1.0;
  double min_tangential = 0.85;  // the velocity direction is isotropic in azimuth but at least this tangential (sin of the angle to the radial): nearly radial orbits plunge (the loss cone), and so do retrograde ones inside 9 M, so some are still lost
};

inline std::vector<pilot::Pilot> cluster(const ClusterSpec& s, int n, uint32_t seed) {
  Rng rng(seed);
  std::vector<pilot::Pilot> v;
  v.reserve(n);
  const double l0 = std::log(s.r_min), l1 = std::log(s.r_max);
  for (int i = 0; i < n; ++i) {
    const double r = std::exp(l0 + (l1 - l0) * rng.uniform());
    const double th = std::acos(2.0 * rng.uniform() - 1.0), phi = 2.0 * M_PI * rng.uniform();
    const double cz = (2.0 * rng.uniform() - 1.0) * std::sqrt(1.0 - s.min_tangential * s.min_tangential), ph2 = 2.0 * M_PI * rng.uniform(), sz = std::sqrt(1.0 - cz * cz);  // isotropic direction
    const double kappa = s.kappa_min + (s.kappa_max - s.kappa_min) * rng.uniform();
    const double b = kappa * lorentz::circular_beta(std::abs(s.a), r, M_PI / 2);
    v.emplace_back(s.a, r, th, phi, Vec3{b * cz, b * sz * std::cos(ph2), b * sz * std::sin(ph2)});
  }
  return v;
}

// Free fall of the whole cloud during dtau of proper time of each particle (independent particles: chunks over threads, deterministic).
inline void advance_all(std::vector<pilot::Pilot>& v, double dtau) {
  const size_t n = v.size();
  const size_t nt = std::max<size_t>(1, std::min<size_t>(std::thread::hardware_concurrency(), n / 8 + 1));
  if (nt == 1) {
    for (auto& p : v) p.advance(dtau);
    return;
  }
  std::vector<std::thread> th;
  for (size_t t = 0; t < nt; ++t)
    th.emplace_back([&, t] {
      for (size_t i = t; i < n; i += nt) v[i].advance(dtau);
    });
  for (auto& x : th) x.join();
}

}  // namespace bhs::debris

namespace bhs::debris {

// Advance every particle to the same coordinate time T (the render needs a common t, the geodesic integrator steps in proper time):
// a secant iteration on dtau with the measured dt/dtau of the previous step.
inline void advance_to_time(std::vector<pilot::Pilot>& v, double T) {
  const size_t n = v.size();
  const size_t nt = std::max<size_t>(1, std::min<size_t>(std::thread::hardware_concurrency(), n / 8 + 1));
  auto one = [&](pilot::Pilot& p) {
    double rate = 1.0;  // dtau/dt guess
    for (int it = 0; it < 40; ++it) {
      const double t0 = p.state().t, rem = T - t0;
      if (std::abs(rem) < 1e-9 * std::max(1.0, std::abs(T)) || p.captured()) break;
      if (rem < 0) break;  // never step back: the first step is half-size (dt/dtau is ~1-2) and the next ones stop 1 % short, so no overshoot
      const double dtau = std::max(rem * rate * (it == 0 ? 0.5 : 0.99), 1e-12);
      p.advance(dtau);
      const double dt_done = p.state().t - t0;
      if (dt_done > 1e-14) rate = dtau / dt_done;
    }
  };
  if (nt == 1) {
    for (auto& p : v) one(p);
    return;
  }
  std::vector<std::thread> th;
  for (size_t t = 0; t < nt; ++t)
    th.emplace_back([&, t] {
      for (size_t i = t; i < n; i += nt) one(v[i]);
    });
  for (auto& x : th) x.join();
}

// Regular grid in (ln r, mu = cos theta, phi) for the renderer: cloud-in-cell deposition of the particle number and of the number-weighted
// covariant 4-velocity (u_t, u_r, u_theta, u_phi); the mean velocity of a cell is the sum over its mass.
struct GridSpec {
  int nr = 128, nth = 64, nph = 256;
  double r_min = 2.0, r_max = 60.0, mu_max = 0.5;
  double ln_r(int i) const { const double l0 = std::log(r_min), l1 = std::log(r_max); return l0 + (l1 - l0) * i / (nr - 1); }
  double mu(int j) const { return -mu_max + 2.0 * mu_max * j / (nth - 1); }
};
struct Grid {
  GridSpec s;
  std::vector<float> rho, ut, ur, uth, uph;  // index (k * nth + j) * nr + i
};

inline Grid deposit(const std::vector<pilot::Pilot>& v, const GridSpec& s) {
  Grid g;
  g.s = s;
  const size_t N = size_t(s.nr) * s.nth * s.nph;
  g.rho.assign(N, 0.f); g.ut.assign(N, 0.f); g.ur.assign(N, 0.f); g.uth.assign(N, 0.f); g.uph.assign(N, 0.f);
  const double l0 = std::log(s.r_min), l1 = std::log(s.r_max);
  for (const auto& p : v) {
    const auto st = p.state();
    if (p.captured() || !(st.r > s.r_min) || !(st.r < s.r_max)) continue;
    const double mu = std::cos(st.theta);
    if (std::abs(mu) > s.mu_max) continue;
    const auto& c = p.consts();
    const auto z = pilot::zamo(c.a, st.r, st.theta);
    const double gam = 1.0 / std::sqrt(1.0 - dot(st.beta, st.beta));
    const double u_t = -c.E, u_ph = c.L;
    const double u_r = gam * st.beta.x * std::sqrt(z.Sigma / z.Delta), u_th = gam * st.beta.y * std::sqrt(z.Sigma);
    const double fr = (std::log(st.r) - l0) / (l1 - l0) * (s.nr - 1);
    const double fj = (mu + s.mu_max) / (2.0 * s.mu_max) * (s.nth - 1);
    double ph = std::fmod(st.phi, 2.0 * M_PI);
    if (ph < 0) ph += 2.0 * M_PI;
    const double fk = ph / (2.0 * M_PI) * s.nph;  // periodic
    const int i0 = std::min(int(fr), s.nr - 2), j0 = std::min(int(fj), s.nth - 2), k0 = int(fk) % s.nph, k1 = (k0 + 1) % s.nph;
    const double wr = fr - i0, wj = fj - j0, wk = fk - std::floor(fk);
    for (int a = 0; a < 2; ++a)
      for (int b = 0; b < 2; ++b)
        for (int d = 0; d < 2; ++d) {
          const double w = (a ? wr : 1 - wr) * (b ? wj : 1 - wj) * (d ? wk : 1 - wk);
          const size_t idx = (size_t(d ? k1 : k0) * s.nth + (j0 + b)) * s.nr + (i0 + a);
          g.rho[idx] += float(w); g.ut[idx] += float(w * u_t); g.ur[idx] += float(w * u_r); g.uth[idx] += float(w * u_th); g.uph[idx] += float(w * u_ph);
        }
  }
  return g;
}

// The grid nodes at mu = +-mu_max only receive the cloud-in-cell weight of one side, half of an interior node's: double them, so a cloud that fills
// the sphere (mu_max = 1) is not dimmer at the poles. Valid when the cloud is not cut at mu_max (otherwise the edge is a boundary of the cloud anyway).
inline void fold_edges(Grid& g) {
  const int nth = g.s.nth;
  for (int k = 0; k < g.s.nph; ++k)
    for (int j : {0, nth - 1})
      for (int i = 0; i < g.s.nr; ++i) {
        const size_t idx = (size_t(k) * nth + j) * g.s.nr + i;
        g.rho[idx] *= 2.f; g.ut[idx] *= 2.f; g.ur[idx] *= 2.f; g.uth[idx] *= 2.f; g.uph[idx] *= 2.f;
      }
  // All the phi nodes of an edge row are the same point (the pole): average them, otherwise the sparse sampling leaves a bright/dark line along the axis.
  for (int j : {0, nth - 1})
    for (int i = 0; i < g.s.nr; ++i) {
      double r = 0, t = 0, rr = 0, th = 0, ph = 0;
      for (int k = 0; k < g.s.nph; ++k) { const size_t idx = (size_t(k) * nth + j) * g.s.nr + i; r += g.rho[idx]; t += g.ut[idx]; rr += g.ur[idx]; th += g.uth[idx]; ph += g.uph[idx]; }
      const double n = g.s.nph;
      for (int k = 0; k < g.s.nph; ++k) { const size_t idx = (size_t(k) * nth + j) * g.s.nr + i; g.rho[idx] = float(r / n); g.ut[idx] = float(t / n); g.ur[idx] = float(rr / n); g.uth[idx] = float(th / n); g.uph[idx] = float(ph / n); }
    }
}

// Near the poles the phi nodes are much closer together (in length) than the mu nodes: sinTheta dphi << dtheta = dmu / sinTheta. Average each row over a
// phi window of dmu / sin^2(theta) radians (a periodic box filter, normalised: the row sums, hence the particle number, are kept), so the cloud has the same
// resolution in every direction and the sparse sampling does not leave a bright/dark thread along the axis.
inline void smooth_polar(Grid& g) {
  const int nth = g.s.nth, nph = g.s.nph;
  if (nth < 3) return;
  const double dmu = 2.0 * g.s.mu_max / (nth - 1), dphi = 2.0 * M_PI / nph;
  std::vector<double> buf(nph);
  for (int j = 0; j < nth; ++j) {
    const double mu = g.s.mu(j), s2 = std::max(1.0 - mu * mu, 1e-6);
    const int half = std::min(nph / 2, int(std::floor(0.5 * (dmu / s2 / dphi - 1.0))));  // window of dmu/sin^2 radians; none where the phi cell is not finer than the mu cell
    if (half < 1) continue;
    for (std::vector<float>* f : {&g.rho, &g.ut, &g.ur, &g.uth, &g.uph})
      for (int i = 0; i < g.s.nr; ++i) {
        for (int k = 0; k < nph; ++k) buf[k] = (*f)[(size_t(k) * nth + j) * g.s.nr + i];
        for (int k = 0; k < nph; ++k) {
          double acc = 0;
          for (int d = -half; d <= half; ++d) acc += buf[((k + d) % nph + nph) % nph];
          (*f)[(size_t(k) * nth + j) * g.s.nr + i] = float(acc / (2 * half + 1));
        }
      }
  }
}

struct GridlessCloud {
  GridSpec s;
  std::vector<float> pos_inv2;    // 4 floats per bucket entry: (x, y, z, inv_2sig2) in Boyer-Lindquist quasi-Cartesian coords
  std::vector<float> ucov;        // 4 floats per bucket entry: (u_t, u_r, u_theta, u_phi) exact individual covariant 4-velocity
  std::vector<int> cell_start;    // size nr * nth * nph
  std::vector<int> cell_end;      // size nr * nth * nph
  size_t active_particles = 0;
};

// Builds a log-spherical spatial hash CSR table (nr x nth x nph buckets) where each particle is inserted into every bucket overlapped
// by its 3-sigma 3D Gaussian sphere (sigma = rad_rel * r). On the GPU, a ray sub-step at (r, mu, phi) queries only its single containing bucket.
inline GridlessCloud build_gridless(const std::vector<pilot::Pilot>& v, const GridSpec& s, double rad_at_10M = 0.0) {
  GridlessCloud gc;
  gc.s = s;
  const int nr = s.nr, nth = s.nth, nph = s.nph;
  const size_t n_cells = size_t(nr) * nth * nph;
  const double l0 = std::log(s.r_min), l1 = std::log(s.r_max), dl = l1 - l0;
  const double rad_rel = (rad_at_10M > 0.0) ? (rad_at_10M / 10.0) : 0.018;

  struct RawP {
    float x, y, z, inv_2sig2;
    float ut_norm, ur, uth, uph;
    int i0, i1, j0, j1, k0, k1;
  };
  std::vector<RawP> raw;
  raw.reserve(v.size());
  std::vector<int> counts(n_cells, 0);

  for (const auto& p : v) {
    const auto st = p.state();
    if (p.captured() || !(st.r > s.r_min) || !(st.r < s.r_max)) continue;
    const double mu = std::cos(st.theta);
    if (std::abs(mu) > s.mu_max) continue;
    const double sin_th = std::sin(st.theta);
    const auto& c = p.consts();
    const auto z = pilot::zamo(c.a, st.r, st.theta);
    const double gam = 1.0 / std::sqrt(1.0 - dot(st.beta, st.beta));
    const double u_t = -c.E, u_ph = c.L;
    const double u_r = gam * st.beta.x * std::sqrt(z.Sigma / z.Delta), u_th = gam * st.beta.y * std::sqrt(z.Sigma);

    const double sig = std::max(0.02, rad_rel * st.r);
    const double r_sup = 3.0 * sig;
    const double inv_2sig2 = 1.0 / (2.0 * sig * sig);

    const double x = st.r * sin_th * std::cos(st.phi);
    const double y = st.r * sin_th * std::sin(st.phi);
    const double zc = st.r * mu;

    const double dlnr = r_sup / st.r;
    const double dmu = r_sup / st.r;
    const int i0 = std::max(0, int(std::floor(((std::log(st.r) - dlnr) - l0) / dl * nr)));
    const int i1 = std::min(nr - 1, int(std::floor(((std::log(st.r) + dlnr) - l0) / dl * nr)));
    const int j0 = std::max(0, int(std::floor(((mu - dmu) + s.mu_max) / (2.0 * s.mu_max) * nth)));
    const int j1 = std::min(nth - 1, int(std::floor(((mu + dmu) + s.mu_max) / (2.0 * s.mu_max) * nth)));

    const double r_cyl = st.r * sin_th;
    bool full_phi = (r_cyl <= r_sup * 1.05);
    int k0 = 0, k1 = nph - 1;
    if (!full_phi) {
      const double dphi = std::asin(std::min(1.0, r_sup / r_cyl));
      double ph = std::fmod(st.phi, 2.0 * M_PI);
      if (ph < 0) ph += 2.0 * M_PI;
      k0 = int(std::floor((ph - dphi) / (2.0 * M_PI) * nph));
      k1 = int(std::floor((ph + dphi) / (2.0 * M_PI) * nph));
      if (k1 - k0 >= nph - 1) { full_phi = true; k0 = 0; k1 = nph - 1; }
    }

    RawP rp{float(x), float(y), float(zc), float(inv_2sig2), float(u_t), float(u_r), float(u_th), float(u_ph), i0, i1, j0, j1, k0, k1};
    raw.push_back(rp);
    for (int kk = k0; kk <= k1; ++kk) {
      const int kw = ((kk % nph) + nph) % nph;
      for (int jj = j0; jj <= j1; ++jj)
        for (int ii = i0; ii <= i1; ++ii)
          ++counts[(size_t(kw) * nth + jj) * nr + ii];
    }
  }

  gc.active_particles = raw.size();
  gc.cell_start.resize(n_cells);
  gc.cell_end.resize(n_cells);
  int running = 0;
  for (size_t c = 0; c < n_cells; ++c) {
    gc.cell_start[c] = running;
    gc.cell_end[c] = running;
    running += counts[c];
  }
  gc.pos_inv2.resize(size_t(running) * 4);
  gc.ucov.resize(size_t(running) * 4);
  for (const auto& rp : raw) {
    for (int kk = rp.k0; kk <= rp.k1; ++kk) {
      const int kw = ((kk % nph) + nph) % nph;
      for (int jj = rp.j0; jj <= rp.j1; ++jj)
        for (int ii = rp.i0; ii <= rp.i1; ++ii) {
          const size_t cid = (size_t(kw) * nth + jj) * nr + ii;
          const int dst = gc.cell_end[cid]++;
          gc.pos_inv2[4 * dst + 0] = rp.x;
          gc.pos_inv2[4 * dst + 1] = rp.y;
          gc.pos_inv2[4 * dst + 2] = rp.z;
          gc.pos_inv2[4 * dst + 3] = rp.inv_2sig2;
          gc.ucov[4 * dst + 0] = rp.ut_norm;
          gc.ucov[4 * dst + 1] = rp.ur;
          gc.ucov[4 * dst + 2] = rp.uth;
          gc.ucov[4 * dst + 3] = rp.uph;
        }
    }
  }
  return gc;
}

// Memory-compact CSR spatial hash: stores ONE flat array of unique active particles (N_active) and
// a 4-byte-per-entry cell_indices list referencing [0, active_particles), reducing cell entry footprint
// from 32 bytes (8 floats) to 4 bytes (1 int).
struct CompactGridlessCloud {
  GridSpec s;
  std::vector<float> pos_inv2;    // 4 * active_particles floats: (x, y, z, inv_2sig2) in Boyer-Lindquist quasi-Cartesian coords
  std::vector<float> ucov;        // 4 * active_particles floats: (u_t, u_r, u_theta, u_phi) exact individual covariant 4-velocity
  std::vector<int> cell_start;    // size nr * nth * nph
  std::vector<int> cell_end;      // size nr * nth * nph
  std::vector<int> cell_indices;  // particle IDs into [0, active_particles)
  size_t active_particles = 0;
};

inline CompactGridlessCloud build_gridless_compact(const std::vector<pilot::Pilot>& v, const GridSpec& s, double rad_at_10M = 0.0) {
  CompactGridlessCloud gc;
  gc.s = s;
  const int nr = s.nr, nth = s.nth, nph = s.nph;
  const size_t n_cells = size_t(nr) * nth * nph;
  const double l0 = std::log(s.r_min), l1 = std::log(s.r_max), dl = l1 - l0;
  const double rad_rel = (rad_at_10M > 0.0) ? (rad_at_10M / 10.0) : 0.018;

  struct CellRange {
    int i0, i1, j0, j1, k0, k1;
  };
  std::vector<CellRange> ranges;
  ranges.reserve(v.size());
  gc.pos_inv2.reserve(v.size() * 4);
  gc.ucov.reserve(v.size() * 4);
  std::vector<int> counts(n_cells, 0);

  for (const auto& p : v) {
    const auto st = p.state();
    if (p.captured() || !(st.r > s.r_min) || !(st.r < s.r_max)) continue;
    const double mu = std::cos(st.theta);
    if (std::abs(mu) > s.mu_max) continue;
    const double sin_th = std::sin(st.theta);
    const auto& c = p.consts();
    const auto z = pilot::zamo(c.a, st.r, st.theta);
    const double gam = 1.0 / std::sqrt(1.0 - dot(st.beta, st.beta));
    const double u_t = -c.E, u_ph = c.L;
    const double u_r = gam * st.beta.x * std::sqrt(z.Sigma / z.Delta), u_th = gam * st.beta.y * std::sqrt(z.Sigma);

    const double sig = std::max(0.02, rad_rel * st.r);
    const double r_sup = 3.0 * sig;
    const double inv_2sig2 = 1.0 / (2.0 * sig * sig);

    const double x = st.r * sin_th * std::cos(st.phi);
    const double y = st.r * sin_th * std::sin(st.phi);
    const double zc = st.r * mu;

    const double dlnr = r_sup / st.r;
    const double dmu = r_sup / st.r;
    const int i0 = std::max(0, int(std::floor(((std::log(st.r) - dlnr) - l0) / dl * nr)));
    const int i1 = std::min(nr - 1, int(std::floor(((std::log(st.r) + dlnr) - l0) / dl * nr)));
    const int j0 = std::max(0, int(std::floor(((mu - dmu) + s.mu_max) / (2.0 * s.mu_max) * nth)));
    const int j1 = std::min(nth - 1, int(std::floor(((mu + dmu) + s.mu_max) / (2.0 * s.mu_max) * nth)));

    const double r_cyl = st.r * sin_th;
    bool full_phi = (r_cyl <= r_sup * 1.05);
    int k0 = 0, k1 = nph - 1;
    if (!full_phi) {
      const double dphi = std::asin(std::min(1.0, r_sup / r_cyl));
      double ph = std::fmod(st.phi, 2.0 * M_PI);
      if (ph < 0) ph += 2.0 * M_PI;
      k0 = int(std::floor((ph - dphi) / (2.0 * M_PI) * nph));
      k1 = int(std::floor((ph + dphi) / (2.0 * M_PI) * nph));
      if (k1 - k0 >= nph - 1) { full_phi = true; k0 = 0; k1 = nph - 1; }
    }

    gc.pos_inv2.push_back(float(x));
    gc.pos_inv2.push_back(float(y));
    gc.pos_inv2.push_back(float(zc));
    gc.pos_inv2.push_back(float(inv_2sig2));
    gc.ucov.push_back(float(u_t));
    gc.ucov.push_back(float(u_r));
    gc.ucov.push_back(float(u_th));
    gc.ucov.push_back(float(u_ph));
    ranges.push_back({i0, i1, j0, j1, k0, k1});

    for (int kk = k0; kk <= k1; ++kk) {
      const int kw = ((kk % nph) + nph) % nph;
      for (int jj = j0; jj <= j1; ++jj)
        for (int ii = i0; ii <= i1; ++ii)
          ++counts[(size_t(kw) * nth + jj) * nr + ii];
    }
  }

  gc.active_particles = ranges.size();
  gc.cell_start.resize(n_cells);
  gc.cell_end.resize(n_cells);
  int running = 0;
  for (size_t c = 0; c < n_cells; ++c) {
    gc.cell_start[c] = running;
    gc.cell_end[c] = running;
    running += counts[c];
  }
  gc.cell_indices.resize(size_t(running));
  for (size_t pid = 0; pid < ranges.size(); ++pid) {
    const auto& rg = ranges[pid];
    for (int kk = rg.k0; kk <= rg.k1; ++kk) {
      const int kw = ((kk % nph) + nph) % nph;
      for (int jj = rg.j0; jj <= rg.j1; ++jj)
        for (int ii = rg.i0; ii <= rg.i1; ++ii) {
          const size_t cid = (size_t(kw) * nth + jj) * nr + ii;
          gc.cell_indices[gc.cell_end[cid]++] = int(pid);
        }
    }
  }
  return gc;
}

}  // namespace bhs::debris
