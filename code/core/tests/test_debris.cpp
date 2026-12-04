#include <doctest/doctest.h>

#include <bhs/debris.hpp>
#include <cmath>

using namespace bhs;

namespace {
double energy_of(double a, const pilot::State& s) {
  const double g = 1.0 / std::sqrt(1.0 - dot(s.beta, s.beta));
  const auto f = pilot::zamo(a, s.r, s.theta);
  return g * (f.alpha + f.omega * f.varpi * s.beta.z);
}
}  // namespace

TEST_CASE("debris: Schwarzschild constants from apsides satisfy R(rp) = R(ra) = 0") {
  for (double ra : {20.0, 60.0, 400.0}) {
    const auto c = debris::equatorial_constants(0.0, 10.0, ra);
    CHECK(c.Q == doctest::Approx(0.0).epsilon(1e-12));
    CHECK(std::abs(pilot::R(10.0, c)) < 1e-12 * std::pow(10.0, 4));
    CHECK(std::abs(pilot::R(ra, c)) < 1e-12 * std::pow(ra, 4));  // relative to r^4: the scale of R
    CHECK(c.E < 1.0);
  }
}

TEST_CASE("debris: Kerr (prograde and retrograde) constants from apsides satisfy R(rp) = R(ra) = 0") {
  for (double a : {0.9, -0.9, 0.5}) {
    const auto c = debris::equatorial_constants(a, 8.0, 40.0);
    CHECK(std::abs(pilot::R(8.0, c)) < 1e-6);
    CHECK(std::abs(pilot::R(40.0, c)) < 1e-6);
    CHECK(c.L * a >= -1e-12 * std::abs(a));  // the sign of L follows the orbit's sense: prograde orbits for a > 0 are the default; a < 0 is the mirrored spin
  }
}

TEST_CASE("debris: a particle started at apoapsis has the requested periapsis and apoapsis") {
  const double a = 0.9, rp = 9.0, ra = 45.0;
  auto p = debris::at_apsides(a, rp, ra, 0.0);
  const auto s0 = p.state();
  CHECK(s0.r == doctest::Approx(ra).epsilon(1e-12));
  CHECK(std::abs(s0.beta.x) < 1e-9);  // turning point: no radial velocity
  double rmin = 1e9, rmax = 0;
  for (int i = 0; i < 400; ++i) {
    p.advance(5.0);
    const auto s = p.state();
    rmin = std::min(rmin, s.r);
    rmax = std::max(rmax, s.r);
    CHECK(energy_of(a, s) == doctest::Approx(energy_of(a, s0)).epsilon(1e-8));
  }
  CHECK(rmin == doctest::Approx(rp).epsilon(2e-3));  // sampled every 5 of proper time: the minimum is within the sampling
  CHECK(rmax == doctest::Approx(ra).epsilon(1e-4));  // sampled, so a few samples short of the exact apoapsis
}

TEST_CASE("debris: Schwarzschild periapsis advance per orbit matches the exact (Darwin) integral") {
  const double rp = 70.0, ra = 130.0;  // e = 0.3, p = 2 rp ra / (rp + ra) = 91
  const double p_lat = 2.0 * rp * ra / (rp + ra);
  auto pt = debris::at_apsides(0.0, rp, ra, 0.0);
  // two consecutive apoapsis passages: the azimuth at the second minus 2 pi is the precession
  double prev_r = pt.state().r, prev_prev = prev_r;
  double phi_first = -1, phi_second = -1;
  int found = 0;
  double last_phi = 0;
  for (int i = 0; i < 20000 && found < 2; ++i) {
    pt.advance(2.0);
    const auto s = pt.state();
    if (prev_r > prev_prev && prev_r > s.r && prev_r > 0.5 * (rp + ra)) {  // local maximum of r: apoapsis passed in the previous step
      (found == 0 ? phi_first : phi_second) = last_phi;
      ++found;
    }
    prev_prev = prev_r; prev_r = s.r; last_phi = s.phi;
  }
  REQUIRE(found == 2);
  const double dphi = (phi_second - phi_first) - 2.0 * M_PI;
  // exact Schwarzschild orbit (Darwin 1959; Cutler, Kennefick & Poisson 1994): dphi/dchi = sqrt(p / (p - 6 - 2 e cos chi)), periodic in chi,
  // so the equally spaced sum converges to rounding. The weak-field 6 pi / p is 5 % lower for this orbit.
  const double e = (ra - rp) / (ra + rp);
  double sum = 0;
  const int n = 2000;
  for (int i = 0; i < n; ++i) sum += std::sqrt(p_lat / (p_lat - 6.0 - 2.0 * e * std::cos(2.0 * M_PI * i / n)));
  const double exact = sum * 2.0 * M_PI / n - 2.0 * M_PI;
  CHECK(dphi == doctest::Approx(exact).epsilon(3e-3).scale(0));  // apoapsis is located to one step of proper time: measured within 1e-3
  CHECK(exact == doctest::Approx(6.0 * M_PI / p_lat).epsilon(0.06).scale(0));
}

TEST_CASE("debris: ring particles are bound circular-ish orbits inside the requested radii") {
  debris::RingSpec spec;
  spec.a = 0.9; spec.r_in = 8.0; spec.r_out = 20.0; spec.incl_sigma_deg = 3.0; spec.speed_sigma = 0.01;
  const auto v = debris::ring(spec, 200, 12345u);
  REQUIRE(v.size() == 200);
  for (const auto& p : v) {
    const auto s = p.state();
    CHECK(s.r >= spec.r_in - 1e-9);
    CHECK(s.r <= spec.r_out + 1e-9);
    CHECK(std::abs(s.theta - M_PI / 2) < 0.5);  // within ~ 6 sigma of the equator
    CHECK(energy_of(spec.a, s) < 1.0);          // bound
    CHECK(energy_of(spec.a, s) > 0.5);
  }
  // same seed -> same ring
  const auto w = debris::ring(spec, 200, 12345u);
  CHECK(w[17].state().r == v[17].state().r);
  CHECK(w[17].state().phi == v[17].state().phi);
}

TEST_CASE("debris: advance_all (threads) equals advancing each particle alone, and the same ring evolves identically twice") {
  debris::RingSpec spec;
  spec.a = 0.9; spec.r_in = 8.0; spec.r_out = 20.0;
  auto v = debris::ring(spec, 64, 7u);
  auto w = v;
  debris::advance_all(v, 30.0);
  for (auto& p : w) p.advance(30.0);
  for (size_t i = 0; i < v.size(); ++i) {
    CHECK(v[i].state().r == w[i].state().r);
    CHECK(v[i].state().phi == w[i].state().phi);
  }
}

TEST_CASE("debris: tidal stream is a set of bound orbits sharing the periapsis, with an energy spread") {
  debris::StreamSpec spec;
  spec.a = 0.0; spec.r_peri = 12.0; spec.r_apo_min = 150.0; spec.r_apo_max = 900.0;
  const auto v = debris::stream(spec, 100, 99u);
  REQUIRE(v.size() == 100);
  double emin = 2, emax = 0;
  for (const auto& p : v) {
    const double E = energy_of(spec.a, p.state());
    emin = std::min(emin, E); emax = std::max(emax, E);
    CHECK(E < 1.0);
    CHECK(std::abs(pilot::R(spec.r_peri, p.consts())) < 1e-6);  // all have the same periapsis
  }
  CHECK(emax - emin > 1e-4);  // a spread, so the stream elongates
}

TEST_CASE("debris: advance_to_time brings every particle to the same coordinate time") {
  debris::RingSpec spec;
  spec.a = 0.9; spec.r_in = 8.0; spec.r_out = 20.0;
  auto v = debris::ring(spec, 40, 3u);
  debris::advance_to_time(v, 500.0);
  for (const auto& p : v) CHECK(std::abs(p.state().t - 500.0) < 1e-3);  // dt / dtau varies along an inclined orbit; 2e-6 of the period is far below what an image shows
  // a circular equatorial Schwarzschild orbit has dphi/dt = r^-3/2: after t = 500 the azimuth is phi0 + 500 r^-3/2
  auto w = std::vector<pilot::Pilot>{pilot::Pilot(0.0, 10.0, M_PI / 2, 0.0, {0, 0, lorentz::circular_beta(0.0, 10.0, M_PI / 2)})};
  debris::advance_to_time(w, 500.0);
  CHECK(w[0].state().phi == doctest::Approx(500.0 * std::pow(10.0, -1.5)).epsilon(1e-6));
}

TEST_CASE("debris: grid deposition conserves the number of particles and puts them where they are") {
  debris::RingSpec spec;
  spec.a = 0.0; spec.r_in = 10.0; spec.r_out = 10.0; spec.incl_sigma_deg = 0.0;
  const int n = 500;
  auto v = debris::ring(spec, n, 5u);
  debris::GridSpec gs;  // defaults: ln r between 2 and 60, |mu| < 0.5
  const auto g = debris::deposit(v, gs);
  double tot = 0;
  for (float x : g.rho) tot += x;
  CHECK(tot == doctest::Approx(double(n)).epsilon(1e-6));
  // the mean radius of the mass is 10 (the ring) and it all sits at the equator
  double sr = 0, smu = 0;
  for (int k = 0; k < gs.nph; ++k)
    for (int j = 0; j < gs.nth; ++j)
      for (int i = 0; i < gs.nr; ++i) {
        const double m = g.rho[(size_t(k) * gs.nth + j) * gs.nr + i];
        sr += m * std::exp(gs.ln_r(i));
        smu += m * gs.mu(j);
      }
  CHECK(sr / n == doctest::Approx(10.0).epsilon(2e-3));
  CHECK(std::abs(smu / n) < 1e-3);
}

TEST_CASE("debris: the mean covariant velocity of a circular ring is u_t = -E, u_phi = L of that orbit") {
  debris::RingSpec spec;
  spec.a = 0.0; spec.r_in = 10.0; spec.r_out = 10.0; spec.incl_sigma_deg = 0.0;
  auto v = debris::ring(spec, 2000, 11u);
  debris::GridSpec gs;
  const auto g = debris::deposit(v, gs);
  // Schwarzschild circular orbit at r = 10: E = (1 - 2/r)/sqrt(1 - 3/r), L = sqrt(r)/sqrt(1 - 3/r)
  const double E = (1.0 - 0.2) / std::sqrt(1.0 - 0.3), L = std::sqrt(10.0) / std::sqrt(1.0 - 0.3);
  // find the heaviest cell and check its mean velocity
  size_t best = 0;
  for (size_t c = 0; c < g.rho.size(); ++c) if (g.rho[c] > g.rho[best]) best = c;
  REQUIRE(g.rho[best] > 0);
  CHECK(-g.ut[best] / g.rho[best] == doctest::Approx(E).epsilon(5e-3));
  CHECK(g.uph[best] / g.rho[best] == doctest::Approx(L).epsilon(5e-3));
  CHECK(std::abs(g.ur[best] / g.rho[best]) < 5e-3);
}

TEST_CASE("debris: star cluster is isotropic, bound and inside the requested radii") {
  debris::ClusterSpec spec;
  spec.a = 0.9; spec.r_min = 15.0; spec.r_max = 60.0;
  const auto v = debris::cluster(spec, 3000, 21u);
  REQUIRE(v.size() == 3000);
  double smu = 0, smu2 = 0;
  for (const auto& p : v) {
    const auto s = p.state();
    CHECK(s.r >= spec.r_min - 1e-9);
    CHECK(s.r <= spec.r_max + 1e-9);
    CHECK(energy_of(spec.a, s) < 1.0);  // bound
    const double mu = std::cos(s.theta);
    smu += mu; smu2 += mu * mu;
  }
  CHECK(std::abs(smu / v.size()) < 0.04);                  // symmetric about the equator
  CHECK(smu2 / v.size() == doctest::Approx(1.0 / 3.0).epsilon(0.05));  // <mu^2> = 1/3 for an isotropic distribution
}

TEST_CASE("debris: retrograde ring and retrograde stream have L of the opposite sign, same shape") {
  debris::RingSpec rs; rs.a = 0.9; rs.r_in = 10; rs.r_out = 10; rs.incl_sigma_deg = 0.0;
  const auto pro = debris::ring(rs, 4, 1u);
  rs.prograde = false;
  const auto ret = debris::ring(rs, 4, 1u);
  for (size_t i = 0; i < 4; ++i) {
    CHECK(pro[i].consts().L > 0);
    CHECK(ret[i].consts().L < 0);
    CHECK(pro[i].state().r == ret[i].state().r);
  }
  debris::StreamSpec ss; ss.a = 0.9; ss.r_peri = 12; ss.r_apo_min = 60; ss.r_apo_max = 100; ss.prograde = false;
  const auto st = debris::stream(ss, 5, 2u);
  for (const auto& p : st) {
    CHECK(p.consts().L < 0);
    CHECK(std::abs(pilot::R(12.0, p.consts())) < 1e-9 * 12.0 * 12.0 * 12.0 * 12.0 * 100);
  }
}

TEST_CASE("debris: fold_edges makes the poles as dense as the rest for a cloud that fills the sphere (mu_max = 1)") {
  debris::ClusterSpec spec; spec.a = 0.9; spec.r_min = 15.0; spec.r_max = 60.0;
  const auto v = debris::cluster(spec, 8000, 5u);
  debris::GridSpec gs; gs.nr = 12; gs.nth = 11; gs.nph = 16; gs.r_min = 10.0; gs.r_max = 80.0; gs.mu_max = 1.0;
  auto g = debris::deposit(v, gs);
  auto plane = [&](const debris::Grid& gg, int j) { double s = 0; for (int k = 0; k < gs.nph; ++k) for (int i = 0; i < gs.nr; ++i) s += gg.rho[(size_t(k) * gs.nth + j) * gs.nr + i]; return s; };
  const double interior = 0.25 * (plane(g, 4) + plane(g, 5) + plane(g, 3) + plane(g, 6));
  const double ratio_before = 0.5 * (plane(g, 0) + plane(g, gs.nth - 1)) / interior;
  debris::fold_edges(g);
  const double ratio_after = 0.5 * (plane(g, 0) + plane(g, gs.nth - 1)) / interior;
  CHECK(ratio_before == doctest::Approx(0.5).epsilon(0.2));
  CHECK(ratio_after == doctest::Approx(1.0).epsilon(0.2));
}

TEST_CASE("debris: smooth_polar keeps the particle number and flattens the phi noise near the poles only") {
  debris::GridSpec gs; gs.nr = 4; gs.nth = 17; gs.nph = 64; gs.r_min = 10.0; gs.r_max = 80.0; gs.mu_max = 1.0;
  debris::Grid g; g.s = gs;
  const size_t N = size_t(gs.nr) * gs.nth * gs.nph;
  g.rho.assign(N, 0.f); g.ut = g.ur = g.uth = g.uph = g.rho;
  // a single spike at phi node 5 in the row next to the pole (j = 1) and one on the equator row (j = 8)
  g.rho[(size_t(5) * gs.nth + 1) * gs.nr + 2] = 64.f;
  g.rho[(size_t(5) * gs.nth + 8) * gs.nr + 2] = 64.f;
  debris::smooth_polar(g);
  double pole = 0, pole_max = 0, eq = 0, eq_max = 0;
  for (int k = 0; k < gs.nph; ++k) {
    const float a = g.rho[(size_t(k) * gs.nth + 1) * gs.nr + 2], b = g.rho[(size_t(k) * gs.nth + 8) * gs.nr + 2];
    pole += a; pole_max = std::max<double>(pole_max, a); eq += b; eq_max = std::max<double>(eq_max, b);
  }
  CHECK(pole == doctest::Approx(64.0).epsilon(1e-5));
  CHECK(eq == doctest::Approx(64.0).epsilon(1e-5));
  CHECK(eq_max == doctest::Approx(64.0));   // the equator row is untouched
  CHECK(pole_max < 32.0);                   // the polar row is spread over several phi nodes
}
