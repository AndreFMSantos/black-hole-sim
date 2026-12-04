#pragma once
// Orbit preview for the flight mode: where the ship is going if the thrusters stay off.
//
// The ship is a pilot::Pilot on an exact Kerr timelike geodesic with constants (E, L, Q). The radial turning points are the roots of the radial potential R(r)
// (it only depends on r and the constants, whatever the latitude), so periapsis and apoapsis are exact, not read off a sampled path; the path is the geodesic integrated
// ahead from the current state (a copy of the pilot, no thrust). Inclined Kerr orbits precess, so the path is not a closed ellipse: it is the true trajectory.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "kerr.hpp"
#include "pilot.hpp"

namespace bhs::orbit {

enum class Kind { Bound, Escape, Plunge };

struct Point { double r, theta, phi; };
struct Cart { double x, y, z; };
inline Cart cartesian(const Point& p) {  // pseudo-Cartesian from the Boyer-Lindquist angles (the map only needs the picture, not the exact KS coordinates)
  const double s = std::sin(p.theta);
  return {p.r * s * std::cos(p.phi), p.r * s * std::sin(p.phi), p.r * std::cos(p.theta)};
}

struct Preview {
  Kind kind = Kind::Plunge;
  double r_peri = 0.0, r_apo = std::numeric_limits<double>::infinity(), ecc = 0.0;
  double E = 0.0, L = 0.0, Q = 0.0;
  std::vector<Point> path;  // from the current position, equal steps of proper time
  double tau_horizon = 0.0;
};

namespace detail {
// R(r) >= 0 is the allowed region; the scale of R is r^4, so the tolerance is relative to it
inline bool allowed(double r, const pilot::Consts& c) { return pilot::R(r, c) >= -1e-12 * r * r * r * r; }
// the boundary between r_in (allowed) and r_out (forbidden) by bisection
inline double bisect(double r_in, double r_out, const pilot::Consts& c) {
  for (int i = 0; i < 80; ++i) {
    const double m = 0.5 * (r_in + r_out);
    (allowed(m, c) ? r_in : r_out) = m;
  }
  return 0.5 * (r_in + r_out);
}
}  // namespace detail

inline Preview predict(const pilot::Pilot& ship, int n_samples = 400) {
  Preview pv;
  const auto c = ship.consts();
  const auto s0 = ship.state();
  pv.E = c.E; pv.L = c.L; pv.Q = c.Q;
  const double a = c.a, r_plus = kerr::horizon(a), r0 = s0.r, rmax = 5000.0, step = 1.002;
  // outward: first forbidden radius, or none (unbound)
  double r_out = std::numeric_limits<double>::infinity();
  {
    double prev = r0;
    for (double r = r0 * step; r < rmax; r *= step) {
      if (!detail::allowed(r, c)) { r_out = detail::bisect(prev, r, c); break; }
      prev = r;
    }
  }
  // inward: first forbidden radius, or the horizon (plunge)
  double r_in = r_plus;
  bool plunge = true;
  {
    double prev = r0;
    for (double r = r0 / step; r > r_plus * (1.0 + 1e-6); r /= step) {
      if (!detail::allowed(r, c)) { r_in = detail::bisect(prev, r, c); plunge = false; break; }
      prev = r;
    }
  }
  // at a turning point itself the ship sits on the boundary: the side it does not extend to is that turning point
  if (!plunge && r_in > r0 * (1.0 - 1e-9)) r_in = r0;
  if (std::isfinite(r_out) && r_out < r0 * (1.0 + 1e-9)) r_out = r0;
  // a circular orbit has no allowed room on either side at the resolution of the scan
  const bool circular = !plunge && std::isfinite(r_out) && (r0 - r_in) < 2e-3 * r0 && (r_out - r0) < 2e-3 * r0;
  if (circular) { r_in = r_out = r0; }
  const bool has_out = std::isfinite(r_out);
  // where the ship goes depends on the direction it moves in: outward it is stopped at the apoapsis (if there is one) and comes back; inward it turns at the periapsis (if there is one)
  const bool moving_out = std::abs(s0.beta.x) > 1e-12 ? s0.beta.x > 0.0 : (!plunge && r_in == r0);
  pv.r_peri = plunge ? r_plus : r_in;
  pv.r_apo = r_out;
  if (circular) pv.kind = Kind::Bound;
  else if (moving_out) pv.kind = !has_out ? Kind::Escape : plunge ? Kind::Plunge : Kind::Bound;  // out to the apoapsis, then back in: turns at the periapsis or plunges
  else pv.kind = plunge ? Kind::Plunge : has_out ? Kind::Bound : Kind::Escape;
  pv.ecc = pv.kind == Kind::Bound ? (pv.r_apo - pv.r_peri) / (pv.r_apo + pv.r_peri) : 1.0;
  // horizon of the preview (proper time)
  if (pv.kind == Kind::Bound) {
    const double sm = 0.5 * (pv.r_peri + pv.r_apo);
    pv.tau_horizon = std::min(6000.0, 2.0 * M_PI * sm * std::sqrt(sm));
  } else if (pv.kind == Kind::Escape) {
    pv.tau_horizon = std::min(3000.0, 3.0 * r0 + 100.0);
  } else {
    pv.tau_horizon = std::min(3000.0, 1.5 * r0 * std::sqrt(r0) + 50.0);
  }
  pilot::Pilot p = ship;  // a copy: the real ship is untouched
  const double dtau = pv.tau_horizon / std::max(2, n_samples);
  pv.path.push_back({s0.r, s0.theta, s0.phi});
  for (int i = 0; i < n_samples; ++i) {
    p.advance(dtau);
    const auto s = p.state();
    pv.path.push_back({s.r, s.theta, s.phi});
    if (p.captured()) break;
  }
  return pv;
}

}  // namespace bhs::orbit
