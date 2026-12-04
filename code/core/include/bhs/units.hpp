#pragma once
// Real units for a black hole of mass M (geometric units G = c = 1 inside the code, lengths and times in M).
// t_g = G M / c^3 (s), r_g = G M / c^2 (km). Sgr A*: M = 4.297e6 Msun (GRAVITY 2021) gives t_g = 21.16 s, r_g = 6.345e6 km.
// Circular equatorial Kerr orbit (prograde, a in [0, 1)), all in units of M:
//   Omega = 1 / (r^{3/2} + a),  u^t = (1 + a r^{-3/2}) / sqrt(1 - 3/r + 2 a r^{-3/2}),  dtau/dt = 1/u^t,  period (coordinate time) = 2 pi (r^{3/2} + a).
#include <bhs/kerr.hpp>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace bhs::units {

constexpr double kTsun = 4.925490947e-6;  // G Msun / c^3 in seconds
constexpr double kC_km_s = 299792.458;

struct Scale {
  double mass_msun;
  double t_g() const { return kTsun * mass_msun; }          // seconds per M
  double r_g_km() const { return kC_km_s * t_g(); }         // km per M
};
inline Scale sgr_a_star() { return {4.297e6}; }

struct CircularOrbit {
  double r, omega, period, u_t, dtau_dt;  // lengths/times in M
};
// Valid for r above the photon orbit (u^t real); callers use r >= ISCO.
inline CircularOrbit circular(double a, double r) {
  const double s = std::pow(r, -1.5), den = std::sqrt(1.0 - 3.0 / r + 2.0 * a * s);
  CircularOrbit o;
  o.r = r; o.omega = 1.0 / (std::pow(r, 1.5) + a); o.period = 2.0 * M_PI * (std::pow(r, 1.5) + a);
  o.u_t = (1.0 + a * s) / den; o.dtau_dt = 1.0 / o.u_t;
  return o;
}

struct Step { double r; double t_coord; double tau; };  // radius, elapsed coordinate time and proper time (M) of a slow descent
// Slow descent through circular orbits from r_start down to r_end (log-spaced, n steps), `orbits_per_step` revolutions at each radius.
// A schedule for the video: the radius at each step and the cumulative times, to be mapped to real seconds with Scale.
inline std::vector<Step> descent(double a, double r_start, double r_end, int n, double orbits_per_step = 0.25) {
  std::vector<Step> out;
  double t = 0, tau = 0;
  for (int i = 0; i < n; ++i) {
    const double x = n > 1 ? double(i) / (n - 1) : 0.0;
    const double r = r_start * std::pow(r_end / r_start, x);
    const auto o = circular(a, r);
    out.push_back({r, t, tau});
    t += orbits_per_step * o.period; tau += orbits_per_step * o.period * o.dtau_dt;
  }
  return out;
}

inline std::string human_time(double seconds) {
  char b[64];
  if (seconds < 1e-3) std::snprintf(b, sizeof b, "%.1f us", seconds * 1e6);
  else if (seconds < 1.0) std::snprintf(b, sizeof b, "%.1f ms", seconds * 1e3);
  else if (seconds < 120.0) std::snprintf(b, sizeof b, "%.1f s", seconds);
  else if (seconds < 7200.0) std::snprintf(b, sizeof b, "%.1f min", seconds / 60.0);
  else if (seconds < 172800.0) std::snprintf(b, sizeof b, "%.1f h", seconds / 3600.0);
  else std::snprintf(b, sizeof b, "%.1f d", seconds / 86400.0);
  return b;
}
inline std::string human_length(double km) {
  char b[64];
  if (km < 1e7) std::snprintf(b, sizeof b, "%.0f km", km);
  else if (km < 1.5e9) std::snprintf(b, sizeof b, "%.2f million km", km / 1e6);
  else std::snprintf(b, sizeof b, "%.2f AU", km / 1.495978707e8);
  return b;
}
// HUD line for a circular orbit at radius r (in M): "r = 10 M = 63.5 million km | orbit 70.1 min | ship clock 0.84x"
inline std::string hud_line(const Scale& s, double a, double r) {
  const auto o = circular(a, r);
  char b[200];
  std::snprintf(b, sizeof b, "r = %.1f M = %s | orbit %s | clock %.3fx", r, human_length(r * s.r_g_km()).c_str(), human_time(o.period * s.t_g()).c_str(), o.dtau_dt);
  return b;
}

}  // namespace bhs::units
