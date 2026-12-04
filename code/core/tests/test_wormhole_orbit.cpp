#include <doctest/doctest.h>

#include <bhs/wormhole_orbit.hpp>
#include <cmath>

using namespace bhs;

namespace {
wh::Params ellis() { wh::Params p; p.rho = 1.0; p.ellis = true; return p; }
wh::Params interstellar() { wh::Params p; p.rho = 1.0; p.a = 0.005; p.M = 0.03498; return p; }
}

TEST_CASE("whorbit: radial fall (L = 0) is uniform motion in l, through the throat, with E conserved") {
  const auto p = ellis();
  auto s = whorbit::from_local(p, 10.0, -0.6, 0.0);  // gamma = 1.25, dl/dtau = -0.75
  CHECK(s.E == doctest::Approx(1.25));
  const double v = s.pl;
  whorbit::advance(p, s, 20.0);
  CHECK(s.l == doctest::Approx(10.0 + v * 20.0).epsilon(1e-9));
  CHECK(s.l < 0.0);  // crossed to the other side
  CHECK(std::abs(s.psi) < 1e-12);
  CHECK(whorbit::h_error(p, s) < 1e-10);
  CHECK(s.t == doctest::Approx(s.E * 20.0).epsilon(1e-9));
}

TEST_CASE("whorbit: normalisation (H) is conserved on a curved orbit, Ellis and Interstellar profile") {
  for (const auto& p : {ellis(), interstellar()}) {
    auto s = whorbit::from_local(p, 6.0, -0.5, 0.15);
    double worst = 0.0;
    for (int i = 0; i < 4000; ++i) { whorbit::advance(p, s, 0.01); worst = std::max(worst, whorbit::h_error(p, s)); }
    CHECK(worst < 1e-8);
  }
}

TEST_CASE("whorbit: enough energy crosses the throat, too little bounces at the analytic turning point") {
  const auto p = ellis();
  // crossing: E^2 - 1 > L^2/rho^2
  auto c = whorbit::from_local(p, 8.0, -0.7, 0.05);
  CHECK(c.E * c.E - 1.0 > c.L * c.L / (p.rho * p.rho));
  double lmin = 1e9;
  for (int i = 0; i < 3000; ++i) { whorbit::advance(p, c, 0.01); lmin = std::min(lmin, c.l); }
  CHECK(lmin < -1.0);
  // bounce: E^2 - 1 < L^2/rho^2
  auto b = whorbit::from_local(p, 8.0, -0.3, 0.3);
  const double lt = whorbit::ellis_turning_point(p.rho, b.E, b.L);
  REQUIRE(lt > 0.0);
  double lmin2 = 1e9;
  for (int i = 0; i < 6000; ++i) { whorbit::advance(p, b, 0.01); lmin2 = std::min(lmin2, b.l); }
  CHECK(lmin2 == doctest::Approx(lt).epsilon(1e-6));
  CHECK(b.pl > 0.0);  // on its way out again
}

TEST_CASE("whorbit: at the turning point E^2 - 1 = L^2 / r^2 exactly") {
  const auto p = ellis();
  auto b = whorbit::from_local(p, 8.0, -0.3, 0.3);
  const double lt = whorbit::ellis_turning_point(p.rho, b.E, b.L);
  const double r2 = p.rho * p.rho + lt * lt;
  CHECK(b.L * b.L / r2 == doctest::Approx(b.E * b.E - 1.0).epsilon(1e-12));
}

TEST_CASE("whorbit: local velocity has the Lorentz factor E and the initial beta") {
  const auto p = ellis();
  const auto s = whorbit::from_local(p, 5.0, -0.3, 0.4);
  const auto v = whorbit::local_velocity(p, s);
  CHECK(v.along_l == doctest::Approx(-0.3).epsilon(1e-12));
  CHECK(v.tangent == doctest::Approx(0.4).epsilon(1e-12));
  CHECK(v.gamma == doctest::Approx(1.0 / std::sqrt(1.0 - 0.25)).epsilon(1e-12));
}

TEST_CASE("whorbit: the pose velocity in (e_l, e_theta, e_phi) agrees with finite differences of the position direction") {
  const auto p = ellis();
  const auto pl = whorbit::plane_from(1.1, 0.7, 0.6);
  auto s = whorbit::from_local(p, 7.0, -0.35, 0.25);
  whorbit::advance(p, s, 3.0);
  const auto a = whorbit::pose(p, pl, s);
  auto s2 = s;
  const double h = 1e-5;
  whorbit::advance(p, s2, h);
  const auto b = whorbit::pose(p, pl, s2);
  const double r = wh::r_of_l(p, s.l);
  // physical tangential speed in the frame of the static observer: r dtheta/dt, r sin(theta) dphi/dt, per unit coordinate time (dt = E dtau)
  const double dth = (b.theta - a.theta) / (h * s.E), dph = (b.phi - a.phi) / (h * s.E);
  CHECK(a.beta[1] == doctest::Approx(r * dth).epsilon(1e-3));
  CHECK(a.beta[2] == doctest::Approx(r * std::sin(a.theta) * dph).epsilon(1e-3));
  CHECK(a.beta[0] == doctest::Approx((b.l - a.l) / (h * s.E)).epsilon(1e-3));
  CHECK(std::hypot(std::hypot(a.beta[0], a.beta[1]), a.beta[2]) == doctest::Approx(std::sqrt(1.0 - 1.0 / (s.E * s.E))).epsilon(1e-9));
}

TEST_CASE("whorbit: the orbit plane keeps the angular position on the unit sphere and starts where requested") {
  const auto pl = whorbit::plane_from(1.0, 0.3, 0.0);
  CHECK(dot(pl.e1, pl.e2) == doctest::Approx(0.0).epsilon(1e-12));
  CHECK(norm(pl.e2) == doctest::Approx(1.0).epsilon(1e-12));
  const auto p = ellis();
  whorbit::State s = whorbit::from_local(p, 4.0, 0.0, 0.2);
  const auto o = whorbit::pose(p, pl, s);
  CHECK(o.theta == doctest::Approx(1.0).epsilon(1e-12));
  CHECK(o.phi == doctest::Approx(0.3).epsilon(1e-12));
  CHECK(o.beta[2] == doctest::Approx(0.2).epsilon(1e-12));  // incl = 0: moves along e_phi
  CHECK(std::abs(o.beta[1]) < 1e-12);
}

namespace {
// walks a free-fall path and reports the smallest cosine between consecutive camera axes (1 = no jump), checking that the basis stays orthonormal
struct Walk { double min_right = 1, min_up = 1; };
Walk walk_camera(double beta_perp, double incl_deg) {
  wh::Params wp; wp.rho = 1.0; wp.a = 0.005; wp.M = 0.05 / 1.42953;  // --wormhole interstellar
  auto s = whorbit::from_local(wp, 12.0, -0.6, beta_perp);
  const auto pl = whorbit::plane_from(M_PI / 2, 0.0, incl_deg * M_PI / 180.0);
  Walk w;
  whorbit::CameraBasis prev{};
  for (int i = 0; i <= 600; ++i) {  // tau = 0 .. 30 in steps of 0.05
    if (i > 0) whorbit::advance(wp, s, 0.05);
    const auto b = whorbit::camera_basis(whorbit::pose(wp, pl, s), beta_perp < 0 ? -1.0 : 1.0);
    CHECK(norm(b.right) == doctest::Approx(1.0).epsilon(1e-12));
    CHECK(norm(b.up) == doctest::Approx(1.0).epsilon(1e-12));
    CHECK(std::abs(dot(b.right, b.fwd)) < 1e-12);
    CHECK(std::abs(dot(b.up, b.fwd)) < 1e-12);
    CHECK(std::abs(dot(b.up, b.right)) < 1e-12);
    CHECK(norm(cross(b.right, b.fwd) - b.up) < 1e-12);  // handedness
    if (i == 0) CHECK(b.right.z == doctest::Approx(-b.fwd.x * std::cos(incl_deg * M_PI / 180.0)).epsilon(1e-9));  // at the start: in the orbit plane, orthogonal to the velocity, towards e_phi
    else { w.min_right = std::min(w.min_right, dot(b.right, prev.right)); w.min_up = std::min(w.min_up, dot(b.up, prev.up)); }
    prev = b;
  }
  return w;
}
}  // namespace

TEST_CASE("wormhole orbit camera: no jump where the path turns back, for both senses and an inclined plane") {
  for (double bp : {0.056, -0.056, 0.2})
    for (double incl : {0.0, 40.0}) {
      INFO("beta_perp = " << bp << " incl = " << incl);
      const Walk w = walk_camera(bp, incl);
      CHECK(w.min_right > 0.95);  // the velocity itself turns by at most a few degrees per step; a 180 degree roll gives -1
      CHECK(w.min_up > 0.95);
    }
}

TEST_CASE("wormhole orbit camera: a path that crosses the throat keeps the previous orientation, and a radial one has a basis") {
  wh::Params wp; wp.rho = 1.0; wp.a = 0.005; wp.M = 0.05 / 1.42953;
  auto s = whorbit::from_local(wp, 12.0, -0.6, 0.04);
  const auto pl = whorbit::plane_from(M_PI / 2, 0.0, 0.0);
  for (int i = 0; i < 280; ++i) {
    whorbit::advance(wp, s, 0.1);
    const auto po = whorbit::pose(wp, pl, s);
    const auto b = whorbit::camera_basis(po, 1.0);
    const Vec3 f = b.fwd;
    Vec3 old_right = Vec3{0, 0, 1} - f.z * f;  // the rule used before 2026-11-28: e_phi projected on the plane orthogonal to the velocity
    CHECK(norm(b.right - normalize(old_right)) < 1e-9);
  }
  const auto radial = whorbit::camera_basis(whorbit::pose(wp, pl, whorbit::from_local(wp, 12.0, -0.6, 0.0)), 1.0);
  CHECK(norm(radial.right) == doctest::Approx(1.0).epsilon(1e-12));
  CHECK(std::abs(dot(radial.right, radial.fwd)) < 1e-12);
}

