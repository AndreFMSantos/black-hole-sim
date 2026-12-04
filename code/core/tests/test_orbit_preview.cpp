#include <doctest/doctest.h>

#include <bhs/debris.hpp>
#include <bhs/lorentz.hpp>
#include <bhs/orbit_preview.hpp>
#include <cmath>

using namespace bhs;

TEST_CASE("orbit preview: turning points of an equatorial orbit built from its apsides") {
  for (double a : {0.0, 0.9, -0.5}) {
    const double rp = 9.0, ra = 45.0;
    const auto ship = debris::at_apsides(a, rp, ra, 0.3);
    const auto pv = orbit::predict(ship);
    CHECK(pv.kind == orbit::Kind::Bound);
    CHECK(pv.r_peri == doctest::Approx(rp).epsilon(1e-6));
    CHECK(pv.r_apo == doctest::Approx(ra).epsilon(1e-6));
    CHECK(pv.ecc == doctest::Approx((ra - rp) / (ra + rp)).epsilon(1e-6));
  }
}

TEST_CASE("orbit preview: from mid-orbit the turning points are the same") {
  auto ship = debris::at_apsides(0.9, 9.0, 45.0, 0.0);
  ship.advance(40.0);  // somewhere between the apsides
  const auto pv = orbit::predict(ship);
  CHECK(pv.kind == orbit::Kind::Bound);
  CHECK(pv.r_peri == doctest::Approx(9.0).epsilon(1e-5));
  CHECK(pv.r_apo == doctest::Approx(45.0).epsilon(1e-5));
}

TEST_CASE("orbit preview: a circular orbit has r_peri = r_apo = r and zero eccentricity") {
  pilot::Pilot ship(0.9, 12.0, M_PI / 2, 0.0, {0, 0, lorentz::circular_beta(0.9, 12.0, M_PI / 2)});
  const auto pv = orbit::predict(ship);
  CHECK(pv.kind == orbit::Kind::Bound);
  CHECK(pv.r_peri == doctest::Approx(12.0).epsilon(1e-3));
  CHECK(pv.r_apo == doctest::Approx(12.0).epsilon(1e-3));
  CHECK(pv.ecc < 1e-3);
  for (const auto& pt : pv.path) CHECK(pt.r == doctest::Approx(12.0).epsilon(1e-4));
}

TEST_CASE("orbit preview: a radial infall from rest is a plunge, ending at the horizon") {
  pilot::Pilot ship(0.0, 20.0, M_PI / 2, 0.0, {-lorentz::infall_beta(20.0), 0, 0});
  const auto pv = orbit::predict(ship);
  CHECK(pv.kind == orbit::Kind::Plunge);
  CHECK(pv.r_peri == doctest::Approx(kerr::horizon(0.0)).epsilon(1e-9));
  CHECK(pv.path.back().r < 2.2);  // it gets to the horizon
  CHECK(pv.path.front().r == doctest::Approx(20.0).epsilon(1e-12));
}

TEST_CASE("orbit preview: an outgoing unbound ship escapes") {
  pilot::Pilot ship(0.0, 30.0, M_PI / 2, 0.0, {+0.35, 0, 0.3});  // 0.46 c: above the escape speed (~0.26 c at 30 M), with angular momentum: it has a periapsis behind it
  const auto pv = orbit::predict(ship);
  CHECK(pv.kind == orbit::Kind::Escape);
  CHECK(std::isinf(pv.r_apo));
  CHECK(pv.path.back().r > 60.0);
  // the same ship moving INWARD turns at the periapsis and then escapes
  pilot::Pilot inbound(0.0, 30.0, M_PI / 2, 0.0, {-0.35, 0, 0.3});
  const auto pi = orbit::predict(inbound);
  CHECK(pi.kind == orbit::Kind::Escape);
  CHECK(pi.r_peri > 3.0);
  CHECK(pi.r_peri < 30.0);
}

TEST_CASE("orbit preview: the predicted path stays between the turning points and starts at the ship") {
  const auto ship = debris::at_apsides(0.9, 10.0, 60.0, 1.0);
  const auto pv = orbit::predict(ship, 300);
  REQUIRE(pv.path.size() >= 100);
  CHECK(pv.path.front().r == doctest::Approx(60.0).epsilon(1e-12));
  CHECK(pv.path.front().phi == doctest::Approx(1.0).epsilon(1e-12));
  for (const auto& pt : pv.path) {
    CHECK(pt.r >= pv.r_peri * (1 - 1e-6));
    CHECK(pt.r <= pv.r_apo * (1 + 1e-6));
  }
  // one radial period is covered: the path reaches the periapsis
  double rmin = 1e9;
  for (const auto& pt : pv.path) rmin = std::min(rmin, pt.r);
  CHECK(rmin < 1.05 * pv.r_peri);
}

TEST_CASE("orbit preview: pseudo-Cartesian projection") {
  const orbit::Point p{10.0, M_PI / 3, 0.7};
  const auto c = orbit::cartesian(p);
  CHECK(c.x == doctest::Approx(10.0 * std::sin(M_PI / 3) * std::cos(0.7)));
  CHECK(c.y == doctest::Approx(10.0 * std::sin(M_PI / 3) * std::sin(0.7)));
  CHECK(c.z == doctest::Approx(10.0 * std::cos(M_PI / 3)));
}
