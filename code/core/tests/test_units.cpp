#include <doctest/doctest.h>

#include <bhs/units.hpp>
#include <cmath>

using namespace bhs;

TEST_CASE("units: Sgr A* scale (reference values computed with a script)") {
  const auto s = units::sgr_a_star();
  CHECK(s.t_g() == doctest::Approx(21.1648346).epsilon(1e-7));
  CHECK(s.r_g_km() == doctest::Approx(6345057.79).epsilon(1e-7));
}

TEST_CASE("units: Schwarzschild circular orbit at r = 10 M: period 2 pi 10^1.5 M = 70.1 min, clock sqrt(1 - 3/r)") {
  const auto o = units::circular(0.0, 10.0);
  CHECK(o.period == doctest::Approx(198.691765).epsilon(1e-7));
  CHECK(o.dtau_dt == doctest::Approx(std::sqrt(0.7)).epsilon(1e-12));
  CHECK(o.period * units::sgr_a_star().t_g() == doctest::Approx(4205.2783).epsilon(1e-6));
}

TEST_CASE("units: Kerr prograde u^t (a = 0.9, r = 6) and the Kerr formula reduces to Schwarzschild at a = 0") {
  CHECK(units::circular(0.9, 6.0).u_t == doctest::Approx(1.34509112).epsilon(1e-7));
  CHECK(units::circular(0.0, 6.0).u_t == doctest::Approx(1.0 / std::sqrt(0.5)).epsilon(1e-12));
  CHECK(units::circular(0.9, 6.0).omega == doctest::Approx(1.0 / (std::pow(6.0, 1.5) + 0.9)).epsilon(1e-12).scale(0));
}

TEST_CASE("units: the descent is monotonic, ends at the ISCO and the clocks accumulate") {
  const double a = 0.9, isco = kerr::isco(a);
  const auto d = units::descent(a, 500.0, isco, 40);
  REQUIRE(d.size() == 40);
  CHECK(d.front().r == doctest::Approx(500.0));
  CHECK(d.back().r == doctest::Approx(isco).epsilon(1e-9));
  for (size_t i = 1; i < d.size(); ++i) {
    CHECK(d[i].r < d[i - 1].r);
    CHECK(d[i].t_coord > d[i - 1].t_coord);
    CHECK(d[i].tau < d[i].t_coord);          // the ship clock runs slow
    CHECK(d[i].tau > d[i - 1].tau);
  }
}

TEST_CASE("units: HUD strings") {
  CHECK(units::hud_line(units::sgr_a_star(), 0.0, 10.0) == "r = 10.0 M = 63.45 million km | orbit 70.1 min | clock 0.837x");
  CHECK(units::human_time(30.0) == "30.0 s");
  CHECK(units::human_time(0.0074) == "7.4 ms");
  CHECK(units::human_time(4.92e-5) == "49.2 us");
  CHECK(units::human_time(5000.0) == "83.3 min");
  CHECK(units::human_time(36000.0) == "10.0 h");
  CHECK(units::human_length(1e6) == "1000000 km");
}
