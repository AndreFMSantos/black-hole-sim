#include <doctest/doctest.h>

#include <bhs/freefly.hpp>
#include <cmath>

using namespace bhs;

namespace {
bool near(Vec3 a, Vec3 b, double e = 1e-9) { return std::abs(a.x - b.x) < e && std::abs(a.y - b.y) < e && std::abs(a.z - b.z) < e; }
}

TEST_CASE("freefly: starts looking at the hole with the flight-mode convention (fwd = -e_r, right = e_phi, up = -e_theta)") {
  freefly::FreeFly f(false, 12.0, 80.0 * M_PI / 180.0, 0.4);
  const auto lb = f.local_basis();
  CHECK(near(lb.fwd, {-1, 0, 0}));
  CHECK(near(lb.right, {0, 0, 1}));
  CHECK(near(lb.up, {0, -1, 0}));
  CHECK(f.q() == doctest::Approx(12.0));
  CHECK(f.theta() == doctest::Approx(80.0 * M_PI / 180.0));
  CHECK(f.phi() == doctest::Approx(0.4));
}

TEST_CASE("freefly: translation is along the camera axes at the requested speed, no physics") {
  freefly::FreeFly f(false, 10.0, M_PI / 2, 0.0);  // at (10, 0, 0) looking along -x
  f.speed = 4.0; f.scale_with_distance = false;
  f.step(0.5, {1.0, 0.0, 0.0});  // forward: toward the hole
  CHECK(f.q() == doctest::Approx(8.0));
  f.step(1.0, {0.0, 1.0, 0.0});  // right = e_phi = +y at (10,0,0)
  CHECK(near(f.X, {8.0, 4.0, 0.0}));
  f.step(0.25, {0.0, 0.0, 1.0});  // up = -e_theta = +z
  CHECK(near(f.X, {8.0, 4.0, 1.0}));
}

TEST_CASE("freefly: the camera keeps its direction in space, so the local components turn with the position") {
  freefly::FreeFly f(false, 10.0, M_PI / 2, 0.0);
  f.speed = 1.0; f.scale_with_distance = false;
  f.step(10.0, {0.0, 1.0, 0.0});  // to (10, 10, 0): 45 degrees round, looking still along -x
  const double al = std::atan2(10.0, 10.0);
  const auto lb = f.local_basis();
  CHECK(lb.fwd.x == doctest::Approx(-std::cos(al)));  // fwd . e_r
  CHECK(lb.fwd.z == doctest::Approx(std::sin(al)));   // fwd . e_phi (e_phi = (-sin, cos, 0))
  CHECK(f.phi() == doctest::Approx(al));
}

TEST_CASE("freefly: look keeps the basis orthonormal, with up = right x fwd") {
  freefly::FreeFly f(false, 10.0, 1.0, 0.3);
  for (int i = 0; i < 500; ++i) f.look(0.013, -0.007, 0.011);
  const auto& b = f.basis;
  CHECK(norm(b.fwd) == doctest::Approx(1.0).epsilon(1e-9));
  CHECK(norm(b.right) == doctest::Approx(1.0).epsilon(1e-9));
  CHECK(norm(b.up) == doctest::Approx(1.0).epsilon(1e-9));
  CHECK(std::abs(dot(b.fwd, b.right)) < 1e-9);
  CHECK(std::abs(dot(b.fwd, b.up)) < 1e-9);
  CHECK(near(b.up, cross(b.right, b.fwd), 1e-9));
}

TEST_CASE("freefly: face_hole points at the centre") {
  freefly::FreeFly f(false, 10.0, 1.0, 0.3);
  f.step(3.0, {0.3, 1.0, -0.4}); f.look(0.5, 0.3, 0.2);
  f.face_hole();
  CHECK(near(f.basis.fwd, -1.0 * f.n(), 1e-9));
  CHECK(near(f.basis.up, cross(f.basis.right, f.basis.fwd), 1e-9));
}

TEST_CASE("freefly: through the wormhole throat the side flips, l changes sign and the angular position stays") {
  freefly::FreeFly f(true, 5.0, M_PI / 2, 0.0);  // l = +5 on the +x axis
  f.speed = 1.0; f.scale_with_distance = false;
  const Vec3 n0 = f.n();
  f.step(8.0, {1.0, 0.0, 0.0});                // forward through the origin to X = (-3, 0, 0)
  CHECK(f.side == -1);
  CHECK(f.q() == doctest::Approx(-3.0));        // l = -3
  CHECK(near(f.n(), n0, 1e-9));                 // same direction: the radial line continues on the other side
  f.step(4.0, {-1.0, 0.0, 0.0});               // and back
  CHECK(f.side == 1);
  CHECK(f.q() == doctest::Approx(1.0));
}

TEST_CASE("freefly: set_radius puts the camera at that distance along the same direction (horizon clamp)") {
  freefly::FreeFly f(false, 10.0, 1.2, 0.7);
  const Vec3 n0 = f.n();
  f.set_q(1.9);
  CHECK(f.q() == doctest::Approx(1.9));
  CHECK(near(f.n(), n0, 1e-12));
}

TEST_CASE("freefly: a wormhole path that is NOT aimed at the centre still crosses the throat (the old pseudo-Cartesian rule reflected it)") {
  freefly::FreeFly f(true, 8.0, M_PI / 2, 0.0);   // l = +8
  f.speed = 1.0; f.scale_with_distance = false;
  f.look(0.35, 0.0, 0.0);                          // yaw 20 degrees away from the hole: still moving towards decreasing l
  const double ca = -dot(f.basis.fwd, f.n());     // = cos(angle to the throat direction) > 0
  REQUIRE(ca > 0.9);
  double lprev = f.q(); bool crossed = false;
  for (int i = 0; i < 2000; ++i) {
    f.step(0.01, {1.0, 0.0, 0.0});
    CHECK(f.q() < lprev + 1e-12);                 // l decreases monotonically: no bounce
    if (std::abs(f.q() - lprev + 0.01 * ca) > 1e-9) FAIL("l must change by speed * dt * cos(angle) at every step");
    lprev = f.q();
    if (f.q() < 0.0) crossed = true;
  }
  CHECK(crossed);
  CHECK(f.side == -1);
  CHECK(f.q() == doctest::Approx(8.0 - 20.0 * ca).epsilon(1e-9));
}

TEST_CASE("freefly: in the wormhole the camera basis is carried along: the radial components (towards the throat) do not change while moving sideways") {
  freefly::FreeFly f(true, 6.0, 1.1, 0.4);
  f.speed = 1.0; f.scale_with_distance = false;
  f.look(0.3, 0.2, 0.1);
  const auto b0 = f.local_basis();
  for (int i = 0; i < 300; ++i) f.step(0.01, {0.0, 1.0, 0.5});   // sideways moves turn n: the angular position changes ...
  const auto b1 = f.local_basis();
  CHECK(std::abs(f.phi() - 0.4) + std::abs(f.theta() - 1.1) > 0.05);
  CHECK(b1.fwd.x == doctest::Approx(b0.fwd.x).epsilon(1e-9));    // ... and the angle to the throat direction stays (the e_theta, e_phi components turn with the coordinate frame)
  CHECK(b1.right.x == doctest::Approx(b0.right.x).epsilon(1e-9));
  CHECK(b1.up.x == doctest::Approx(b0.up.x).epsilon(1e-9));
  CHECK(norm(f.n()) == doctest::Approx(1.0).epsilon(1e-12));
  CHECK(std::abs(dot(f.basis.fwd, f.basis.right)) < 1e-9);
  CHECK(norm(f.basis.fwd) == doctest::Approx(1.0).epsilon(1e-9));
}

TEST_CASE("freefly: face_hole on the far side of the wormhole looks towards the throat (increasing l)") {
  freefly::FreeFly f(true, -5.0, 1.0, 0.3);
  const auto lb = f.local_basis();
  CHECK(lb.fwd.x == doctest::Approx(1.0));
  f.step(1.0, {1.0, 0.0, 0.0});
  CHECK(f.q() > -5.0);
}
