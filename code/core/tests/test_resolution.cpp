#include <doctest/doctest.h>

#include <bhs/resolution.hpp>

using namespace bhs::resolution;

TEST_CASE("resolution: native is the window, whatever its size or parity") {
  CHECK(render_size(Mode::Native, 3840, 2160) == std::pair<int, int>{3840, 2160});
  CHECK(render_size(Mode::Native, 1001, 777) == std::pair<int, int>{1001, 777});
}

TEST_CASE("resolution: 1080p and 720p keep the window aspect and never upscale") {
  CHECK(render_size(Mode::P1080, 3840, 2160) == std::pair<int, int>{1920, 1080});
  CHECK(render_size(Mode::P720, 3440, 1440) == std::pair<int, int>{1720, 720});    // ultrawide: 21.5:9 kept
  CHECK(render_size(Mode::P1080, 1280, 720) == std::pair<int, int>{1280, 720});    // window smaller than 1080p: unchanged
}

TEST_CASE("resolution: fractions of the window") {
  CHECK(render_size(Mode::Half, 2560, 1440) == std::pair<int, int>{1280, 720});
  CHECK(render_size(Mode::Quarter, 2560, 1440) == std::pair<int, int>{640, 360});
}

TEST_CASE("resolution: custom height, clamped to [16, window]; sides even") {
  CHECK(render_size(Mode::Custom, 1920, 1080, 540) == std::pair<int, int>{960, 540});
  CHECK(render_size(Mode::Custom, 1920, 1080, 5000) == std::pair<int, int>{1920, 1080});
  const auto s = render_size(Mode::Custom, 1920, 1080, 1);
  CHECK(s.second == 16);
  CHECK(s.first % 2 == 0);
  const auto o = render_size(Mode::Custom, 1333, 777, 301);
  CHECK(o.first % 2 == 0); CHECK(o.second % 2 == 0);
  CHECK(double(o.first) / o.second == doctest::Approx(1333.0 / 777.0).epsilon(0.02));
}

TEST_CASE("resolution: a tiny or zero window does not break") {
  CHECK(render_size(Mode::Quarter, 0, 0).first >= 1);
  const auto s = render_size(Mode::P720, 8, 8);
  CHECK(s.first >= 1); CHECK(s.second >= 1);
}

TEST_CASE("resolution: the size is independent of anything but the window (a 4K and a 1080p window give the same 1080p render)") {
  CHECK(render_size(Mode::P1080, 3840, 2160) == render_size(Mode::P1080, 1920, 1080));
}
