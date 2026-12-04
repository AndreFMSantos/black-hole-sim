#pragma once
// Render resolution decoupled from the window (interactive app): the image is traced at a chosen size with the window's aspect ratio
// and scaled to the window; the panel and the HUD are drawn at window resolution on top.
#include <algorithm>
#include <cmath>
#include <utility>

namespace bhs::resolution {

enum class Mode { Native = 0, P1080 = 1, P720 = 2, Half = 3, Quarter = 4, Custom = 5 };
inline constexpr int kModes = 6;
inline const char* name(Mode m) {
  switch (m) {
    case Mode::Native: return "Native (window size)";
    case Mode::P1080: return "1080p";
    case Mode::P720: return "720p";
    case Mode::Half: return "0.5x";
    case Mode::Quarter: return "0.25x";
    case Mode::Custom: return "Custom height";
  }
  return "?";
}

// Render size for a window of win_w x win_h pixels. The aspect ratio is the window's (no letterbox); the height is the mode's
// (custom_h for Custom), never above the window's (no upscaling of the work), at least 16 px, both sides rounded to even.
inline std::pair<int, int> render_size(Mode m, int win_w, int win_h, int custom_h = 540) {
  win_w = std::max(1, win_w); win_h = std::max(1, win_h);
  double h = win_h;
  switch (m) {
    case Mode::Native: break;
    case Mode::P1080: h = 1080; break;
    case Mode::P720: h = 720; break;
    case Mode::Half: h = 0.5 * win_h; break;
    case Mode::Quarter: h = 0.25 * win_h; break;
    case Mode::Custom: h = custom_h; break;
  }
  h = std::min<double>(h, win_h);
  h = std::max(h, std::min<double>(16.0, win_h));
  const double w = h * double(win_w) / double(win_h);
  auto even = [](double v, int cap) { int i = std::max(2, 2 * int(std::lround(v / 2.0))); return std::min(i, std::max(1, cap)); };
  if (m == Mode::Native) return {win_w, win_h};
  return {even(w, win_w), even(h, win_h)};
}

}  // namespace bhs::resolution
