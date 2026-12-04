#pragma once
// Interactive UI (v3.1): Dear ImGui panel to choose version/variant/options in real time. It only edits kcuda::Params and the camera; main.cpp's loop
// detects the change (vector `key`) and restarts the accumulation. Compiled only with BHS_IMGUI (code/third_party/imgui, tools/fetch_imgui.sh).
#include <bhs/orbit_preview.hpp>
#include <string>
#include <vector>

#include "render.hpp"

namespace kcuda = bhs::kcuda;  // the renderer types live in bhs::kcuda

struct GLFWwindow;

namespace ui {

// Epistemic status of each configuration (notes/physics/26-realistic-naked-eye-views.md)
enum class Badge { Observed, ModelDependent, Hypothetical, Aesthetic };
const char* badge_name(Badge b);

struct Camera { double theta_deg = 80, phi_deg = 0, dist = 40; };
struct Setup {  // everything a scenario fixes
  kcuda::Params p;
  Camera cam;
  std::string observer = "static";
  bool cinematic = false;
  std::string grmhd;  // .bgm file (GRMHD modes); empty = none
  bool wh_orbit = false; float wh_orbit_v[4] = {12.f, -0.6f, 0.04f, 0.f};  // wormhole: free-fall orbit l0, beta_l, beta_perp, plane inclination (deg)
};

struct Perf { double fps = 0, ms = 0; int samples = 0; int render_w = 0, render_h = 0, win_w = 0, win_h = 0; };

// requests the panel makes to the main loop (which is what applies cinematic, the observer and loads dumps)
struct Request {
  bool apply_setup = false; Setup setup;
  bool toggle_cinematic = false;
  bool load_dump = false; std::string dump_path;
  bool blend = false; int blend_idx = 0; double blend_tau = 0;  // time interpolation between snapshot blend_idx and blend_idx + 1 (the loop loads / swaps them)
  bool want_screenshot = false;
  bool toggle_flight = false;  // the user asked for the ship (flight mode) or to leave it
  bool toggle_free = false;    // the user asked for the free-fly camera (x, y, z, no gravity)
};

struct State {
  int scenario = -1;
  bool show = true;
  std::string dump_dir, status;
  int dump_idx = 0, dump_first = 0, dump_last = 0; bool playing = false; float play_rate = 8.f; double play_acc = 0;
  float free_speed = 5.f; bool free_scale = true;  // free fly: M per second (x distance / 10 M when free_scale)
  int map_view = 0; float map_zoom = 1.f; bool map_show = true;  // flight orbit map: 0 top view, 1 side view
  float assist_r = 12.f;  // target radius of the orbit-assist slider
  bool in_flight = false;  // set by the loop: flight mode shows the small flight panel instead of the full one
  bool dump_dir_ok = false; std::string dump_scanned;  // dump_scanned: the folder last scanned (the app sets dump_dir when a scenario loads a snapshot, so the panel must rescan)
  bool wh_travel = false; float wh_speed = 0.5f;  // wormhole: fly through the throat (wh_speed = beta, the velocity in c measured by the static frame; l decreases at 5 beta rho per second and the observer's aberration is applied; the loop restarts on the far side)
  bool wh_orbit_on = false; float wh_orbit_v[4] = {12.f, -0.6f, 0.04f, 0.f}; float wh_orbit_rate = 1.f; bool wh_orbit_reset = true; double wh_tau = 0.0;  // wormhole: free-fall geodesic (E, L conserved), the camera looks along its velocity; rate = proper time per real second
  bool dump_blend = true;  // while playing: interpolate in time between consecutive snapshots (smooth motion at any rate) instead of jumping
  bool orbit_play = false; float orbit_rate = 1.f;  // auto-orbit: the camera circles the hole at orbit_rate degrees per second (every variant)
  float debris_rate = 40.f;  // debris cloud: M of coordinate time per real second while the animation plays (an orbit at r = 10 lasts ~200 M)
  bool disk_play = true; float disk_rate = 1.f;  // turbulence / hot spot: advance the disk time (M of disk time per real second) to see the differential rotation
  int res_mode = 0; int res_custom_h = 540; bool res_smooth = true;  // render resolution (bhs::resolution::Mode): the image is traced at this size and scaled to the window; HUD and panel stay at window resolution
  bool pol_evpa = true; int evpa_gx = 0, evpa_gy = 0; std::vector<float> evpa_grid; kcuda::PolSummary pol_sum{};
  std::string sky2_note;  // non-empty: the 2nd sky (wormhole) could not be loaded
};

bool init(GLFWwindow* win);
void shutdown();
bool wants_mouse();
bool wants_keyboard();
void new_frame();
// draws the panel; edits p, cam, observer, cinematic in place; returns the requests
struct FlightMap {  // the orbit map of the flight panel: prediction with the thrusters off, and the path flown so far
  bhs::orbit::Preview pv; bool have = false; double E = 0, L = 0, Q = 0; int frame = 0;
  std::vector<bhs::orbit::Point> trail; double trail_clock = 0;
  void clear() { *this = FlightMap{}; }
};
struct FlightInfo {  // what the loop tells the flight panel
  const FlightMap* map = nullptr; double spin = 0, r_horizon = 2, r_photon = 3; bhs::orbit::Point ship{0, 0, 0};
  bool paused = false, hud = true, view_free = false, orbital_controls = true, assisting = false;
  int level = 3; double timescale = 5.0;
  double r = 0, speed = 0, v_radial = 0, v_circ = 0, r_isco = 0;
  const char* assist = "off";
};
struct FlightReq {
  bool leave = false, reset = false, face_hole = false, toggle_lock = false, toggle_pause = false, toggle_hud = false, toggle_orbital = false;
  bool circularize = false, go_to = false, cancel_assist = false; double go_to_r = 0;
  int level_delta = 0; double timescale_mul = 1.0;
};
struct FreeInfo { double q = 0, theta_deg = 0, phi_deg = 0, speed = 0; bool wormhole = false, at_limit = false, hud = true; };
struct FreeReq { bool leave = false, reset = false, face_hole = false, toggle_hud = false; double speed_mul = 1.0; };
FreeReq draw_free(State& st, double fps, const FreeInfo& fi);  // free-fly panel
FlightReq draw_flight(State& st, double fps, const FlightInfo& fi);  // flight mode panel: what the user asked for
Request draw(State& st, kcuda::Params& p, Camera& cam, std::string& observer, bool cinematic, const Perf& perf, double dt);
void render();
// the animations of the panel (disk time, debris cloud, GRMHD playback) for the modes that do not draw the full panel (free fly, flight): same rules as the full panel; returns the dump requests
Request animate(State& st, kcuda::Params& p, double dt);
// the HUD at window resolution (ImGui foreground): lines separated by \n, those starting with ! in red; top_right: the panel sits at the top left
void hud_overlay(const std::string& text, bool top_right);
// Live EVPA ticks drawn over the background viewport (before panel windows) using downsampled Stokes (I,Q,U,V).
void evpa_overlay(const std::vector<float>& grid, int gx, int gy, double i_max);
// applies a scenario (index into the list) on top of the current state (keeps size, sky, precision)
int scenario_count();
const char* scenario_title(int i);
Setup make_setup(int i, const kcuda::Params& current);
Badge classify(const kcuda::Params& p, bool cinematic, std::string& why);

}  // namespace ui
