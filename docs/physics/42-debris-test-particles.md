---
title: Debris as test particles on Kerr geodesics (level A)
created: 2026-11-19
tags: [black-hole-sim, physics, debris, v4]
---

# Debris: a cloud of test particles on Kerr geodesics (level A)

Plan and motivation: plan-realistic-disk-and-render-resolution. Gas is not simulated: this is the honest cheap version of "what orbits the hole".

## What it is
- **Particles:** `core/include/bhs/debris.hpp`. Each particle is a `pilot::Pilot` (the exact Kerr timelike-geodesic integrator of the flight mode, thrust never applied): E, L, Q conserved, periapsis advance and Lense–Thirring precession included. No pressure, no collisions: where gas would shock, particles pass through each other.
- **Initial conditions:** equatorial orbit from its apsides `(rp, ra)` (closed form for a = 0, Newton for Kerr; prograde or retrograde), `ring` (near-circular orbits between r_in and r_out, latitude and speed scatter), `stream` (common periapsis, spread of apoapsides = the energy spread of a disrupted star), `cluster` (isotropic positions, bound eccentric orbits in every plane, speed 0.75–1 of the circular one, velocity at least 85 % tangential). Rings and streams can be retrograde.
- **Time:** `advance_to_time` brings every particle to the same coordinate time t (secant on dτ), threaded and deterministic.
- **Grid:** cloud-in-cell deposition in (ln r, μ = cos θ, φ), 128×64×256, of the number density and the number-weighted covariant 4-velocity (u_t, u_r, u_θ, u_φ).
- **Render (v4_0, `--disk-model debris`, model 6):** the grid goes to the GPU as two float4 3D textures (hardware trilinear, periodic φ). Optically thin, `I = ∫ g³ j ds`, `j = gain × number density` (per proper volume r³ dln r dμ dφ), gas-frame photon energy `E = −g^{μν} k_μ u_ν` with the BL inverse metric (the particles are BL geodesics; the photon uses the same k as the GRMHD path). False colour of log10 I in `--sph-range`. Step cap ds ≈ r/100 (thinner than a grid cell of the ring).
- **CLI:** `--disk-model debris --debris ring|stream|cluster --debris-grid nr,nth,nph --debris-n N --debris-time T --debris-r rin,rout --debris-incl deg --debris-speed s --debris-stream rp,ra0,ra1 --debris-retro --debris-gain G --debris-seed S`.

## Checks (all automated)
| Check | Result |
|---|---|
| R(rp) = R(ra) = 0 for the constants from apsides (Schwarzschild, Kerr a = ±0.9, 0.5) | relative 1e-12 |
| Schwarzschild periapsis advance per orbit vs 6π/p (p = 91, e = 0.3) | 5.3 % above 6π/p: the weak-field formula is not accurate to 3 % here. Against the exact (Darwin) integral, 0.2180 rad: within 0.1 % (corrected 2026-11-27) |
| `advance_all` threaded vs serial | bit-identical |
| `advance_to_time(500)` | all particles at t = 500 within 1e-3; circular Schwarzschild φ = t r^−3/2 to 1e-6 |
| CIC deposition | number conserved to 1e-6; mean r and μ exact within 2e-3 |
| Mean covariant velocity of a circular ring | u_t = −E and u_φ = L of that orbit within 5e-3 |
| Doppler side (ctest `v4_0_debris_render`) | prograde ring asymmetry +0.127, retrograde −0.117, thin Novikov–Thorne disk +0.991: same side, and the retrograde ring flips it |
| Ring is stationary | flux at t = 700 M / flux at t = 0 = 0.9747 (inclined, speed-scattered orbits spread a little) |
| Stream evolves | flux 5.3 at t = 0 → 1771 at t = 4000 M, image L1 difference 1.0 |

## In the app (v4_0 UI)
Disk type "Debris (test particles)" and three scenarios under "v4.0 views" (ring, tidal stream falling in, star cluster). Panel: cloud kind, number of particles, radii or periapsis/apoapsis range, thickness and speed scatter, retrograde, new random cloud, time slider with play (M per second), brightness gain and false-colour range. The loop (`DebrisSim` in main.cpp) rebuilds the cloud when its specification changes, advances it to the displayed time, bins it and uploads the grid (UI grids are 96×48×192; offline `--debris-grid 192,64,512`, ~35 ms to bin and upload 40 000 particles). A 1080p stream frame takes ~2 s in a fresh process.

## Cluster loss cone
Of 2000 cluster particles 1934 are binned at t = 0, 1629 at t = 1500 M and 1640 at t = 5000 M: about 15 % plunge (nearly radial orbits, and retrograde ones whose periapsis is inside the retrograde ISCO, 9 M), and then the count is stable. That is physics (the loss cone), not a bug.

## Limits (declared)
- Aesthetic gas: no pressure, no collisions, no radiative physics; brightness = gain × number density. Not an emission model of real debris.
- Velocity of a cell = mean of its particles (so a cell crossed by streams with different velocities gets the mean, not each stream's own Doppler factor). Fine for rings and one stream; wrong for crossings.
- The grid is uniform in φ: stair steps at large r (1.4° is 5 M at r = 200 with 256 cells); offline use `--debris-grid 192,64,512`. The cluster grid drops the last 3 % of cos θ at each pole (the axis is a coordinate singularity), which leaves faint vertical streaks near the axis.
- A star cluster is a haze of grid-sized blobs, not individual stars (a point needs sub-cell resolution).
- Rings use the circular-orbit speed at the particle's own latitude, an approximation off the equator (small radial oscillation).

Images: `assets/v4-debris-ring.jpg` (ring r 8–20, a = 0.9375, i = 60°), `assets/v4-debris-stream.jpg` (a = 0.9, stream rp = 10, ra 60–200, t = 0, 600, 1500, 4000 M).
