# Observers, flight and test particles

## In plain language

What a camera sees depends on where it is **and how it moves**. At each point there is a reference observer (the ZAMO). Any other camera moves relative to it, and ordinary special relativity converts between the two: directions bunch up toward the direction of motion (aberration) and light from ahead is blueshifted (Doppler).

## Local Lorentz transformation

`β` is the camera velocity in the ZAMO frame, `γ = 1/sqrt(1 − β²)`. A photon with unit direction `n'` and unit energy for the camera has, for the ZAMO,

```
E_z = γ (1 + β·n')
p_z = n' + [ (γ − 1)(β·n')/β² + γ ] β
n = p_z/|p_z|          dop = E'/E_z = 1/E_z
```

`n` goes into the ray tracer; `dop` multiplies the redshift of gas (except where [a switch or metric changes `g`](09-radiative-transfer-and-grmhd.md#switches-that-change-g)). **The sky is aberrated but not Doppler shifted or brightened.** A fast camera therefore sees a physically incomplete background: the geometry is right, the star colours and brightness are not.

## The preset observers

| `--observer` | Velocity relative to the ZAMO | Meaning |
|---|---|---|
| `static` (default) | 0 | **the ZAMO itself**; see [the naming warning](01-conventions-and-units.md#camera) |
| `orbit` | along `e_φ`: `ϖ (Ω − ω)/α`, with `Ω = 1/(r^{3/2} + a)` | the prograde equatorial circular geodesic. Off the equator it applies the same formula at that `θ`, which is then not a geodesic |
| `infall` | along `−e_r`: `sqrt(1 − Δ Σ/A)` | radial fall from rest at infinity (`E = 1`, `L = 0`, `Q = 0`); equals `sqrt(2/r)` at `a = 0` |
| `--beta br,bθ,bφ` | given | arbitrary, not necessarily a free motion |

These apply to Kerr. The image is instantaneous: choosing `infall` does not move the camera. With charge or `Λ` the command line accepts only the `static` observer (`--beta` is refused too), and the UI hides the observer menu. For `orbit`, the app keeps the camera outside the prograde photon orbit. Between that orbit and the ISCO, circular geodesics exist but are unstable.

One inconsistency in the code: the **flight mode** started with `--start infall` ([`flight.hpp`](../../code/apps/v4_0-metric-api/flight.hpp)) and offline routes with ship mode `infall` ([`route.hpp`](../../code/core/include/bhs/route.hpp)) still use the Schwarzschild value `sqrt(2/r)`, which for `a ≠ 0` is only approximate. The `--observer infall` camera uses the exact Kerr value. [Note 07c](../physics/07c-moving-observer.md) predates the exact version.

## The ship

[`pilot.hpp`](../../code/core/include/bhs/pilot.hpp) integrates a massive particle in Kerr with energy `E` and angular momentum `L` per unit rest mass and Carter constant `Q`, in Mino time:

```
(dr/dλ)² = [E (r² + a²) − aL]² − Δ [r² + (L − aE)² + Q]
(dμ/dλ)² = (1 − μ²) Q − a² (1 − E²) μ² (1 − μ²) − L² μ²
dφ/dλ = −aE + L/(1 − μ²) + a [E (r² + a²) − aL]/Δ
dτ/dλ = Σ                       (τ = the ship's own clock)
dt/dλ = −a (aE(1 − μ²) − L) + (r² + a²)[E (r² + a²) − aL]/Δ
```

**Thrust** is applied as short impulses: in the ship's rest frame the four-velocity `(1, 0)` becomes `(sqrt(1 + δ²), δ)` with `δ = acceleration × Δτ`; it is transformed back and `E, L, Q` are recomputed. Many small impulses approximate a constant proper acceleration.

The autopilot is a **game aid**: its transfer-orbit speed is the Newtonian Hohmann formula, steered by thrust until a speed or radius is reached. It does not solve for a relativistic transfer.

**Orientation is not physical.** The ship's axes are those of the local frame. In the interactive ship the view is by default locked to the local axes, so it turns as the position changes. It can be unlocked (key `L`); the camera then keeps its direction in a flat-space sense. Neither is Fermi-Walker (gyroscope) transport, so gyroscopic effects such as geodetic precession are not shown.

The orbit map predicts the unpowered path by integrating a copy of the ship and finding radial turning points. The ship stops at `r+ + 10⁻³`.

### Free fly

"Free fly" is not flight physics: it translates the camera through coordinates, with no gravity, stopping at the allowed radius limits. The observer at each position is the ZAMO. In the wormhole it moves in `(l, direction)` and can cross the throat.

## Routes and true-scale labels

Offline videos follow a JSON route combining ship motion, view direction and disk time ([note 10](../physics/10-offline-routes.md)). Routes with waypoints are not free motion: either a controller thrusts the ship along them, or (`camera_path`) a static-observer camera is simply placed on the path, with no dynamics. [`units.hpp`](../../code/core/include/bhs/units.hpp) converts to real units; for a circular orbit it gives `dτ/dt = sqrt(1 − 3/r + 2a r^{−3/2}) / (1 + a r^{−3/2})`, the rate of the orbiting clock relative to a distant one.

## Test particles (debris)

By default each debris particle is a pilot without thrust, so it follows a Kerr geodesic, integrated numerically; the optional OptiX path with GPU orbits integrates the same equations with a GPU copy of the integrator ([`optix_debris_rt.cuh`](../../code/apps/v4_0-metric-api/optix_debris_rt.cuh)). The orbits show periapsis advance and, when tilted, [nodal precession](04-frame-dragging-and-precession.md) (the generated tidal stream is equatorial). Initial conditions: a ring, a "tidal stream" (a shared closest approach and a spread of farthest points) or a cluster. They do not attract each other, collide or exert pressure, and crossing streams pass through one another. A real disrupted star would form shocks there. See [the disk models](08-disk-models.md#debris-test-particles) for how they are drawn.

## In this project

- [`lorentz.hpp`](../../code/core/include/bhs/lorentz.hpp), [`pilot.hpp`](../../code/core/include/bhs/pilot.hpp), [`camera.hpp`](../../code/core/include/bhs/camera.hpp), [`freefly.hpp`](../../code/core/include/bhs/freefly.hpp), [`orbit_preview.hpp`](../../code/core/include/bhs/orbit_preview.hpp), [`route.hpp`](../../code/core/include/bhs/route.hpp), [`debris.hpp`](../../code/core/include/bhs/debris.hpp); [`flight.hpp`](../../code/apps/v4_0-metric-api/flight.hpp)
- Tests: [`test_boost.cpp`](../../code/core/tests/test_boost.cpp), [`test_pilot.cpp`](../../code/core/tests/test_pilot.cpp), [`test_freefly.cpp`](../../code/core/tests/test_freefly.cpp), [`test_orbit_preview.cpp`](../../code/core/tests/test_orbit_preview.cpp), [`test_route.cpp`](../../code/core/tests/test_route.cpp), [`test_debris.cpp`](../../code/core/tests/test_debris.cpp)
- Notes: [07c](../physics/07c-moving-observer.md), [08a](../physics/08a-pilot.md), [08b](../physics/08b-flight.md), [10](../physics/10-offline-routes.md), [42](../physics/42-debris-test-particles.md)

## References

- James et al. 2015, CQG, appendix (camera frames, aberration, blueshift formula A.16). **[read]**: [note](../literature/james-2015-dngr-cqg.md). Its "static observer" is not this app's "static". A quantitative comparison with the velocities of its Fig. 12 is **not** in the test suite (see [Verification](12-verification.md#what-the-literature-tests-do-and-do-not-check)). Two comparisons were made for these pages with separate computations, not with renders. At `a = 0.999`, `r = 2.6`, the velocity formula of `orbit` puts the ZAMO at −0.546 c relative to the circular orbit, and relativistic velocity subtraction puts the observer at rest in Boyer-Lindquist coordinates at −0.813 c: both match the figure's text. Eq. A.16 for the observed frequency of the distant sky is algebraically the factor `dop (1 − ω L)/α` built from the formulas above (the renderer does not apply it to the sky image).

## Limits / open questions

- No Doppler or brightness change of the sky; no gyroscopic camera frame; no travel inside the horizon.
