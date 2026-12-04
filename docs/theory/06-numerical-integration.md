# Numerical integration

## In plain language

The ray equations are solved in small steps. A step that is too long gives a wrong path; too short wastes time, and with millions of rays that matters. *Adaptive* methods estimate the error of each step and adjust its length. The tolerance is a per-step target, not a guarantee about the final error, so accuracy is measured against independent references.

## From Euler to adaptive Runge-Kutta

The first version uses a Newtonian orbit to compare methods ([`integrators.hpp`](../../code/core/include/bhs/integrators.hpp)):

| Method | Order | Property seen on a circular orbit ([note 01](../physics/01-newton-euler.md)) |
|---|---|---|
| explicit Euler | 1 | energy grows, the orbit spirals out |
| velocity Verlet | 2 | symplectic and time-reversible; energy error oscillates without drift |
| RK4 | 4 | far smaller error, slow drift over long times |

Light then needs different tools: fixed-step RK4 in `φ` for Schwarzschild, and adaptive methods for Kerr.

## What the current app uses

| Case | Method |
|---|---|
| Kerr-family thin disk or sky, `double` | **DOP853** (order 8) by default, run at a tenth of the requested tolerance; `--integrator dp45` selects the other |
| `float`, `mixed`, `df64`, `df64-mixed`, and all volume models | **Dormand-Prince 5(4)** |
| CPU library `kerr::trace`, pilot | Dormand-Prince 5(4) |
| wormhole | RK4 with step proportional to the local scale |

The defaults are tolerance `1e-8` in double; the UI uses `2e-5` in float. DOP853 runs at `tol/10` because tolerances of different methods are not comparable; [note 33](../physics/33-dop853.md) records the calibration. The split-phase "wavefront" kernel option uses DP45 ([note 44](../physics/44-rtx5080-audit-and-phase2.md)).

The GPU state is `(r, dr/dτ, μ, dμ/dτ, φ, σ)` with `σ = 1 − μ²`. Light travel time is accumulated separately, in volume mode with slow light.

## Keeping the invariants

The second-order equations are smooth, but nothing forces the numerical solution to satisfy `(dr/dτ)² = R(r)`. At large `r`, where `R ~ r⁴`, accumulated absolute error can ruin the small values needed near the hole ([note 06](../physics/06-kerr-cpu.md)). So after a step the velocity is *reprojected* to `±sqrt(R)` (likewise for `μ`).

Near a turning point that correction is itself ill-conditioned: a tiny error in `r` becomes a large relative error in velocity. The **GPU** tracer therefore reprojects only when

```
y'² ≥ 200 |dy''| (atol + rtol |y|)         (dy'' = the derivative of y' at the end of the step)
```

keeping a forced angular reprojection near the poles (`σ < 0.1`). The **CPU** `kerr::trace`, the pilot and the angular part of the escape tail still reproject at every step. The two are therefore not the same algorithm at turning points.

## The axis

`φ` changes very rapidly when a ray passes close to the spin axis: the `L/σ` term is a narrow spike, and an error estimate sampled at a few points can miss it entirely. Measures in the code:

- a step limit `0.5 sqrt(σ/|σ''|)` when `σ < 0.2` (CPU and GPU);
- on the GPU, `σ` is an extra state variable with its own relative error control (5 %), because `1 − μ²` loses its digits in float;
- in the CPU tracer, for `|μ| > 0.6` the variable becomes `χ = 1 − |μ|` (back to `μ` below 0.55; `Options::polar_chi`, on by default), which preserves precision near a pole;
- the floor `|L| ≥ 10⁻⁴`.

The first addendum of [note 38](../physics/38-analytic-kerr-geodesics.md) describes the failure without the `χ` variable and lists that fix as not yet done. The whole note predates it; the code comment in `kerr.hpp` records the improved errors.

## Step control

The usual controller multiplies the step by `0.9 err^{−1/5}` (DP45, limits 0.2 to 5) or `0.9 err^{−1/8}` (DOP853, limits 1/3 to 6). On the way out, `r(τ)` blows up at a finite Mino time, so the acceptable step shrinks like `1/r` and the plain controller lags behind. The GPU tracer also multiplies by `min(1, r_previous/r)` after an accepted outgoing step (DP45: only for tolerances of `1e-6` or looser; DOP853: always). The CPU `kerr::trace` does not. [Note 32](../physics/32-step-control.md) records the drop in rejected float steps from 34.1 % to 3.27 % on its test scene.

In the GPU tracer, a step whose error is NaN or infinite is rejected. When a ray collects more than 40 such rejections, it is ended as captured.

## Volume models

When the ray passes through gas, steps are also capped so as not to jump over the emitting region (based on the distance to the layer or cone surface, and a model-specific path length). Each accepted step that comes near the emitter is sampled `--vol-sub` times (default 4) on a cubic Hermite interpolant.

## The analytic escape tail

An outgoing photon outside the photon region has no further radial turning point, so what remains is known from integrals ([note 30](../physics/30-analytic-escape-tail.md)). With `u = 1/r` and `K = (L − a)² + Q`:

```
P(u) = R u⁴ = (1 + (a² − aL) u²)² − K u² (1 − 2u + (a² + Q²_charge) u²)
remaining Mino time  = ∫₀^{u_t} du / sqrt(P)
radial part of Δφ    = −∫₀^{u_t} a (2 − (Q²_charge + aL) u) u / (1 − 2u + (a² + Q²_charge) u²) du / sqrt(P)
```

Both are evaluated with 8-point Gauss-Legendre quadrature. The polar motion is then integrated numerically over that Mino time. This is in the GPU tracer, for Kerr and Kerr-Newman only; `--rtail 0` turns it off. The tail starts at `--rtail` (default 1000), raised to ten times the extent of the emitter (40 × the torus `r_max`), so no emission is skipped.

## Precision

| `--prec` | State | Derivatives |
|---|---|---|
| `double` | FP64 | FP64 |
| `float` | FP32 | FP32 |
| `mixed` | FP64 | FP32 |
| `df64` | pairs of FP32 | pairs of FP32 |
| `df64-mixed` | pairs of FP32 | FP32 |

Initial constants are computed in double on the GPU path. "float" kernels still execute some FP64 instructions ([note 36](../physics/36-ncu-first-profile.md) measured this and records later changes that reduced, but did not remove, them). The emulated formats have fewer digits than hardware double.

Measured on a 128 × 72 grid for Kerr `a = 0.9`, sky direction error in radians against DOP853 at `1e-13` (copied from [note 33](../physics/33-dop853.md); self-consistency between integrators, not the analytic oracle):

| Path | max | 99th percentile | median |
|---|---|---|---|
| double DOP853 | 9.8e-10 | 5.7e-10 | 2.2e-10 |
| float | 1.2e-4 | 1.7e-5 | 5.7e-6 |

Comparisons against the analytic oracle are in [Verification](12-verification.md).

## In this project

- [`kerr.hpp`](../../code/core/include/bhs/kerr.hpp), [`kerr_cuda.cuh`](../../code/apps/v4_0-metric-api/kerr_cuda.cuh), [`dop853_coeffs.cuh`](../../code/apps/v4_0-metric-api/dop853_coeffs.cuh) (generated by [`gen_dop853.py`](../../code/tools/gen_dop853.py)), [`df64_cuda.cuh`](../../code/apps/v4_0-metric-api/df64_cuda.cuh), [`wavefront.cuh`](../../code/apps/v4_0-metric-api/wavefront.cuh)
- Tests: [`test_integrators.cpp`](../../code/core/tests/test_integrators.cpp), [`test_kerr.cpp`](../../code/core/tests/test_kerr.cpp), [`dop853.py`](../../code/tests/dop853.py), [`step_control.py`](../../code/tests/step_control.py), [`escape_tail.py`](../../code/tests/escape_tail.py), [`oracle_rays.py`](../../code/tests/oracle_rays.py)
- Notes: [27](../physics/27-float-robustness.md), [30](../physics/30-analytic-escape-tail.md), [32](../physics/32-step-control.md), [33](../physics/33-dop853.md)

## References

- Dormand & Prince 1980, J. Comput. Appl. Math. 6, 19: the 5(4) pair, not DOP853. **[part]** (recorded as read in the project's [references](../REFERENCES.md)).
- Hairer, Nørsett & Wanner, *Solving Ordinary Differential Equations I* (DOP853). **[exists]**; book not consulted. The coefficients were generated from SciPy's copy of Hairer's code ([note 33](../physics/33-dop853.md)).
- Check of the coefficients, made for these pages by evaluating the Runge-Kutta order conditions in double precision (one per rooted tree). DP45: the propagated solution satisfies all conditions through order 5 and fails at 6; the embedded one through order 4. DOP853, read from the generated header: all 200 conditions through order 8 hold to about 10⁻¹⁵ (not at order 9), the row sums match the nodes, and the two error estimators correspond to embedded weights of order 5 and 3. This tests the order of the methods; it does not compare the numbers with the printed tables, and it does not cover the dense interpolation used for crossings. The copies of DP45 in the other source files were compared only by listing their fractions.

## Limits / open questions

- Errors near the critical curve grow exponentially. Quantiles describe typical pixels; single pixels can be much worse, especially in float.
- Reaching the step limit is recorded as a distinct fate and no sky is looked up for the ray; a headless render prints a warning with the number of such rays.
