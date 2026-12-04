#!/usr/bin/env python3
"""Features ported from CUDA to Metal, each checked against images rendered by the CUDA app.

  metal_features.py check SET BINARY [--keep DIR]     the Metal binary against tests/golden/metal_features/SET/*.png (exit 1 if any case is not OK)
  metal_features.py make  SET BINARY OUTDIR           write the references; run it with the CUDA binary (v4_0-metric-api) on a machine with an NVIDIA GPU

One table of cases serves both, so the references and the check cannot drift apart. Criterion: the "OK" level of tests/golden/metal_compare.py
(mean absolute difference <= 0.35 grey levels and < 1 % of the pixels more than 8 levels apart). The looser "CLOSE" level is not accepted here.
The renders use full supersampling, without --adaptive (tests/metal_adaptive.py checks that separately).
"""
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
REFS = HERE / "golden" / "metal_features"
BASE = ["--nohud", "--runs", "1", "--w", "640", "--h", "360", "--nosky"]
I3D = ["--preset", "interstellar3d", "--samples", "8"]


def cam(theta, phi, dist, t):
    return ["--theta", str(theta), "--phi", str(phi), "--dist", str(dist), "--time", str(t)]


OPT = ["--grmhd", "{data}/bgm/MAD_a0_5500.bgm", "--disk-model", "grmhd", "--grmhd-optical", "--tau", "0.002", "--tpeak", "12000", "--exposure", "3.2", "--fov", "25", "--prec", "float", "--tol", "2e-5", "--samples", "2"]

# gridless debris and its overlay on the 3D disk (--no-debris-rt: the same compact spatial hash as Metal, not the OptiX path)
RING = ["--disk-model", "debris", "--debris", "ring", "--debris-n", "40000", "--debris-r", "8,20", "--debris-incl", "2", "--debris-gain", "1e-4", "--sph-range", "-5,1", "--a", "0.9375",
        "--debris-gridless", "--no-debris-rt", "--prec", "float", "--samples", "4", "--fov", "40"]
OVER = [*I3D, "--prec", "float", "--debris-overlay", "--debris-gridless", "--no-debris-rt", "--debris", "ring", "--debris-n", "20000", "--debris-r", "8,16", "--debris-gain", "1e4"]

SETS = {
    "gridless": {
        "ring": [*RING, *cam(60.0, 0, 60, 0)],
        "ring_late": [*RING, *cam(60.0, 0, 60, 0), "--debris-time", "700"],
        "stream": ["--disk-model", "debris", "--debris", "stream", "--debris-n", "6000", "--debris-stream", "12,150,500", "--debris-gain", "1e-3", "--sph-range", "-6,0", "--a", "0",
                   "--debris-gridless", "--no-debris-rt", "--prec", "float", "--samples", "4", "--fov", "40", *cam(60.0, 180, 60, 0), "--debris-time", "4000"],
        "overlay": [*OVER, *cam(70.0, 0, 48, 0)],
    },
    "interstellar3d": {  # the first three are the cameras of the approved video clip; "late" exercises the radial clocks at a large disk time
        "start": [*I3D, "--prec", "float", *cam(83.0, 0, 48, 0)],
        "middle": [*I3D, "--prec", "float", *cam(80.5, 10, 43, 10)],
        "end": [*I3D, "--prec", "float", *cam(78.0, 20, 48, 20)],
        "late": [*I3D, "--prec", "float", *cam(80.5, 10, 43, 507)],
        "high": [*I3D, "--prec", "float", *cam(62.0, 40, 45, 100)],
    },
    "grmhd_optical": {
        "inclined": [*OPT, *cam(75.0, 0, 150, 0)],
        "face": [*OPT, *cam(25.0, 90, 150, 0)],
        "azimuth": [*OPT, *cam(75.0, 200, 150, 0)],  # the optical branch does not use the electron model (CUDA returns before it)
    },
}


DATA = HERE.parents[1] / "data"  # heavy data outside Git (data/README.md); "{data}" in a case stands for it


def load(path):
    return np.asarray(Image.open(path).convert("RGB"), float)


def render(app, args, out):
    return subprocess.run([app, *BASE, *[a.replace("{data}", str(DATA)) for a in args], "--shot", str(out)], capture_output=True, text=True, check=False, timeout=900)


def main():
    mode, name, app = sys.argv[1], sys.argv[2], str(pathlib.Path(sys.argv[3]).resolve())
    cases = SETS[name]
    if mode == "make":
        out = pathlib.Path(sys.argv[4])
        out.mkdir(parents=True, exist_ok=True)
        for case, args in cases.items():
            p = render(app, args, out / f"{case}.png")
            if p.returncode != 0:
                sys.exit(f"{case}: {(p.stdout + p.stderr)[-400:]}")
        return 0
    missing = [c for c in cases if not (REFS / name / f"{c}.png").exists()]
    if missing:
        print(f"{name}: no CUDA references for {', '.join(missing)}; make them with: metal_features.py make {name} <v4_0-metric-api> {REFS / name}")
        return 2
    keep = pathlib.Path(sys.argv[sys.argv.index("--keep") + 1]) if "--keep" in sys.argv else None
    fails = 0
    with tempfile.TemporaryDirectory() as tmp:
        d_out = keep or pathlib.Path(tmp)
        d_out.mkdir(parents=True, exist_ok=True)
        for case, args in cases.items():
            out = d_out / f"{case}.png"
            p = render(app, args, out)
            if p.returncode != 0 or not out.exists():
                fails += 1
                print(f"FAIL {case:8s} the renderer exited with {p.returncode}: {(p.stderr.strip().splitlines() or ['?'])[-1][:140]}")
                continue
            d = np.abs(load(out) - load(REFS / name / f"{case}.png"))
            mae, frac, mx = d.mean(), (d.max(2) > 8).mean(), d.max()
            ok = mae <= 0.35 and frac < 0.01
            fails += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {case:8s} MAE {mae:6.3f}  >8 levels: {100 * frac:5.2f} % px  max {mx:3.0f}")
    print(f"{name}: {fails} failures of {len(cases)}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
