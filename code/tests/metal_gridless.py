#!/usr/bin/env python3
"""Gridless debris (particles in a spatial hash) and its overlay on the 3D thin disk, on Metal.

  metal_gridless.py BINARY

The images are compared with CUDA by tests/metal_features.py check gridless; these are the physics checks on top of it.
  physics  the gridless part of tests/debris_render.py must run (not be skipped) and pass: Doppler side, retrograde flip, stationary ring flux to t = 700 M
  overlay  on the 3D filament disk the particles add light somewhere and the rest of the image stays as without them
"""
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image


def main():
    app, fails = sys.argv[1], 0
    here = pathlib.Path(__file__).resolve().parent
    p = subprocess.run([sys.executable, "-I", str(here / "debris_render.py"), app], capture_output=True, text=True, check=False, timeout=900)
    line = next((x for x in p.stdout.splitlines() if x.startswith("gridless ring")), "gridless ring: (did not get there)")
    ok = p.returncode == 0 and "asym" in line
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} physics  exit {p.returncode}; {line}")
    with tempfile.TemporaryDirectory() as tmp:
        base = ["--nohud", "--nosky", "--w", "320", "--h", "180", "--samples", "2", "--seed", "7", "--prec", "float", "--preset", "interstellar3d", "--theta", "70", "--dist", "48"]
        cloud = ["--debris-overlay", "--debris-gridless", "--debris", "ring", "--debris-n", "20000", "--debris-r", "8,16", "--debris-gain", "1e4"]  # the overlay adds g^3 j ds straight to the colour, so it needs a far larger gain than the false-colour mode
        imgs = []
        for tag, extra in [("plain", []), ("over", cloud)]:
            out = pathlib.Path(tmp) / f"{tag}.png"
            q = subprocess.run([app, *base, *extra, "--shot", str(out)], capture_output=True, text=True, check=False, timeout=600)
            imgs.append(np.asarray(Image.open(out).convert("RGB"), float) if q.returncode == 0 and out.exists() else None)
        if any(i is None for i in imgs):
            fails += 1
            print(f"FAIL overlay  no image: {(q.stderr.strip().splitlines() or ['?'])[-1][:140]}")
        else:
            d = imgs[1] - imgs[0]
            brighter, darker, same = (d.max(2) > 8).mean(), (d.min(2) < -8).mean(), (np.abs(d).max(2) <= 2).mean()
            ok = brighter > 0.003 and darker < 0.001 and same > 0.3
            fails += not ok
            print(f"{'ok  ' if ok else 'FAIL'} overlay  {100 * brighter:.2f} % brighter, {100 * darker:.2f} % darker, {100 * same:.1f} % unchanged")
    print(f"metal gridless debris: {fails} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
