#!/usr/bin/env python3
"""Measures a kernel optimisation of the 3D filaments against a reference binary (notes/physics/48-filament-performance.md).

  perf.py shots BIN OUTDIR              render the comparison set (3 views x 4 times, 1080p, Interstellar 3D parameters)
  uv run --with numpy --with pillow python perf.py cmp REFDIR NEWDIR     per-image difference in grey levels (the render is deterministic: 0 = identical)
  perf.py ab BIN [BIN ...] [--reps 3]   interleaved benchmark, minimum ms/frame per view and binary (check that the GPU is idle: a screensaver is enough to spoil it)
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

VIEWS = {"edge": (80, 40, 40), "tilt": (60, 40, 40), "face": (5, 40, 45)}  # theta, distance, fov
TIMES = (0, 7, 100, 507)
FLAGS = ["--nohud", "--nosky", "--w", "1920", "--h", "1080", "--samples", "1", "--prec", "float", "--tol", "2e-5", "--a", "0.9", "--hr", "0.016", "--tau", "2.3", "--flare", "0.1",
         "--vol-sub", "6", "--profile", "nt", "--disk-filaments", "1.25", "--disk-rings", "0.4,10,0.22", "--disk-arms", "2,18,0.28,14"]


def render(binary, view, t, out):
    theta, dist, fov = VIEWS[view]
    cmd = [binary, *FLAGS, "--theta", str(theta), "--dist", str(dist), "--fov", str(fov), "--time", str(t), "--shot", str(out)]
    r = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"render failed: {' '.join(cmd)}\n{r.stdout[-800:]}\n{r.stderr[-800:]}")
    return float(re.search(r"mean of 20: ([0-9.]+) ms/frame", r.stdout + r.stderr).group(1))


def shots(binary, outdir):
    Path(outdir).mkdir(parents=True, exist_ok=True)
    for view in VIEWS:
        for t in TIMES:
            print(f"{view} t={t}: {render(binary, view, t, Path(outdir) / f'{view}_{t}.png'):.1f} ms")


def compare(ref, new):
    import numpy as np
    from PIL import Image
    for f in sorted(Path(ref).glob("*.png")):
        a, b = (np.asarray(Image.open(p).convert("RGB"), np.int32) for p in (f, Path(new) / f.name))
        d, lit = np.abs(a - b).max(axis=2), (a.max(axis=2) > 2) | (b.max(axis=2) > 2)
        print(f"{f.name:14s} max {d.max():3d}  mean(lit) {d[lit].mean():7.4f}  pixels>1: {100 * (d > 1)[lit].mean():6.3f}%  >4: {100 * (d > 4)[lit].mean():6.3f}%")


def ab(binaries, reps):
    with tempfile.TemporaryDirectory() as tmp:
        for view in VIEWS:
            best = dict.fromkeys(binaries, float("inf"))
            for _ in range(reps):
                for b in binaries:
                    best[b] = min(best[b], render(b, view, 7, os.path.join(tmp, "ab.png")))
            for b in binaries:
                print(f"{view}  {b}  {best[b]:.3f} ms")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["shots", "cmp", "ab"])
    ap.add_argument("args", nargs="+")
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    if a.cmd == "shots":
        shots(*a.args)
    elif a.cmd == "cmp":
        compare(*a.args)
    else:
        ab(a.args, a.reps)
