#!/usr/bin/env python3
"""The Interstellar 3D look approved by the author on 2026-11-28 must not drift.

  look_interstellar3d.py BINARY          compare with tests/look/interstellar3d/*.png (exit 1 on a difference)
  look_interstellar3d.py BINARY --make   write the reference images (ONLY after the author approves a new look)

The reference images were rendered with the build and parameters of the approved stills. Cameras and disk times are those of the start, middle and
end of the slow video clip. The binary is run with `--preset interstellar3d` and nothing else about the look, once frame by frame and once with
`--batch` (which is how the video is rendered). No sky, so that no downloaded file is needed.
"""
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

REF = pathlib.Path(__file__).resolve().parent / "look" / "interstellar3d"
COMMON = ["--nohud", "--runs", "1", "--w", "640", "--h", "360", "--prec", "float", "--adaptive", "--samples", "8", "--nosky"]
CAMERAS = {  # theta, phi, dist, disk time: slowmotion.interstellar(s, 20) at s = 0, 10, 20
    "start": ("83.0000", "0.0000", "48.0000", "0.0000"),
    "middle": ("80.5000", "10.0000", "43.0000", "10.0000"),
    "end": ("78.0000", "20.0000", "48.0000", "20.0000"),
}
MAX_MEAN, MAX_PIXEL = 0.2, 6  # grey levels of 255


def camera_args(name):
    theta, phi, dist, t = CAMERAS[name]
    return ["--theta", theta, "--phi", phi, "--dist", dist, "--time", t]


def load(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)


def main():
    app = sys.argv[1]
    if "--make" in sys.argv:
        extra = sys.argv[sys.argv.index("--make") + 1:]  # how the look is spelled for the build that makes the references
        REF.mkdir(parents=True, exist_ok=True)
        for name in CAMERAS:
            subprocess.run([app, *COMMON, *extra, *camera_args(name), "--shot", str(REF / f"{name}.png")], check=True, capture_output=True)
        return 0
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        batch = pathlib.Path(tmp) / "jobs.txt"
        batch.write_text("".join(" ".join([*COMMON, "--preset", "interstellar3d", *camera_args(n), "--shot", f"{tmp}/batch_{n}.png"]) + "\n" for n in CAMERAS))
        for how, cmd in [("batch", [app, "--batch", str(batch)])] + [
                (f"single {n}", [app, *COMMON, "--preset", "interstellar3d", *camera_args(n), "--shot", f"{tmp}/single_{n}.png"]) for n in CAMERAS]:
            p = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if p.returncode != 0:
                print(f"FAIL: {how}: the renderer exited with {p.returncode}: {(p.stdout + p.stderr)[-400:]}")
                return 1
        for kind in ("single", "batch"):
            for name in CAMERAS:
                d = np.abs(load(f"{tmp}/{kind}_{name}.png") - load(REF / f"{name}.png"))
                bad = d.mean() > MAX_MEAN or d.max() > MAX_PIXEL
                ok &= not bad
                print(f"{'FAIL' if bad else 'ok  '} {kind:6s} {name:6s} mean difference {d.mean():.3f} (limit {MAX_MEAN}), largest {d.max()} (limit {MAX_PIXEL})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
