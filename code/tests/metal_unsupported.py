#!/usr/bin/env python3
"""What the Metal backend does not implement must be refused, never drawn as something else.

  metal_unsupported.py BINARY

REFUSED cases must exit with an error that names the feature and must write no image. CONTROL cases set the same options where they have no effect
(also in CUDA) or are close to a refused one, and must still render: a refusal that is too wide would take working scenes away.
No sky and no data files: the refusal happens before anything is loaded or drawn.
"""
import pathlib
import subprocess
import sys
import tempfile

COMMON = ["--nohud", "--nosky", "--w", "96", "--h", "54", "--prec", "float", "--tol", "2e-5"]
REFUSED = [  # (name, arguments, a word the message must contain)
    ("polarized GRRT (not ported)", ["--disk-model", "grmhd", "--polarized"], "polarized"),
]
CONTROLS = [
    ("preset cinematic2", ["--preset", "cinematic2"]),
    ("preset interstellar3d (ported: tests/metal_features.py checks the image)", ["--preset", "interstellar3d"]),
    ("volume thin disk without filaments", ["--hr", "0.02"]),
    ("filament strength on the flat disk (no effect without --hr)", ["--disk-filaments", "1"]),
    ("optical flag without GRMHD (no effect)", ["--grmhd-optical"]),
    ("debris overlay (ported: metal_features.py gridless checks the image)", ["--debris-overlay"]),
    ("gridless debris (ported: metal_features.py gridless checks the image)", ["--disk-model", "debris", "--debris", "ring", "--debris-gridless"]),
]


def run(app, args, out):
    return subprocess.run([app, *COMMON, *args, "--shot", str(out)], capture_output=True, text=True, check=False, timeout=240)


def main():
    app, fails = sys.argv[1], 0
    with tempfile.TemporaryDirectory() as tmp:
        for i, (name, args, word) in enumerate(REFUSED):
            out = pathlib.Path(tmp) / f"r{i}.png"
            p = run(app, args, out)
            msg = p.stdout + p.stderr
            line = next((x for x in msg.splitlines() if "not available in this renderer" in x), "")
            ok = p.returncode != 0 and word in line and not out.exists()
            fails += not ok
            print(f"{'ok  ' if ok else 'FAIL'} refused: {name}: exit {p.returncode}, image written: {out.exists()}, message: {line or '(none)'}")
        for i, (name, args) in enumerate(CONTROLS):
            out = pathlib.Path(tmp) / f"c{i}.png"
            p = run(app, args, out)
            ok = p.returncode == 0 and out.exists()
            fails += not ok
            print(f"{'ok  ' if ok else 'FAIL'} control: {name}: exit {p.returncode}, image written: {out.exists()}")
    print(f"metal unsupported features: {fails} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
