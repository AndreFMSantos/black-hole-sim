#!/usr/bin/env python3
"""Render the same command line with the CUDA app (over ssh, on the compute node) and a local candidate (Metal), compare the PNGs.

  BHS_CROSS_HOST=user@node BHS_CROSS_DIR=/path/to/code cross_check.py CANDIDATE_BINARY CUDA_BINARY_ON_REMOTE "name|args..." ...

BHS_CROSS_HOST is the ssh target with the GPU; BHS_CROSS_DIR is the code/ folder there.

Each case is "name|--flag value ...". 256x144, 1 sample, seed 7, --nohud --nosky are added. Prints MAE / share of pixels > 8 levels. Used for the features that have no golden image yet.
"""
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

cand, remote = sys.argv[1], sys.argv[2]
host, remote_dir = os.environ.get("BHS_CROSS_HOST"), os.environ.get("BHS_CROSS_DIR")
if not host or not remote_dir:
    sys.exit("set BHS_CROSS_HOST (ssh target) and BHS_CROSS_DIR (the code/ folder on it)")
cases = [a for a in sys.argv[3:] if "|" in a]
BASE = ["--nohud", "--nosky", "--w", "256", "--h", "144", "--samples", "1", "--seed", "7"]
tmp = Path(tempfile.mkdtemp())
for c in cases:
    name, args = c.split("|", 1)
    a = BASE + shlex.split(args)
    loc = tmp / f"{name}_metal.png"
    r = subprocess.run([cand] + a + ["--shot", str(loc)], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"{name:28s} candidate refused: {(r.stderr.strip().splitlines() or ['?'])[-1][:100]}")
        continue
    rem = f"/tmp/xc_{name}.png"
    cmd = f"cd {shlex.quote(remote_dir)} && export PATH=/opt/cuda/bin:$PATH && {remote} {' '.join(shlex.quote(x) for x in a)} --shot {rem} >/dev/null 2>&1"
    subprocess.run(["ssh", "-o", "BatchMode=yes", host, cmd], check=True)
    ref = tmp / f"{name}_cuda.png"
    subprocess.run(["scp", "-q", f"{host}:{rem}", str(ref)], check=True)
    x = np.asarray(Image.open(ref).convert("RGB"), float)
    y = np.asarray(Image.open(loc).convert("RGB"), float)
    d = np.abs(x - y)
    print(f"{name:28s} MAE {d.mean():7.3f}  >8 levels {100 * (d.max(2) > 8).mean():6.2f} %  max {d.max():3.0f}")
