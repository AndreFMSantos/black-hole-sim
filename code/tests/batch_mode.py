#!/usr/bin/env python3
"""Persistent --batch mode smoke and parity test.

  batch_mode.py BINARY

Verifies that --batch produces bit-identical HDR PFM outputs to single-frame --shot runs
while executing all frames in a single process.
"""
import os
import subprocess
import sys
import tempfile

B = sys.argv[1]
COMMON = ["--nohud", "--nosky", "--runs", "1", "--w", "128", "--h", "72", "--prec", "float", "--samples", "1"]

with tempfile.TemporaryDirectory() as tmp:
    shots = [
        ("f0", ["--a", "0.9", "--theta", "80", "--dist", "40"]),
        ("f1", ["--a", "0.9", "--theta", "65", "--dist", "35"]),
    ]
    ref_hdrs = {}
    for name, args in shots:
        pfm = os.path.join(tmp, f"ref_{name}.pfm")
        png = os.path.join(tmp, f"ref_{name}.png")
        p = subprocess.run([B] + COMMON + args + ["--shot", png, "--hdr", pfm], capture_output=True, text=True)
        if p.returncode != 0:
            sys.exit(f"ref {name} failed: {p.stdout}{p.stderr}")
        with open(pfm, "rb") as f:
            ref_hdrs[name] = f.read()

    batch_txt = os.path.join(tmp, "jobs.txt")
    with open(batch_txt, "w", encoding="utf-8") as f:
        f.write("# Persistent batch test\n")
        for name, args in shots:
            bpng = os.path.join(tmp, f"bat_{name}.png")
            bpfm = os.path.join(tmp, f"bat_{name}.pfm")
            f.write(" ".join(args + ["--shot", bpng, "--hdr", bpfm]) + "\n")

    pb = subprocess.run([B] + COMMON + ["--batch", batch_txt], capture_output=True, text=True)
    if pb.returncode != 0:
        sys.exit(f"batch failed: {pb.stdout}{pb.stderr}")

    for name, _ in shots:
        bpfm = os.path.join(tmp, f"bat_{name}.pfm")
        with open(bpfm, "rb") as f:
            got = f.read()
        if got != ref_hdrs[name]:
            sys.exit(f"FAIL: batch HDR output for {name} differs from reference --shot")

    print("batch_mode OK (2/2 bit-identical HDR frames in persistent process)")
