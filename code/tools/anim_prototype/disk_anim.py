#!/usr/bin/env python3
"""Prototype: ways of animating a textured disk under differential rotation without a visible texture reset.

2D, face-on disk plane (no lensing, no Doppler), same two-octave value noise and spiral phase as the thin-disk kernel. Investigation tool for
notes/physics/47-disk-texture-animation.md; it does not share code with the renderer.

  uv run --with numpy --with pillow python disk_anim.py metrics
  uv run --with numpy --with pillow python disk_anim.py video OUT.mp4 --rate 10 --seconds 20
"""
import argparse
import subprocess
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw

SPIN, R_IN, R_OUT = 0.9, 2.4, 16.0


def omega(r):
    return 1.0 / (r ** 1.5 + SPIN)


def vnoise(x, y, z):
    """3D value noise in [0, 1] with an integer lattice hash."""
    fx, fy, fz = np.floor(x), np.floor(y), np.floor(z)
    xi, yi, zi = (v.astype(np.int64).astype(np.uint32) for v in (fx, fy, fz))
    sx, sy, sz = (t * t * (3 - 2 * t) for t in (x - fx, y - fy, z - fz))
    out = 0.0
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                h = (xi + np.uint32(dx)) * np.uint32(0x9E3779B1) ^ (yi + np.uint32(dy)) * np.uint32(0x85EBCA6B) ^ (zi + np.uint32(dz)) * np.uint32(0xC2B2AE35)
                h ^= h >> np.uint32(15)
                h *= np.uint32(0x2C1B3C6D)
                h ^= h >> np.uint32(12)
                h *= np.uint32(0x297A2D39)
                h ^= h >> np.uint32(15)
                w = (sx if dx else 1 - sx) * (sy if dy else 1 - sy) * (sz if dz else 1 - sz)
                out = out + (h & np.uint32(0xFFFFFF)).astype(np.float64) / 16777216.0 * w
    return out


def pattern(psi, lr, seed):
    c, s = np.cos(psi), np.sin(psi)
    return 0.55 * vnoise(3 * c, 3 * s, 9 * lr + seed) + 0.45 * vnoise(9 * c, 9 * s, 28 * lr + seed)


def copy_seed(life, copy, band=0):
    """A different noise region for every (band, copy, life)."""
    return 137.31 * ((np.asarray(life) % 64) * 8 + copy) + 41.7 * np.asarray(band)


class Mix:
    """Variance-preserving sum of independent copies: mean + sum w (n - mean) / sqrt(sum w^2)."""

    def __init__(self, shape):
        self.num, self.den = np.zeros(shape), np.zeros(shape)

    def add(self, w, n):
        self.num += w * (n - 0.5)
        self.den += w * w

    def value(self):
        return 0.5 + self.num / np.sqrt(np.maximum(self.den, 1e-12))


def rigid(r, phi, t):
    """One angular velocity for the whole texture (that of r = 6): no replacement, no stretching, no differential rotation."""
    lr = np.log(r)
    return pattern(phi - 2.2 * np.log(r / R_IN) - omega(6.0) * t, lr, 0.0)


def global_clock(copies, cycle=28.0):
    """All radii share one clock: `copies` staggered copies, each living `cycle` M. copies = 2 is what the thin disk does now."""
    def f(r, phi, t):
        lr = np.log(r)
        base = phi - 2.2 * np.log(r / R_IN)
        mix = Mix(r.shape)
        for c in range(copies):
            q = t / cycle + c / copies + 0.5
            p = q - np.floor(q)
            age = (p - 0.5) * cycle
            if copies == 2:  # smoothstep cross-fade, as in shear.hpp
                u = abs(2 * p - 1)
                w = 1 - u * u * (3 - 2 * u)
            else:
                w = np.sin(np.pi * p) ** 2
            if w > 0:
                mix.add(w, pattern(base - omega(r) * age, lr, copy_seed(int(np.floor(q)), c)))
        return mix.value()
    return f


def radial_clocks(turns_rad=3.0, copies=3, spacing=0.25):
    """Overlapping radial bands, each with its own clock: a copy lives while the gas of its band turns `turns_rad` radians (life ~ 1/Omega, as the
    correlation time of Lee & Gammie 2021), with a different time offset per band, so there is no instant at which the whole disk is renewed."""
    def f(r, phi, t):
        lr = np.log(r)
        base = phi - 2.2 * np.log(r / R_IN)
        om = omega(r)
        x = lr / spacing
        j0 = np.floor(x).astype(np.int64)
        frac = x - j0
        hi = frac * frac * (3 - 2 * frac)
        mix = Mix(r.shape)
        for dj, wr in ((0, 1 - hi), (1, hi)):
            j = j0 + dj
            life = turns_rad / omega(np.exp(j * spacing))
            offset = (j * 0.6180339887) % 1.0
            for c in range(copies):
                q = t / life + offset + c / copies
                p = q - np.floor(q)
                age = (p - 0.5) * life
                w = wr * np.sin(np.pi * p) ** 2
                mix.add(w, pattern(base - om * age, lr, copy_seed(np.floor(q).astype(np.int64), c, j)))
        return mix.value()
    return f


METHODS = {
    "A  rigid rotation": rigid,
    "B  now: 2 copies, one 28 M clock": global_clock(2),
    "C  4 copies, one 28 M clock": global_clock(4),
    "D  radial clocks, life = 3 rad of local orbit": radial_clocks(3.0),
    "E  radial clocks, life = 6 rad of local orbit": radial_clocks(6.0, copies=4),
}
VIDEO_PANELS = [n for n in METHODS if n[0] in "BCDE"]


def metrics(duration=224.0, dt=1.0):
    """Change of the texture seen by an observer who rotates with the local gas, from t to t + dt."""
    radii = np.exp(np.linspace(np.log(2.6), np.log(15.5), 96))
    phis = np.linspace(0, 2 * np.pi, 256, endpoint=False)
    r, phi = np.meshgrid(radii, phis, indexing="ij")
    times = np.arange(0, duration, dt)
    probes = [3.0, 6.0, 10.0, 15.0]
    idx = [int(np.argmin(abs(radii - p))) for p in probes]
    print(f"{'method':48s} surge of the whole disk | change per radian of local rotation at r = " + ", ".join(f"{p:g}" for p in probes) + " | contrast min..max")
    for name, f in METHODS.items():
        total, per_r, contrast = [], [], []
        for t in times:
            a, b = f(r, phi, t), f(r, phi + omega(r) * dt, t + dt)
            d = ((b - a) ** 2).mean(axis=1) / (2 * a.var())
            total.append(d.mean())
            per_r.append(d)
            contrast.append(a.std())
        total, per_r = np.array(total), np.array(per_r).mean(axis=0)
        surge = (np.percentile(total, 98) - np.percentile(total, 2)) / total.mean()
        per_rad = " ".join(f"{np.sqrt(per_r[i]) / (omega(radii[i]) * dt):6.2f}" for i in idx)
        c = np.array(contrast) / np.mean(contrast)
        print(f"{name:48s} {100 * surge:8.1f} %              | {per_rad}                    | {c.min():.2f}..{c.max():.2f}")


SIZE = 540


def panel(args):
    name, t = args
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    scale = 2 * R_OUT * 1.04 / SIZE
    X, Y = (x - SIZE / 2 + 0.5) * scale, (SIZE / 2 - y - 0.5) * scale
    r = np.hypot(X, Y)
    m = (r > R_IN) & (r < R_OUT)
    n = METHODS[name](r[m], np.arctan2(Y, X)[m], t)
    k = np.clip(0.55 + 1.2 * (n - 0.5) * 1.6 + 0.30, 0, None)
    profile = (r[m] / R_IN) ** -0.55 * np.clip((r[m] - R_IN) / 0.5, 0, 1) * np.clip((R_OUT - r[m]) / 1.5, 0, 1)
    v = k * profile
    img = np.zeros((SIZE, SIZE, 3))
    img[m] = np.stack([v * 1.15, v * 0.86, v * 0.55], axis=1)
    out = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    ImageDraw.Draw(out).text((10, 10), name, fill=(255, 255, 255))
    return out


def frame(args):
    t, rate = args
    sheet = Image.new("RGB", (2 * SIZE, 2 * SIZE))
    for i, name in enumerate(VIDEO_PANELS):
        sheet.paste(panel((name, t)), ((i % 2) * SIZE, (i // 2) * SIZE))
    ImageDraw.Draw(sheet).text((10, 2 * SIZE - 20), f"t = {t:6.1f} M   ({rate:g} M per second)", fill=(255, 255, 255))
    return sheet.tobytes()


def video(out, rate, seconds, fps=30):
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{2 * SIZE}x{2 * SIZE}", "-r", str(fps), "-i", "-",
                           "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    with Pool() as pool:
        for data in pool.imap(frame, [(i * rate / fps, rate) for i in range(int(seconds * fps))], chunksize=1):
            ff.stdin.write(data)
    ff.stdin.close()
    if ff.wait() != 0:
        raise SystemExit("ffmpeg failed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["metrics", "video"])
    ap.add_argument("out", nargs="?")
    ap.add_argument("--rate", type=float, default=10.0)
    ap.add_argument("--seconds", type=float, default=20.0)
    a = ap.parse_args()
    metrics() if a.cmd == "metrics" else video(a.out, a.rate, a.seconds)
