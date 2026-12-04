#!/usr/bin/env python3
"""Visualize a GPU GR-SPH binary snapshot and bin it to .bgm for relativistic ray tracing.

Usage:
  uv run --quiet --with numpy --with matplotlib python -I code/tools/sph_to_bgm_and_plot.py data/sph_showcase/sph_524k_t100.bin data/sph_showcase/grsph_524k_t100.png data/bgm/GRSPH_524k_t100.bgm
"""
import pathlib
import struct
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_sph(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        n = struct.unpack("<i", f.read(4))[0]
        arr = np.frombuffer(f.read(), dtype="<f4").reshape(n, 4)
    return arr


def plot_sph(arr: np.ndarray, out_png: str) -> None:
    x, y, z, u = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), dpi=160, facecolor="#0b0d12")
    for ax in axes:
        ax.set_facecolor("#0b0d12")
        ax.tick_params(colors="#cbd5e1")
        for sp in ax.spines.values():
            sp.set_color("#334155")

    # Top-down (x, y) density-weighted thermal energy
    h_xy, xe, ye = np.histogram2d(x, y, bins=320, range=[[-26, 26], [-26, 26]], weights=u)
    c_xy, _, _ = np.histogram2d(x, y, bins=320, range=[[-26, 26], [-26, 26]])
    img_xy = np.log10(np.maximum(c_xy.T, 0.2))
    axes[0].imshow(img_xy, origin="lower", extent=[-26, 26, -26, 26], cmap="inferno")
    axes[0].add_patch(plt.Circle((0, 0), 1.43, color="black", zorder=5))
    axes[0].set_title("GR-SPH 524k Gas Particles (Top-Down, log10 N)", color="white", fontsize=11)
    axes[0].set_xlabel("x / M", color="#cbd5e1")
    axes[0].set_ylabel("y / M", color="#cbd5e1")

    # Edge-on (x, z) shock heating u
    u_xz, _, _ = np.histogram2d(x, z, bins=[320, 160], range=[[-26, 26], [-8, 8]], weights=u)
    c_xz, _, _ = np.histogram2d(x, z, bins=[320, 160], range=[[-26, 26], [-8, 8]])
    mean_u = np.divide(u_xz.T, np.maximum(c_xz.T, 1.0))
    axes[1].imshow(np.log10(np.maximum(mean_u, 1e-5)), origin="lower", extent=[-26, 26, -8, 8], cmap="magma", aspect="auto")
    axes[1].add_patch(plt.Circle((0, 0), 1.43, color="black", zorder=5))
    axes[1].set_title("Edge-On Shock Heating log10(u) (t = 100 M)", color="white", fontsize=11)
    axes[1].set_xlabel("x / M", color="#cbd5e1")
    axes[1].set_ylabel("z / M", color="#cbd5e1")

    plt.tight_layout()
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"wrote {out_png}")


def export_bgm(arr: np.ndarray, out_bgm: str, a: float = 0.9) -> None:
    x, y, z, u = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    r = np.sqrt(x * x + y * y + z * z)
    ok = (r > 2.0) & (r < 45.0) & (u > 0.0)
    x, y, z, u, r = x[ok], y[ok], z[ok], u[ok], r[ok]

    n1, n2, n3, nf = 192, 128, 128, 12
    rin, rout = 1.4, 50.0
    startx1 = np.log(rin)
    dx1 = (np.log(rout) - startx1) / n1
    dx2 = 1.0 / n2
    dx3 = 2.0 * np.pi / n3

    th = np.arccos(np.clip(z / r, -1.0, 1.0))
    ph = np.mod(np.arctan2(y, x), 2.0 * np.pi)
    i1 = np.clip(((np.log(r) - startx1) / dx1).astype(np.int32), 0, n1 - 1)
    i2 = np.clip((th / (np.pi * dx2)).astype(np.int32), 0, n2 - 1)
    i3 = np.clip((ph / dx3).astype(np.int32), 0, n3 - 1)

    flat = (i1 * n2 + i2) * n3 + i3
    cnt = np.bincount(flat, minlength=n1 * n2 * n3).astype(np.float32)
    u_sum = np.bincount(flat, weights=u, minlength=n1 * n2 * n3).astype(np.float32)

    # Cell volumes ~ r^3 sin(theta) dlnr dtheta dphi
    ii = np.arange(n1)[:, None, None]
    jj = np.arange(n2)[None, :, None]
    rg = np.exp(startx1 + (ii + 0.5) * dx1)
    thg = (jj + 0.5) * dx2 * np.pi
    vol = np.broadcast_to((rg ** 3) * np.maximum(np.sin(thg), 1e-3) * dx1 * (np.pi * dx2) * dx3, (n1, n2, n3)).ravel()
    rho_raw = (cnt / np.maximum(vol, 1e-6)).reshape(n1, n2, n3)
    th_raw = np.where(cnt > 0, u_sum / np.maximum(cnt, 1.0), 0.0).reshape(n1, n2, n3)
    # 3x3x3 separable box smooth (no extra deps) so SPH particles become a smooth continuum volume
    for _ in range(2):
        rho_raw = (np.roll(rho_raw, 1, 0) + 2 * rho_raw + np.roll(rho_raw, -1, 0)) * 0.25
        rho_raw = (np.roll(rho_raw, 1, 1) + 2 * rho_raw + np.roll(rho_raw, -1, 1)) * 0.25
        rho_raw = (np.roll(rho_raw, 1, 2) + 2 * rho_raw + np.roll(rho_raw, -1, 2)) * 0.25
        th_raw = (np.roll(th_raw, 1, 0) + 2 * th_raw + np.roll(th_raw, -1, 0)) * 0.25
        th_raw = (np.roll(th_raw, 1, 1) + 2 * th_raw + np.roll(th_raw, -1, 1)) * 0.25
        th_raw = (np.roll(th_raw, 1, 2) + 2 * th_raw + np.roll(th_raw, -1, 2)) * 0.25
    scale = float(np.percentile(rho_raw[rho_raw > 0], 99)) if np.any(rho_raw > 0) else 1.0
    rho = np.clip(rho_raw / max(scale, 1e-6), 0.0, 3.0).ravel()
    th_i = np.maximum(th_raw.ravel(), 1e-6)

    out = np.zeros((n1, n2, n3, nf), dtype=np.float32)
    out_flat = out.reshape(-1, nf)
    out_flat[:, 0] = rho
    out_flat[:, 1] = th_i
    out_flat[:, 2] = 0.05 * np.sqrt(np.maximum(rho, 0.0))  # equipartition |b| proxy for synchrotron preview
    out_flat[:, 3] = 10.0

    # Circular Keplerian KS velocity
    r_3d = np.broadcast_to(rg, (n1, n2, n3)).ravel()
    st_3d = np.broadcast_to(np.maximum(np.sin(thg), 1e-3), (n1, n2, n3)).ravel()
    om = 1.0 / (r_3d * np.sqrt(r_3d) + a)
    ut = 1.0 / np.sqrt(np.maximum(0.05, 1.0 - 3.0 / r_3d + 2.0 * a / (r_3d * np.sqrt(r_3d))))
    out_flat[:, 4] = ut
    out_flat[:, 7] = ut * om
    out_flat[:, 11] = 1.0 / np.maximum(1.0, r_3d * st_3d)

    hdr = bytearray(256)
    hdr[0:4] = b"BGM1"
    struct.pack_into("<5I", hdr, 4, n1, n2, n3, nf, 0)
    struct.pack_into("<16d", hdr, 24, startx1, dx1, dx2, dx3, a, 1.0, 1e4, 14.0, 0.82, 5.0 / 3.0, 100.0, 0, 0, 0, 0, 0)
    pathlib.Path(out_bgm).parent.mkdir(parents=True, exist_ok=True)
    with open(out_bgm, "wb") as fo:
        fo.write(hdr)
        fo.write(np.ascontiguousarray(out).tobytes())
    print(f"wrote {out_bgm} (nonzero cells: {(cnt > 0).sum()}, rho_max: {rho.max():.4f})")


if __name__ == "__main__":
    arr = load_sph(sys.argv[1])
    plot_sph(arr, sys.argv[2])
    if len(sys.argv) > 3:
        export_bgm(arr, sys.argv[3])
