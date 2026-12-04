#!/usr/bin/env python3
"""Render Track C1 (fixed GPU GRMHD optical) and Track C2 (colliding GR-SPH clouds) 1080p videos.

Usage:
  uv run --quiet --with numpy --with pillow python -I code/tools/timelapse/c1_c2_showcases.py
"""
import pathlib
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
BIN = ROOT / "code" / "build" / "apps" / "v4_0-metric-api" / "v4_0-metric-api"
C1_DIR = DATA / "gpu_solver_sim"
C2_DIR = DATA / "sph_collide_sim"
FONT_PATH = "/usr/share/fonts/noto/NotoSans-Regular.ttf"

sys.path.insert(0, str(ROOT / "code" / "tools"))
import sph_to_bgm_and_plot  # noqa: E402

W, H = 1920, 1080
FPS = 30


def smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def lerp(a: float, b: float, u: float) -> float:
    return a + (b - a) * u


def encode_10bit(frame_pattern: str, out_mp4: pathlib.Path) -> None:
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-framerate", str(FPS), "-i", frame_pattern,
        "-vf", "format=yuv420p10le",
        "-c:v", "hevc_nvenc", "-profile:v", "main10", "-preset", "p5", "-rc", "vbr", "-cq", "18",
        "-pix_fmt", "yuv420p10le", "-tag:v", "hvc1",
        str(out_mp4),
    ], check=True)


def save_sheet(paths: list[pathlib.Path], out_png: pathlib.Path) -> None:
    picks = [0, len(paths) // 3, (2 * len(paths)) // 3, len(paths) - 1]
    sheet = Image.new("RGB", (1920, 1080))
    for idx, fi in enumerate(picks):
        im = Image.open(paths[fi]).convert("RGB").resize((960, 540), Image.Resampling.LANCZOS)
        sheet.paste(im, ((idx % 2) * 960, (idx // 2) * 540))
    sheet.save(out_png)


def render_c1() -> None:
    bgms = sorted(C1_DIR.glob("grmhd_*.bgm"))
    n_seg = len(bgms) - 1
    n_frames = 300
    out_mp4 = C1_DIR / "gpu_solver_optical_1080p.mp4"
    with tempfile.TemporaryDirectory(prefix="bhs_c1_") as tmp_s:
        tmp = pathlib.Path(tmp_s)
        lines, fps = [], []
        for i in range(n_frames):
            u = i / max(1, n_frames - 1)
            pos = min(n_seg - 1e-6, u * n_seg)
            k = int(pos)
            tau = pos - k
            theta = lerp(82.0, 68.0, smoothstep(u))
            phi = 50.0 * smoothstep(u)
            dist = lerp(36.0, 30.0, smoothstep(u))
            fp = tmp / f"frame_{i:04d}.png"
            fps.append(fp)
            lines.append(" ".join([
                "--disk-model", "grmhd",
                "--grmhd", str(bgms[k]), "--grmhd-next", str(bgms[k + 1]),
                "--grmhd-tau", f"{tau:.6f}", "--grmhd-dt", "5.0",
                "--grmhd-optical", "--tau", "0.65", "--tpeak", "12000", "--exposure", "3.2",
                "--grmhd-sigma-cut", "1", "--a", "0.94",
                "--theta", f"{theta:.3f}", "--phi", f"{phi:.3f}", "--dist", f"{dist:.3f}", "--fov", "32",
                "--w", str(W), "--h", str(H), "--prec", "float", "--adaptive", "--samples", "4",
                "--nohud", "--shot", str(fp),
            ]))
        b = tmp / "batch.txt"
        b.write_text("\n".join(lines) + "\n")
        t0 = time.monotonic()
        subprocess.run([str(BIN), "--batch", str(b)], check=True)
        print(f"[C1] rendered {n_frames} frames in {time.monotonic() - t0:.1f}s", flush=True)
        save_sheet(fps, C1_DIR / "preview_contact_sheet.png")
        encode_10bit(str(tmp / "frame_%04d.png"), out_mp4)
        print(f"[C1] encoded -> {out_mp4}", flush=True)


def inferno_lut() -> np.ndarray:
    # Smooth 256-entry thermal shock colormap: deep navy -> orange -> white-hot
    t = np.linspace(0.0, 1.0, 256)[:, None]
    r = np.clip(np.where(t < 0.4, t / 0.4 * 0.75, 0.75 + (t - 0.4) / 0.6 * 0.25), 0, 1)
    g = np.clip(np.where(t < 0.35, t * 0.25, np.where(t < 0.75, 0.09 + (t - 0.35) / 0.4 * 0.65, 0.74 + (t - 0.75) / 0.25 * 0.26)), 0, 1)
    b = np.clip(np.where(t < 0.25, 0.12 + t * 1.2, np.where(t < 0.7, 0.42 * (1.0 - (t - 0.25) / 0.45), (t - 0.7) / 0.3 * 0.92)), 0, 1)
    return (np.hstack([r, g, b]) * 255.0).astype(np.uint8)


def render_c2() -> None:
    bins = sorted(C2_DIR.glob("sph_*.bin"))
    lut = inferno_lut()
    font = ImageFont.truetype(FONT_PATH, 26)
    font_sm = ImageFont.truetype(FONT_PATH, 20)
    out_mp4 = C2_DIR / "grsph_collide_1080p.mp4"

    # Convert final SPH snapshot to .bgm for relativistic Kerr fly-around
    final_bgm = C2_DIR / "sph_final.bgm"
    arr_last = sph_to_bgm_and_plot.load_sph(str(bins[-1]))
    sph_to_bgm_and_plot.export_bgm(arr_last, str(final_bgm), a=0.9)

    with tempfile.TemporaryDirectory(prefix="bhs_c2_") as tmp_s:
        tmp = pathlib.Path(tmp_s)
        frame_idx = 0
        fps = []
        # Part 1 (180 frames = 6.0 s): 90 SPH snapshots x 2 frames each showing colliding clouds & shock heating
        for si, bp in enumerate(bins):
            arr = sph_to_bgm_and_plot.load_sph(str(bp))
            x, y, z, u = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
            # Left panel (960x1080): top-down (x, y) colored by shock thermal energy u
            u_sum, _, _ = np.histogram2d(y, x, bins=[600, 600], range=[[-24, 24], [-24, 24]], weights=u)
            cnt, _, _ = np.histogram2d(y, x, bins=[600, 600], range=[[-24, 24], [-24, 24]])
            mean_u = np.divide(u_sum, np.maximum(cnt, 1.0))
            val_xy = np.clip((np.log10(np.maximum(mean_u, 1e-4)) + 4.0) / 3.2, 0.0, 1.0)
            lum_xy = np.clip(np.log1p(cnt) / 3.2, 0.0, 1.0)
            rgb_xy = (lut[(val_xy * 255).astype(np.int32)] * lum_xy[..., None]).astype(np.uint8)
            im_xy = Image.fromarray(rgb_xy[::-1]).resize((920, 920), Image.Resampling.BILINEAR)

            # Right panel (960x1080): edge-on (x, z)
            uz_sum, _, _ = np.histogram2d(z, x, bins=[300, 600], range=[[-12, 12], [-24, 24]], weights=u)
            cz, _, _ = np.histogram2d(z, x, bins=[300, 600], range=[[-12, 12], [-24, 24]])
            mz = np.divide(uz_sum, np.maximum(cz, 1.0))
            val_xz = np.clip((np.log10(np.maximum(mz, 1e-4)) + 4.0) / 3.2, 0.0, 1.0)
            lum_xz = np.clip(np.log1p(cz) / 3.2, 0.0, 1.0)
            rgb_xz = (lut[(val_xz * 255).astype(np.int32)] * lum_xz[..., None]).astype(np.uint8)
            im_xz = Image.fromarray(rgb_xz[::-1]).resize((920, 460), Image.Resampling.BILINEAR)

            canvas = Image.new("RGB", (W, H), (8, 10, 15))
            canvas.paste(im_xy, (20, 110))
            canvas.paste(im_xz, (980, 340))
            dr = ImageDraw.Draw(canvas)
            t_m = si * 1.0
            dr.text((28, 24), f"GPU GR-SPH: 524,288 Gas Particles Colliding & Shock-Heating (t = {t_m:.0f} M, 4.5 ms/step)", fill=(240, 244, 248), font=font)
            dr.text((28, 68), f"Top-Down (x, y)  |  u_mean = {u.mean():.5f}   u_max = {u.max():.3f}", fill=(148, 163, 184), font=font_sm)
            dr.text((980, 290), "Edge-On (x, z): Shocked Tilted Streams Circularizing", fill=(203, 213, 225), font=font_sm)

            for _ in range(2):
                fp = tmp / f"frame_{frame_idx:04d}.png"
                canvas.save(fp)
                fps.append(fp)
                frame_idx += 1

        # Part 2 (120 frames = 4.0 s): Kerr ray-traced gravitational lensing of the shocked final state
        lines = []
        for i in range(120):
            s = smoothstep(i / 119.0)
            theta = lerp(80.0, 62.0, s)
            phi = 55.0 * s
            dist = lerp(38.0, 30.0, s)
            fp = tmp / f"frame_{frame_idx:04d}.png"
            fps.append(fp)
            lines.append(" ".join([
                "--disk-model", "grmhd", "--grmhd", str(final_bgm),
                "--grmhd-optical", "--tau", "1.6", "--tpeak", "22000", "--exposure", "4.5",
                "--grmhd-sigma-cut", "0", "--a", "0.9",
                "--theta", f"{theta:.3f}", "--phi", f"{phi:.3f}", "--dist", f"{dist:.3f}", "--fov", "34",
                "--w", str(W), "--h", str(H), "--prec", "float", "--adaptive", "--samples", "4",
                "--nohud", "--shot", str(fp),
            ]))
            frame_idx += 1
        b = tmp / "batch.txt"
        b.write_text("\n".join(lines) + "\n")
        subprocess.run([str(BIN), "--batch", str(b)], check=True)

        save_sheet(fps, C2_DIR / "preview_contact_sheet.png")
        encode_10bit(str(tmp / "frame_%04d.png"), out_mp4)
        print(f"[C2] encoded -> {out_mp4}", flush=True)


if __name__ == "__main__":
    render_c1()
    render_c2()
