#!/usr/bin/env python3
"""Render a 1080p 10-bit HEVC NVENC showcase of Phase 3 Polarized GRRT + EVPA overlays.

Uses persistent `--batch` rendering + FP32 matrix-free `--polarized` (`115.8 ms` @ 1024^2),
composites vector EVPA ticks + live EHT metrics (|m|_net, <|m|>, |beta2|, arg), and pipes
to ffmpeg `hevc_nvenc` (Main 10, `yuv420p10le`).

Usage:
  uv run --quiet --with numpy --with pillow python -I code/tools/timelapse/polarized_evpa_clip.py
"""
import math
import pathlib
import shutil
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
BIN = ROOT / "code" / "build" / "apps" / "v4_0-metric-api" / "v4_0-metric-api"
OUT_DIR = DATA / "polarized_showcase"
FONT_PATH = "/usr/share/fonts/noto/NotoSans-Regular.ttf"

W, H = 1920, 1080
FPS = 30
FRAMES_PER_SEG = 120  # 4 segments x 4 s = 16 s total (480 frames)


def read_pfm_1ch(path: pathlib.Path) -> np.ndarray:
    with open(path, "rb") as f:
        hdr = f.readline().strip()
        w, h = map(int, f.readline().split())
        sc = float(f.readline())
        data = np.frombuffer(f.read(), dtype="<f4" if sc < 0 else ">f4")
    nc = 3 if hdr == b"PF" else 1
    return data.reshape(h, w, nc)[..., 0][::-1].astype(np.float64)


def eht_metrics(I: np.ndarray, Q: np.ndarray, U: np.ndarray, V: np.ndarray):
    tot_I = float(np.sum(I))
    tot_Q = float(np.sum(Q))
    tot_U = float(np.sum(U))
    tot_V = float(np.sum(V))
    m_net = math.hypot(tot_Q, tot_U) / max(1e-30, tot_I)
    m_avg = float(np.sum(np.hypot(Q, U))) / max(1e-30, tot_I)
    v_net = tot_V / max(1e-30, tot_I)
    ny, nx = I.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    cx = float(np.sum(xx * I)) / max(1e-30, tot_I)
    cy = float(np.sum(yy * I)) / max(1e-30, tot_I)
    dx = -(xx - cx)
    dy = -(yy - cy)
    phi = np.arctan2(dx, dy)
    mask = I > 0.01 * float(np.max(I))
    b2 = np.sum((Q[mask] + 1j * U[mask]) * np.exp(-2j * phi[mask])) / max(1e-30, float(np.sum(I[mask])))
    return m_net, m_avg, v_net, float(abs(b2)), float(math.degrees(math.atan2(b2.imag, b2.real)))


def overlay_evpa(im: Image.Image, I: np.ndarray, Q: np.ndarray, U: np.ndarray, gx: int = 44, gy: int = 25):
    w, h = im.size
    draw = ImageDraw.Draw(im)
    i_max = float(np.max(I))
    if not (i_max > 0.0):
        return
    cw, ch = w / gx, h / gy
    step_px = min(cw, ch)
    for iy in range(gy):
        y0, y1 = int(iy * h / gy), int((iy + 1) * h / gy)
        for ix in range(gx):
            x0, x1 = int(ix * w / gx), int((ix + 1) * w / gx)
            ii = float(np.mean(I[y0:y1, x0:x1]))
            if ii <= 0.04 * i_max:
                continue
            qq = float(np.mean(Q[y0:y1, x0:x1]))
            uu = float(np.mean(U[y0:y1, x0:x1]))
            P = math.hypot(qq, uu)
            if not (P > 0.0):
                continue
            chi = 0.5 * math.atan2(uu, qq)
            hl = 0.44 * step_px * min(1.0, max(0.25, P / (0.5 * i_max)))
            vx, vy = -math.sin(chi), -math.cos(chi)
            cx, cy = (ix + 0.5) * cw, (iy + 0.5) * ch
            draw.line([(cx - hl * vx, cy - hl * vy), (cx + hl * vx, cy + hl * vy)], fill=(140, 240, 255), width=2)


def smooth(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def encode_nvenc(ffmpeg_bin: str, out_mp4: pathlib.Path, frame_gen):
    cmd = [
        ffmpeg_bin, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "hevc_nvenc", "-profile:v", "main10", "-pix_fmt", "p010le",
        "-preset", "p5", "-rc", "vbr", "-cq", "19", "-b:v", "0",
        "-movflags", "+faststart", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for rgb_bytes in frame_gen:
        proc.stdin.write(rgb_bytes)
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed (rc={rc}):\n{err[-1000:]}")


def main():
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found")
    font = ImageFont.truetype(FONT_PATH, 24) if pathlib.Path(FONT_PATH).exists() else ImageFont.load_default()
    small_font = ImageFont.truetype(FONT_PATH, 20) if pathlib.Path(FONT_PATH).exists() else ImageFont.load_default()

    mad_ill = DATA / "bgm" / "MAD_a094_5500.bgm"
    mad_hi_dir = DATA / "athenak" / "run_d" / "bgm_hi"
    mad_hi_files = sorted(mad_hi_dir.glob("mad_*.bgm"))[:FRAMES_PER_SEG]
    if not mad_ill.exists() or len(mad_hi_files) < FRAMES_PER_SEG:
        raise RuntimeError("Required GRMHD .bgm datasets missing")

    previews = {}

    def frame_generator():
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)

            # ---- Segment 1: Faraday Depolarization R_high 1 -> 160 (i=17 deg) ----
            seg1_dir = tmp_p / "seg1"
            seg1_dir.mkdir()
            b1 = seg1_dir / "jobs.batch"
            s1_items = []
            with open(b1, "w") as bf:
                for i in range(FRAMES_PER_SEG):
                    u = smooth(i / (FRAMES_PER_SEG - 1))
                    rhigh = 1.0 * (160.0 ** u)
                    png_p = seg1_dir / f"f_{i:04d}.png"
                    pref = seg1_dir / f"st_{i:04d}"
                    s1_items.append((rhigh, png_p, pref))
                    bf.write(
                        f'--nohud --nosky --runs 1 --disk-model grmhd --grmhd "{mad_ill}" '
                        f'--munit 1e25 --mbh 6.5e9 --nu-ghz 230 --grmhd-sigma-cut 1 --grmhd-rcap 60 '
                        f'--electrons rhigh --rhigh {rhigh:.3f} --theta-e-min 0.3 '
                        f'--theta 17 --phi 0 --dist 1000 --fov 2.3994257002047 --w {W} --h {H} '
                        f'--prec float --tol 2e-5 --polarized --stokes-out "{pref}" --shot "{png_p}"\n'
                    )
            subprocess.run([str(BIN), "--batch", str(b1)], check=True, stdout=subprocess.DEVNULL)
            for i, (rhigh, png_p, pref) in enumerate(s1_items):
                im = Image.open(png_p).convert("RGB")
                I, Q, U, V = [read_pfm_1ch(pathlib.Path(f"{pref}_{c}.pfm")) for c in ("I", "Q", "U", "V")]
                overlay_evpa(im, I, Q, U)
                mn, ma, vn, b2a, b2p = eht_metrics(I, Q, U, V)
                d = ImageDraw.Draw(im)
                d.rectangle([0, H - 56, W, H], fill=(8, 10, 14))
                d.text((28, H - 42),
                       f"1/4 Polarized GRRT + EVPA | Illinois MAD a=0.94, i=17 deg, R_high={rhigh:.1f}  "
                       f"|  |m|_net={mn:.3f}  <|m|>={ma:.3f}  v_net={vn:+.4f}  |beta2|={b2a:.3f} ({b2p:+.1f} deg)",
                       fill=(235, 240, 245), font=font)
                if i == FRAMES_PER_SEG // 2:
                    previews[0] = im.copy()
                yield im.tobytes()
            shutil.rmtree(seg1_dir)

            # ---- Segment 2: Inclination Sweep 17 -> 78 deg ----
            seg2_dir = tmp_p / "seg2"
            seg2_dir.mkdir()
            b2 = seg2_dir / "jobs.batch"
            s2_items = []
            with open(b2, "w") as bf:
                for i in range(FRAMES_PER_SEG):
                    u = smooth(i / (FRAMES_PER_SEG - 1))
                    th = 17.0 + (78.0 - 17.0) * u
                    png_p = seg2_dir / f"f_{i:04d}.png"
                    pref = seg2_dir / f"st_{i:04d}"
                    s2_items.append((th, png_p, pref))
                    bf.write(
                        f'--nohud --nosky --runs 1 --disk-model grmhd --grmhd "{mad_ill}" '
                        f'--munit 1e25 --mbh 6.5e9 --nu-ghz 230 --grmhd-sigma-cut 1 --grmhd-rcap 60 '
                        f'--electrons rhigh --rhigh 20 --theta-e-min 0.3 '
                        f'--theta {th:.3f} --phi 0 --dist 1000 --fov 2.3994257002047 --w {W} --h {H} '
                        f'--prec float --tol 2e-5 --polarized --stokes-out "{pref}" --shot "{png_p}"\n'
                    )
            subprocess.run([str(BIN), "--batch", str(b2)], check=True, stdout=subprocess.DEVNULL)
            for i, (th, png_p, pref) in enumerate(s2_items):
                im = Image.open(png_p).convert("RGB")
                I, Q, U, V = [read_pfm_1ch(pathlib.Path(f"{pref}_{c}.pfm")) for c in ("I", "Q", "U", "V")]
                overlay_evpa(im, I, Q, U)
                mn, ma, vn, b2a, b2p = eht_metrics(I, Q, U, V)
                d = ImageDraw.Draw(im)
                d.rectangle([0, H - 56, W, H], fill=(8, 10, 14))
                d.text((28, H - 42),
                       f"2/4 Inclination Sweep + Doppler/Lensed EVPA | MAD a=0.94, theta={th:.1f} deg  "
                       f"|  |m|_net={mn:.3f}  <|m|>={ma:.3f}  |beta2|={b2a:.3f}",
                       fill=(235, 240, 245), font=font)
                if i == int(0.8 * FRAMES_PER_SEG):
                    previews[1] = im.copy()
                yield im.tobytes()
            shutil.rmtree(seg2_dir)

            # ---- Segment 3: 2x2 Quad Stokes Views (I+EVPA, |P|, V/I, |P|/I) ----
            seg3_dir = tmp_p / "seg3"
            seg3_dir.mkdir()
            b3 = seg3_dir / "jobs.batch"
            qw, qh = W // 2, H // 2
            s3_items = []
            with open(b3, "w") as bf:
                for i in range(FRAMES_PER_SEG):
                    u = i / (FRAMES_PER_SEG - 1)
                    phi = 90.0 * u
                    pI = seg3_dir / f"I_{i:04d}.png"
                    pP = seg3_dir / f"P_{i:04d}.png"
                    pV = seg3_dir / f"V_{i:04d}.png"
                    pm = seg3_dir / f"m_{i:04d}.png"
                    pref = seg3_dir / f"st_{i:04d}"
                    s3_items.append((phi, pI, pP, pV, pm, pref))
                    common = (
                        f'--nohud --nosky --runs 1 --disk-model grmhd --grmhd "{mad_ill}" '
                        f'--munit 1e25 --mbh 6.5e9 --nu-ghz 230 --grmhd-sigma-cut 1 --grmhd-rcap 60 '
                        f'--electrons rhigh --rhigh 20 --theta-e-min 0.3 '
                        f'--theta 50 --phi {phi:.3f} --dist 1000 --fov 2.3994257002047 --w {qw} --h {qh} '
                        f'--prec float --tol 2e-5'
                    )
                    bf.write(f'{common} --pol-view I --stokes-out "{pref}" --shot "{pI}"\n')
                    bf.write(f'{common} --pol-view P --shot "{pP}"\n')
                    bf.write(f'{common} --pol-view V --shot "{pV}"\n')
                    bf.write(f'{common} --pol-view m --shot "{pm}"\n')
            subprocess.run([str(BIN), "--batch", str(b3)], check=True, stdout=subprocess.DEVNULL)
            for i, (phi, pI, pP, pV, pm, pref) in enumerate(s3_items):
                canvas = Image.new("RGB", (W, H), (0, 0, 0))
                imI = Image.open(pI).convert("RGB")
                I, Q, U, _ = [read_pfm_1ch(pathlib.Path(f"{pref}_{c}.pfm")) for c in ("I", "Q", "U", "V")]
                overlay_evpa(imI, I, Q, U, gx=26, gy=15)
                panels_q = [
                    (0, 0, imI, "Stokes I (T_b) + EVPA"),
                    (qw, 0, Image.open(pP).convert("RGB"), "Linear Polarized Intensity |P| (T_b)"),
                    (0, qh, Image.open(pV).convert("RGB"), "Circular Polarization V/I (+red / -blue)"),
                    (qw, qh, Image.open(pm).convert("RGB"), "Linear Polarization Fraction |P|/I"),
                ]
                for px, py, pim, lbl in panels_q:
                    canvas.paste(pim, (px, py))
                    d = ImageDraw.Draw(canvas)
                    d.rectangle([px + 14, py + 12, px + 440, py + 44], fill=(8, 10, 14))
                    d.text((px + 22, py + 16), lbl, fill=(235, 240, 245), font=small_font)
                d = ImageDraw.Draw(canvas)
                d.line([(qw, 0), (qw, H)], fill=(50, 60, 75), width=2)
                d.line([(0, qh), (W, qh)], fill=(50, 60, 75), width=2)
                d.rectangle([0, H - 48, W, H], fill=(8, 10, 14))
                d.text((28, H - 38),
                       f"3/4 Full 4-Stokes Quad Split | MAD a=0.94, i=50 deg, phi={phi:.1f} deg | Phase 3 Matrix-Free FP32",
                       fill=(235, 240, 245), font=small_font)
                if i == FRAMES_PER_SEG // 2:
                    previews[2] = canvas.copy()
                yield canvas.tobytes()
            shutil.rmtree(seg3_dir)

            # ---- Segment 4: Own AthenaK MAD Evolution (dt = 2 M/frame, i=70 deg) ----
            seg4_dir = tmp_p / "seg4"
            seg4_dir.mkdir()
            b4 = seg4_dir / "jobs.batch"
            s4_items = []
            with open(b4, "w") as bf:
                for i, bgm_p in enumerate(mad_hi_files):
                    t_m = 10002.0 + 2.0 * i
                    png_p = seg4_dir / f"f_{i:04d}.png"
                    pref = seg4_dir / f"st_{i:04d}"
                    s4_items.append((t_m, png_p, pref))
                    bf.write(
                        f'--nohud --nosky --runs 1 --disk-model grmhd --grmhd "{bgm_p}" '
                        f'--munit 8.589e24 --mbh 6.5e9 --nu-ghz 230 --grmhd-sigma-cut 1 --grmhd-rcap 60 '
                        f'--electrons rhigh --rhigh 20 --theta-e-min 0.3 '
                        f'--theta 70 --phi 25 --dist 1000 --fov 2.3994257002047 --w {W} --h {H} '
                        f'--prec float --tol 2e-5 --polarized --stokes-out "{pref}" --shot "{png_p}"\n'
                    )
            subprocess.run([str(BIN), "--batch", str(b4)], check=True, stdout=subprocess.DEVNULL)
            for i, (t_m, png_p, pref) in enumerate(s4_items):
                im = Image.open(png_p).convert("RGB")
                I, Q, U, V = [read_pfm_1ch(pathlib.Path(f"{pref}_{c}.pfm")) for c in ("I", "Q", "U", "V")]
                overlay_evpa(im, I, Q, U)
                mn, ma, vn, b2a, _ = eht_metrics(I, Q, U, V)
                d = ImageDraw.Draw(im)
                d.rectangle([0, H - 56, W, H], fill=(8, 10, 14))
                d.text((28, H - 42),
                       f"4/4 Own AthenaK MAD Evolution (t={t_m:.0f} M, i=70 deg)  "
                       f"|  |m|_net={mn:.3f}  <|m|>={ma:.3f}  |beta2|={b2a:.3f}  |  FP32 Polaris + EVPA",
                       fill=(235, 240, 245), font=font)
                if i == FRAMES_PER_SEG // 2:
                    previews[3] = im.copy()
                yield im.tobytes()
            shutil.rmtree(seg4_dir)

    out_mp4 = OUT_DIR / "polarized_evpa_1080p.mp4"
    encode_nvenc(ffmpeg_bin, out_mp4, frame_generator())

    # Contact sheet preview
    sheet = Image.new("RGB", (W, H), (10, 12, 16))
    for k, pm in previews.items():
        r = pm.resize((W // 2, H // 2), Image.Resampling.LANCZOS)
        sheet.paste(r, ((k % 2) * (W // 2), (k // 2) * (H // 2)))
    sheet_p = OUT_DIR / "preview_contact_sheet.png"
    sheet.save(sheet_p)

    pr = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,profile,width,height,pix_fmt,nb_frames",
        "-of", "default=noprint_wrappers=1", str(out_mp4),
    ], check=True, capture_output=True, text=True)
    print(f"wrote {out_mp4} and {sheet_p} in {time.monotonic() - t0:.1f} s")
    print(pr.stdout.strip())


if __name__ == "__main__":
    main()
