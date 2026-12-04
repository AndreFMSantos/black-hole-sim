#!/usr/bin/env python3
"""Render Track A: 3D Volumetric Filamentary Interstellar-style Thin Disk in 4K HDR10.

Produces:
  - data/interstellar_3d/interstellar_3d_hero_4k.png  (3840x2160, 64 spp, df64-mixed --adaptive)
  - data/interstellar_3d/interstellar_3d_4k_hdr.mp4   (3840x2160, 30 s @ 30 fps, HEVC Main 10 BT.2020/PQ)
  - data/interstellar_3d/preview_contact_sheet.png    (2x2 visual verification sheet)

Usage:
  uv run --quiet --with numpy --with pillow python -I code/tools/timelapse/interstellar_3d_hd.py
"""
import pathlib
import subprocess
import tempfile
import time

from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
BIN = ROOT / "code" / "build" / "apps" / "v4_0-metric-api" / "v4_0-metric-api"
OUT_DIR = DATA / "interstellar_3d"

W, H = 3840, 2160
FPS = 30
N_FRAMES = 900  # 30.0 s @ 30 fps


def smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def lerp(a: float, b: float, u: float) -> float:
    return a + (b - a) * u


def disk_args(prec: str, samples: int, hdr: bool) -> list[str]:
    args = [
        "--preset", "cinematic2",
        "--hr", "0.015", "--tau", "2.2", "--flare", "0.10", "--vol-sub", "8",
        "--disk-filaments", "1.15",
        "--disk-rings", "0.45,10,0.25",
        "--disk-arms", "2,18,0.3,14",
        "--rout", "18", "--edge-soft", "0.06",
        "--glare", "0.04",
        "--a", "0.6", "--exposure", "1.8",
        "--w", str(W), "--h", str(H),
        "--prec", prec, "--adaptive", "--samples", str(samples),
        "--nohud",
    ]
    if hdr:
        args.extend(["--hdr10", "1000"])
    return args


def render_hero_still() -> pathlib.Path:
    hero = OUT_DIR / "interstellar_3d_hero_4k.png"
    cmd = [
        str(BIN),
        *disk_args("df64-mixed", 64, hdr=False),
        "--theta", "85", "--dist", "48", "--fov", "32", "--time", "12.0",
        "--shot", str(hero),
    ]
    t0 = time.monotonic()
    subprocess.run(cmd, check=True)
    print(f"[hero] rendered {hero} in {time.monotonic() - t0:.1f}s", flush=True)
    return hero


def render_4k_hdr_clip() -> pathlib.Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_mp4 = OUT_DIR / "interstellar_3d_4k_hdr.mp4"
    preview_sheet = OUT_DIR / "preview_contact_sheet.png"

    with tempfile.TemporaryDirectory(prefix="bhs_interstellar_3d_") as tmp_str:
        tmp = pathlib.Path(tmp_str)
        batch_path = tmp / "batch.txt"
        lines = []
        frame_paths = []
        for i in range(N_FRAMES):
            u = i / max(1, N_FRAMES - 1)
            if u < 0.5:
                s = smoothstep(u / 0.5)
                theta = lerp(86.0, 76.0, s)
                dist = lerp(50.0, 38.0, s)
                fov = lerp(31.0, 34.0, s)
            else:
                s = smoothstep((u - 0.5) / 0.5)
                theta = lerp(76.0, 84.5, s)
                dist = lerp(38.0, 47.0, s)
                fov = lerp(34.0, 32.0, s)
            phi = 75.0 * smoothstep(u)
            t_disk = 45.0 * u
            fp = tmp / f"frame_{i:04d}.png"
            frame_paths.append(fp)
            args = [
                *disk_args("float", 8, hdr=True),
                "--theta", f"{theta:.4f}",
                "--phi", f"{phi:.4f}",
                "--dist", f"{dist:.4f}",
                "--fov", f"{fov:.4f}",
                "--time", f"{t_disk:.4f}",
                "--shot", str(fp),
            ]
            lines.append(" ".join(args))

        batch_path.write_text("\n".join(lines) + "\n")
        print(f"[clip] launching persistent --batch ({N_FRAMES} frames @ {W}x{H}, HDR10)...", flush=True)
        t0 = time.monotonic()
        subprocess.run([str(BIN), "--batch", str(batch_path)], check=True)
        dt_render = time.monotonic() - t0
        print(f"[clip] batch render complete in {dt_render:.1f}s ({dt_render / N_FRAMES:.3f}s/frame)", flush=True)

        picks = [0, N_FRAMES // 3, (2 * N_FRAMES) // 3, N_FRAMES - 1]
        sheet = Image.new("RGB", (1920, 1080))
        for idx, fi in enumerate(picks):
            im = Image.open(frame_paths[fi]).convert("RGB").resize((960, 540), Image.Resampling.LANCZOS)
            sheet.paste(im, ((idx % 2) * 960, (idx // 2) * 540))
        sheet.save(preview_sheet)
        print(f"[clip] saved preview sheet -> {preview_sheet}", flush=True)

        vf = (
            "zscale=rin=full:min=2020_ncl:tin=smpte2084:pin=bt2020:r=tv:m=2020_ncl:t=smpte2084:p=bt2020,"
            "format=yuv420p10le"
        )
        t1 = time.monotonic()
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-framerate", str(FPS),
            "-i", str(tmp / "frame_%04d.png"),
            "-vf", vf,
            "-c:v", "hevc_nvenc", "-profile:v", "main10", "-preset", "p5", "-rc", "vbr", "-cq", "18",
            "-pix_fmt", "yuv420p10le",
            "-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc",
            "-color_range", "tv", "-tag:v", "hvc1",
            str(out_mp4),
        ], check=True)
        print(f"[clip] NVENC Main 10 encode done in {time.monotonic() - t1:.1f}s -> {out_mp4}", flush=True)
    return out_mp4


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    render_hero_still()
    render_4k_hdr_clip()
