#!/usr/bin/env python3
"""Convert AthenaK H/r~0.10 dumps (t=500..1000 M) and render Track B 4K HDR10 showcase.

Produces:
  - data/thin_hr01_showcase/thin_hr01_hero_4k.png     (3840x2160, 16 spp, --adaptive, t=1000M)
  - data/thin_hr01_showcase/thin_hr01_4k_hdr.mp4      (3840x2160, 20 s @ 30 fps, HEVC Main 10 BT.2020/PQ)
  - data/thin_hr01_showcase/preview_contact_sheet.png (2x2 visual verification sheet)

Usage:
  uv run --quiet --with h5py --with numpy --with pillow python -I code/tools/timelapse/thin_grmhd_hd.py
"""
import pathlib
import subprocess
import sys
import tempfile
import time

from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
BIN = ROOT / "code" / "build" / "apps" / "v4_0-metric-api" / "v4_0-metric-api"
RAW_DIR = DATA / "athenak" / "run_thin_hr01_prod" / "bin"
BGM_DIR = DATA / "bgm" / "thin_hr01"
HERO_BGM = DATA / "bgm" / "THIN_hr01_t1000.bgm"
OUT_DIR = DATA / "thin_hr01_showcase"

sys.path.insert(0, str(ROOT / "code" / "tools"))
import convert_athenak  # noqa: E402

W, H = 3840, 2160
FPS = 30
IDX_START, IDX_END = 25, 50  # t = 500..1000 M (26 dumps, dt = 20 M)
N_FRAMES = 600               # 20.0 s @ 30 fps


def smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def lerp(a: float, b: float, u: float) -> float:
    return a + (b - a) * u


def ensure_bgms() -> list[pathlib.Path]:
    BGM_DIR.mkdir(parents=True, exist_ok=True)
    bgms = []
    for idx in range(IDX_START, IDX_END + 1):
        bin_p = RAW_DIR / f"thin_hr01.mhd_w_bcc.{idx:05d}.bin"
        bgm_p = BGM_DIR / f"thin_hr01_{idx:05d}.bgm"
        if not bgm_p.exists():
            convert_athenak.convert(str(bin_p), str(bgm_p), a=0.9375, n=(192, 128, 128), rin=1.4, rout=100.0, hslope=1.0)
        bgms.append(bgm_p)
    return bgms


def common_args(samples: int, hdr: bool) -> list[str]:
    args = [
        "--disk-model", "grmhd",
        "--mbh", "4.15e6", "--munit", "8.0e18",
        "--electrons", "rhigh", "--rhigh", "1",
        "--tb-range", "7.5,11", "--grmhd-sigma-cut", "1",
        "--a", "0.9375",
        "--w", str(W), "--h", str(H),
        "--prec", "float", "--adaptive", "--samples", str(samples),
        "--nohud",
    ]
    if hdr:
        args.extend(["--hdr10", "1000"])
    return args


def render_hero() -> pathlib.Path:
    hero = OUT_DIR / "thin_hr01_hero_4k.png"
    cmd = [
        str(BIN),
        *common_args(16, hdr=False),
        "--grmhd", str(HERO_BGM),
        "--theta", "79", "--phi", "15", "--dist", "35", "--fov", "28",
        "--shot", str(hero),
    ]
    t0 = time.monotonic()
    subprocess.run(cmd, check=True)
    print(f"[hero] rendered {hero} in {time.monotonic() - t0:.1f}s", flush=True)
    return hero


def render_clip(bgms: list[pathlib.Path]) -> pathlib.Path:
    out_mp4 = OUT_DIR / "thin_hr01_4k_hdr.mp4"
    preview_sheet = OUT_DIR / "preview_contact_sheet.png"
    n_seg = len(bgms) - 1

    with tempfile.TemporaryDirectory(prefix="bhs_thin_hr01_") as tmp_str:
        tmp = pathlib.Path(tmp_str)
        batch_path = tmp / "batch.txt"
        lines = []
        frame_paths = []
        for i in range(N_FRAMES):
            u = i / max(1, N_FRAMES - 1)
            pos = min(n_seg - 1e-6, u * n_seg)
            k = int(pos)
            tau = pos - k
            if u < 0.5:
                s = smoothstep(u / 0.5)
                theta = lerp(82.5, 71.0, s)
                dist = lerp(38.0, 31.0, s)
            else:
                s = smoothstep((u - 0.5) / 0.5)
                theta = lerp(71.0, 78.5, s)
                dist = lerp(31.0, 35.0, s)
            phi = 65.0 * smoothstep(u)
            fp = tmp / f"frame_{i:04d}.png"
            frame_paths.append(fp)
            args = [
                *common_args(4, hdr=True),
                "--grmhd", str(bgms[k]),
                "--grmhd-next", str(bgms[k + 1]),
                "--grmhd-tau", f"{tau:.6f}",
                "--grmhd-dt", "20.0",
                "--theta", f"{theta:.4f}",
                "--phi", f"{phi:.4f}",
                "--dist", f"{dist:.4f}",
                "--fov", "28",
                "--shot", str(fp),
            ]
            lines.append(" ".join(args))

        batch_path.write_text("\n".join(lines) + "\n")
        print(f"[clip] launching --batch ({N_FRAMES} frames @ {W}x{H}, HDR10)...", flush=True)
        t0 = time.monotonic()
        subprocess.run([str(BIN), "--batch", str(batch_path)], check=True)
        dt = time.monotonic() - t0
        print(f"[clip] batch complete in {dt:.1f}s ({dt / N_FRAMES:.3f}s/frame)", flush=True)

        picks = [0, N_FRAMES // 3, (2 * N_FRAMES) // 3, N_FRAMES - 1]
        sheet = Image.new("RGB", (1920, 1080))
        for idx, fi in enumerate(picks):
            im = Image.open(frame_paths[fi]).convert("RGB").resize((960, 540), Image.Resampling.LANCZOS)
            sheet.paste(im, ((idx % 2) * 960, (idx // 2) * 540))
        sheet.save(preview_sheet)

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
    bgms = ensure_bgms()
    render_hero()
    render_clip(bgms)
