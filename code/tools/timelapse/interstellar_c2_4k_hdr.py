#!/usr/bin/env python3
"""Render Vertente A + C2 Combined 4K HDR10 30s Slow-Orbit Showcase.

Combines:
  - Vertente A: 3D domain-warped, self-shadowed filamentary Interstellar disk (--disk-filaments)
  - Vertente C2: Horizon-sink-fixed 524k GPU GR-SPH colliding shock-heated clouds (--sph-debris)

Produces:
  - data/interstellar_c2_4k/preview_frame.png             (1920x1080 visual check)
  - data/interstellar_c2_4k/interstellar_c2_4k_hdr.mp4    (3840x2160, 30s @ 30fps, HEVC Main 10 BT.2020/PQ)
  - data/interstellar_c2_4k/preview_contact_sheet.png     (2x2 verification sheet)
"""
import argparse
import pathlib
import subprocess
import tempfile
import time

from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
BIN = ROOT / "code" / "build" / "apps" / "v4_0-metric-api" / "v4_0-metric-api"
SPH_BIN = ROOT / "code" / "build" / "apps" / "v4_0-rtx5080-lab" / "v4_0-grsph-lab"
OUT_DIR = DATA / "interstellar_c2_4k"
SPH_DIR = OUT_DIR / "sph_dumps"

W, H = 3840, 2160
FPS = 30
N_FRAMES = 900  # 30.0 s @ 30 fps


def smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def lerp(a: float, b: float, u: float) -> float:
    return a + (b - a) * u


def run_sph_sim() -> list[pathlib.Path]:
    SPH_DIR.mkdir(parents=True, exist_ok=True)
    existing = sorted(SPH_DIR.glob("sph_*.bin"))
    if len(existing) >= 90:
        print(f"[sph] reusing {len(existing)} snapshots in {SPH_DIR}", flush=True)
        return existing
    cmd = [
        str(SPH_BIN),
        "--n", "524288",
        "--steps", "1800",
        "--dump-dir", str(SPH_DIR),
        "--dump-every", "20",
    ]
    t0 = time.monotonic()
    subprocess.run(cmd, check=True)
    snaps = sorted(SPH_DIR.glob("sph_*.bin"))
    print(f"[sph] generated {len(snaps)} snapshots in {time.monotonic() - t0:.1f}s", flush=True)
    return snaps


def base_args(w: int, h: int, samples: int, hdr: bool, sph_path: pathlib.Path) -> list[str]:
    args = [
        "--preset", "cinematic2",
        "--hr", "0.016", "--tau", "2.3", "--flare", "0.10", "--vol-sub", "8",
        "--disk-filaments", "1.25",
        "--disk-rings", "0.40,10,0.22",
        "--disk-arms", "2,18,0.28,14",
        "--rout", "19", "--edge-soft", "0.06",
        "--glare", "0.04",
        "--a", "0.9", "--exposure", "1.75",
        "--sph-debris", str(sph_path),
        "--debris-gain", "0.00022",
        "--debris-radius", "0.14",
        "--w", str(w), "--h", str(h),
        "--prec", "float", "--adaptive", "--samples", str(samples),
        "--nohud",
    ]
    if hdr:
        args.extend(["--hdr10", "1000"])
    return args


def render_preview(snaps: list[pathlib.Path]) -> pathlib.Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    preview = OUT_DIR / "preview_frame.png"
    snap = snaps[min(len(snaps) - 1, 50)]  # t = 50 M peak shock wave
    cmd = [
        str(BIN),
        *base_args(1920, 1080, 16, hdr=False, sph_path=snap),
        "--theta", "81.0", "--phi", "35.0", "--dist", "44.0", "--fov", "32.0", "--time", "18.0",
        "--shot", str(preview),
    ]
    t0 = time.monotonic()
    subprocess.run(cmd, check=True)
    print(f"[preview] rendered {preview} in {time.monotonic() - t0:.1f}s", flush=True)
    return preview


def render_4k_hdr(snaps: list[pathlib.Path]) -> pathlib.Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_mp4 = OUT_DIR / "interstellar_c2_4k_hdr.mp4"
    preview_sheet = OUT_DIR / "preview_contact_sheet.png"

    # Use snapshots from t=20 M (idx 20) to t=89 M (last) so colliding clouds evolve smoothly
    active_snaps = snaps[20:] if len(snaps) > 25 else snaps

    with tempfile.TemporaryDirectory(prefix="bhs_c2_4k_") as tmp_str:
        tmp = pathlib.Path(tmp_str)
        batch_path = tmp / "batch.txt"
        lines = []
        frame_paths = []
        for i in range(N_FRAMES):
            u = i / max(1, N_FRAMES - 1)
            # Slow, cinematic 30s orbit around the black hole
            phi = 120.0 * smoothstep(u)
            if u < 0.5:
                s = smoothstep(u / 0.5)
                theta = lerp(84.0, 77.5, s)
                dist = lerp(49.0, 41.0, s)
            else:
                s = smoothstep((u - 0.5) / 0.5)
                theta = lerp(77.5, 83.0, s)
                dist = lerp(41.0, 46.5, s)
            fov = 32.0
            t_disk = 45.0 * u
            snap_idx = min(len(active_snaps) - 1, int(u * (len(active_snaps) - 1)))
            fp = tmp / f"frame_{i:04d}.png"
            frame_paths.append(fp)
            args = [
                *base_args(W, H, 8, hdr=True, sph_path=active_snaps[snap_idx]),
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview-only", action="store_true")
    args = ap.parse_args()
    snaps = run_sph_sim()
    render_preview(snaps)
    if not args.preview_only:
        render_4k_hdr(snaps)
