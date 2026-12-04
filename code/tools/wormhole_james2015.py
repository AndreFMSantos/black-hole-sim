#!/usr/bin/env python3
"""Render & composite James+2015 AJP Figs. 7 & 9 Dneg wormhole parameter sweep.

Usage:
  uv run --quiet --with pillow python -I code/tools/wormhole_james2015.py
"""
import math
import pathlib
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parents[2]
BIN = ROOT / "code" / "build" / "apps" / "v4_0-metric-api" / "v4_0-metric-api"
SKY1 = ROOT / "assets" / "sky" / "starmap_2020_8k.exr"
SKY2 = ROOT / "assets" / "sky" / "wise" / "wise_8k.exr"
OUT_DIR = ROOT / "data" / "wormhole_james2015"
FONT_PATH = "/usr/share/fonts/noto/NotoSans-Regular.ttf"


def wh_r(rho: float, a: float, M: float, l: float) -> float:
    al = abs(l)
    if al <= a:
        return rho
    x = 2.0 * (al - a) / (math.pi * M)
    return rho + M * (x * math.atan(x) - 0.5 * math.log(1.0 + x * x))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panels = [
        ("Fig 7a: 2a/rho = 0.01 (W = 0.05)", 1.0, 0.005, 0.05),
        ("Fig 7b: 2a/rho = 1.0  (W = 0.05)", 1.0, 0.5,   0.05),
        ("Fig 7c: 2a/rho = 10.0 (W = 0.05)", 1.0, 5.0,   0.05),
        ("Fig 9a: W/rho  = 0.014 (2a = 1.0)", 1.0, 0.5,   0.014),
        ("Fig 9b: W/rho  = 0.43  (2a = 1.0)", 1.0, 0.5,   0.43),
    ]
    w, h, fov = 640, 640, 35.0
    tan_half = math.tan(0.5 * math.radians(fov))

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = pathlib.Path(tmp)
        batch = tmp_p / "jobs.batch"
        imgs = []
        with open(batch, "w") as bf:
            for idx, (title, rho, a, W) in enumerate(panels):
                M = W / 1.42953
                lc = 6.25 * rho + a
                png_p = OUT_DIR / f"panel_{idx}.png"
                imgs.append((title, rho, a, W, M, lc, png_p))
                bf.write(
                    f'--nohud --runs 1 --w {w} --h {h} --samples 4 --prec float --tol 2e-5 '
                    f'--fov {fov} --theta 90 --phi 0 --exposure 2 --sky-exposure 2.5 '
                    f'--wormhole {rho},{a},{M:.8f} --wh-l {lc:.6f} --shot "{png_p}"\n'
                )
        subprocess.run([str(BIN), "--batch", str(batch), "--sky", str(SKY1), "--sky2", str(SKY2)], check=True)

    # Composite 3x2 sheet with exact alpha_crit circle marker and labels
    cols, rows = 3, 2
    pad, cap_h = 20, 44
    sheet = Image.new("RGB", (cols * w + (cols + 1) * pad, rows * (h + cap_h) + (rows + 1) * pad), (12, 14, 18))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(FONT_PATH, 18) if pathlib.Path(FONT_PATH).exists() else ImageFont.load_default()

    for idx, (title, rho, a, W, M, lc, png_p) in enumerate(imgs):
        c, r = idx % cols, idx // cols
        x0 = pad + c * (w + pad)
        y0 = pad + r * (h + cap_h + pad)
        im = Image.open(png_p).convert("RGB")
        # Draw dashed critical throat circle r_px corresponding to alpha_crit
        rc = wh_r(rho, a, M, lc)
        ac = math.asin(rho / rc)
        r_px = (math.tan(ac) / tan_half) * (0.5 * w)
        idraw = ImageDraw.Draw(im)
        cx, cy = 0.5 * w, 0.5 * h
        for deg in range(0, 360, 8):
            t0, t1 = math.radians(deg), math.radians(deg + 4)
            idraw.line([(cx + r_px * math.cos(t0), cy + r_px * math.sin(t0)),
                        (cx + r_px * math.cos(t1), cy + r_px * math.sin(t1))], fill=(90, 220, 255), width=2)
        sheet.paste(im, (x0, y0))
        label = f"{title} | l_c={lc:.2f}, alpha_crit={math.degrees(ac):.2f} deg"
        draw.text((x0 + 4, y0 + h + 8), label, fill=(230, 235, 240), font=font)

    # Info box in slot 6
    x0 = pad + 2 * (w + pad)
    y0 = pad + 1 * (h + cap_h + pad)
    draw.rectangle([x0, y0, x0 + w, y0 + h], fill=(18, 22, 28), outline=(50, 60, 75))
    info = [
        "James, von Tunzelmann, Franklin & Thorne (2015)",
        "Am. J. Phys. 83, 486 — Figs. 7 & 9 Reproduction",
        "",
        "Metric: Dneg (Ellis-smoothed cylinder, W = 1.42953 M)",
        "Camera: static at l_c = 6.25 rho + a, FOV = 35 deg",
        "Cyan dashed circle: analytic alpha_crit = asin(rho / r(l_c))",
        "Main sky: NASA SVS 8K | Far sky (--sky2): WISE IR 8K",
    ]
    for k, ln in enumerate(info):
        draw.text((x0 + 24, y0 + 180 + k * 34), ln, fill=(200, 215, 230), font=font)

    out_path = OUT_DIR / "james2015_figs7_9.png"
    sheet.save(out_path)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
