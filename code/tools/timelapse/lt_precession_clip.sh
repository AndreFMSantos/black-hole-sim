#!/usr/bin/env bash
# Lense-Thirring precession clip: our tilted SANE run (AthenaK, 15 deg tilt, a = 0.9375) at Sgr A* scale, one frame per dump (every 20 M), 230 GHz, i = 60 deg.
# Resumable: frames that exist are skipped; each dump is converted to a temporary .bgm and deleted. Needs the raw dumps in data/athenak/run_tilt15/bin (not in the public repo).
# Usage: tools/timelapse/lt_precession_clip.sh [out_dir]   (GPU: do not run in parallel with a video render)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../../.." && pwd); OUT=${1:-$ROOT/data/lt_precession}; mkdir -p "$OUT/frames3"
START=12  # dumps 0-11 (t < 240 M) are black: the torus has not reached the horizon yet
FOV=20    # 16 cut the plume at the top and bottom edges in the last frames
EXE=$ROOT/code/build/apps/v4_0-metric-api/v4_0-metric-api; BIN=$ROOT/data/athenak/run_tilt15/bin; TMP=$OUT/tmp.bgm
for i in $(seq $START 500); do
  f=$OUT/frames3/f_$(printf %04d $((i - START))).png; [ -s "$f" ] && continue
  nice -n 10 uv run --with h5py --with numpy python -I $ROOT/code/tools/convert_athenak.py $(printf "$BIN/torus.mhd_w_bcc.%05d.bin" $i) "$TMP" --a 0.9375 > /dev/null 2>&1
  $EXE --nosky --grmhd "$TMP" --disk-model grmhd --electrons rhigh --rhigh 20 --munit 1.43335e20 --emission dexter --theta-e-min 0 --grmhd-sigma-cut 1 --grmhd-rcap 100 --mbh 4.3e6 \
       --dist 150 --fov $FOV --theta 60 --width 1920 --height 1080 --prec float --samples 8 --shot "$f" > /dev/null 2>&1
done
rm -f "$TMP"
# caption: frame n is dump n+12 = 20 (n+12) M; Sgr A* (4.3e6 Msun): 1 M = 21.16 s, so a frame is 0.1176 h
FONT=/usr/share/fonts/noto/NotoSans-Regular.ttf
ffmpeg -y -loglevel error -framerate 30 -i "$OUT/frames3/f_%04d.png" -vf "drawtext=fontfile=$FONT:expansion=normal:text='t = %{eif\\:(n+12)*20\\:d} M   (%{eif\\:(n+12)*0.11756\\:d} h at Sgr A*)   tilted SANE, a = 0.9375, i = 60 deg, 230 GHz':fontcolor=white:fontsize=34:x=40:y=h-80:box=1:boxcolor=black@0.45:boxborderw=12,format=yuv420p" -c:v libx264 -crf 14 "$OUT/lt_precession.mp4"
echo done
