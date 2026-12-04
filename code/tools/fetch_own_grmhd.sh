#!/usr/bin/env bash
# Downloads our own converted GRMHD snapshot (AthenaK SANE run, a = +0.94, t = 8000, 151 MB, .bgm) from the GitHub Release `data-v1`
# into ${BHS_DATA:-<repo>/data}/bgm/. Idempotent: if the file exists with the right sha256, it does nothing. The .bgm does not go to Git.
# The asset is published as SANE_own_a0.94_t8000.bgm (GitHub rewrites "+" in asset names) and saved locally as SANE_own_a+0.94_t8000.bgm.
set -euo pipefail
URL="https://github.com/AndreFMSantos/black-hole-sim/releases/download/data-v1/SANE_own_a0.94_t8000.bgm"
SHA="23b64915babb84174a8818dd6109eb41e73885c52e4bd05aa68e0978684de258"
DIR="${BHS_DATA:-$(cd "$(dirname "$0")/../.." && pwd)/data}/bgm"
OUT="$DIR/SANE_own_a+0.94_t8000.bgm"
sum() { if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }
mkdir -p "$DIR"
if [ -f "$OUT" ] && [ "$(sum "$OUT")" = "$SHA" ]; then echo "ok: $OUT already exists and the sha256 matches"; exit 0; fi
curl -fL --retry 3 -o "$OUT.part" "$URL"
if [ "$(sum "$OUT.part")" != "$SHA" ]; then echo "sha256 does NOT match, deleting" >&2; rm -f "$OUT.part"; exit 1; fi
mv "$OUT.part" "$OUT"
echo "downloaded and verified: $OUT"
