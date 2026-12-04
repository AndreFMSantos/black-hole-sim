#!/usr/bin/env bash
# Run on the Mac. Renders, on a machine with an NVIDIA GPU, the CUDA reference images of features ported to Metal, copies them back and compares them.
#   code/tools/make_metal_refs.sh USER@HOST REMOTE_REPO [SET...]     REMOTE_REPO: the black-hole-sim folder there, with v4_0-metric-api built in code/build
# Default sets: grmhd_optical gridless. Re-run it when the CUDA code of those features changes; the references are committed and ctest checks against them.
set -euo pipefail
[ $# -ge 2 ] || { sed -n '2,4p' "$0"; exit 1; }
HOST=$1; REMOTE=$2; shift 2
SETS=("$@"); [ ${#SETS[@]} -gt 0 ] || SETS=(grmhd_optical gridless)
CODE="$(cd "$(dirname "$0")/.." && pwd)"
APP="$CODE/build/apps/v4_0-metric-api-metal/v4_0-metric-api-metal"
TMP=$(ssh "$HOST" 'mktemp -d /tmp/bhs-refs.XXXXXX')
trap 'ssh "$HOST" "rm -rf $TMP"' EXIT
ssh "$HOST" "mkdir -p $TMP/code/tests && ln -s '$REMOTE/data' $TMP/data"
scp -q "$CODE/tests/metal_features.py" "$HOST:$TMP/code/tests/"
rc=0
for s in "${SETS[@]}"; do
  ssh "$HOST" "cd '$REMOTE/code' && uv run --quiet --with pillow --with numpy python -I $TMP/code/tests/metal_features.py make $s '$REMOTE/code/build/apps/v4_0-metric-api/v4_0-metric-api' $TMP/$s"
  mkdir -p "$CODE/tests/golden/metal_features/$s"
  scp -q "$HOST:$TMP/$s/*.png" "$CODE/tests/golden/metal_features/$s/"
  uv run --quiet --with pillow --with numpy python -I "$CODE/tests/metal_features.py" check "$s" "$APP" || rc=1
done
exit $rc
