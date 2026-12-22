#!/bin/bash
# Register spurdiag_basket_no_noops in official openvla-oft oxe tables.
# Same three edits as backbone/openvla (exp35). Idempotent.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OXE="$ROOT/backbone/openvla-oft/prismatic/vla/datasets/rlds/oxe"
test -d "$OXE"

insert_after() {
  # $1 file, $2 marker_line_contains, $3 block to insert if missing
  local f="$1" needle="$2" block="$3"
  if grep -q 'spurdiag_basket_no_noops' "$f"; then
    echo "already registered: $f"
    return
  fi
  python3 - "$f" "$needle" "$block" <<'PY'
import sys
path, needle, block = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(path).read()
if needle not in text:
    raise SystemExit(f"marker not found in {path}: {needle!r}")
# insert block immediately before the first LIBERO official mix/config that follows our needle
idx = text.find(needle)
# find start of that line
line_start = text.rfind("\n", 0, idx) + 1
text = text[:line_start] + block + text[line_start:]
open(path, "w").write(text)
print("patched", path)
PY
}

insert_after "$OXE/configs.py" '"libero_spatial_no_noops"' \
'    "spurdiag_basket_no_noops": {
        "image_obs_keys": {"primary": "image", "secondary": None, "wrist": "wrist_image"},
        "depth_obs_keys": {"primary": None, "secondary": None, "wrist": None},
        "state_obs_keys": ["EEF_state", "gripper_state"],
        "state_encoding": StateEncoding.POS_EULER,
        "action_encoding": ActionEncoding.EEF_POS,
    },
'

insert_after "$OXE/mixtures.py" '"libero_spatial_no_noops"' \
'    "spurdiag_basket_no_noops": [
        ("spurdiag_basket_no_noops", 1.0),
    ],
'

insert_after "$OXE/transforms.py" '"libero_spatial_no_noops"' \
'    "spurdiag_basket_no_noops": libero_dataset_transform,
'

echo "oxe register done"
