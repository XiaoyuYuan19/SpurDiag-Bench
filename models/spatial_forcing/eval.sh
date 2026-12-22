#!/bin/bash
# Spatial-Forcing: 180 layouts x 6 instructions. This wrapper calls the paper's launcher unchanged;
# it is being replaced by `python -m spurdiag.runner --model spatial_forcing`.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
: "${SPURDIAG_ROOT:?source env.sh first}"
echo "See $HERE/legacy/run_sr180.sbatch for the exact command used in the paper;"
echo "its cluster-specific paths are being replaced by env.sh variables (docs/RELEASE_TODO.md)."
exit 1
