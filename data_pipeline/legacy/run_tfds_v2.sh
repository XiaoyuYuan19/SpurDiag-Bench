#!/bin/bash
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=2:00:00
#SBATCH --job-name=tfdsv2
#SBATCH --output=${SPURDIAG_ROOT}/backbone/univla/dllogs/build_rlds_v2.log
set -e
cd ${SPURDIAG_ROOT}/backbone/univla/rlds_builders/spurdiag_basket_no_noops
export TFDS_DATA_DIR=${SPURDIAG_ROOT}/datasets/tfds_v2   # separate dir: TFDS resolves "latest version", so never mix v1/v2 in one tree
# per_object must not exceed the smallest per-object yield
export SPURDIAG_PER_OBJECT=$(${SPURDIAG_ROOT}/backbone/mimicgen_env/.venv/bin/python - << PYX
import glob, os, collections
c = collections.Counter()
for f in glob.glob("${SPURDIAG_ROOT}/data/demos_basket_v2/ep_*.npz"):
    c[os.path.basename(f).split("__")[1]] += 1
print(min(c.values()) if len(c) == 6 else 0)
PYX
)
echo "per_object=$SPURDIAG_PER_OBJECT"
export SPURDIAG_DEMO_GLOB=${SPURDIAG_ROOT}/data/demos_basket_v2/*.npz
export SPURDIAG_VERSION=1.2.0
unset SPURDIAG_N_LIMIT
date; echo "[TFDS v2] building spurdiag_basket_no_noops/1.2.0 (v2 MimicGen+DART, per_object=300)"
../../.venv-rlds/bin/tfds build --data_dir=$TFDS_DATA_DIR 2>&1 | tail -40
echo "[RLDS_v2_DONE]"; date
ls -la $TFDS_DATA_DIR/spurdiag_basket_no_noops/
