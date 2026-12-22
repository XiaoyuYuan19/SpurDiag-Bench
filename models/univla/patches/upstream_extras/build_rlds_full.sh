#!/bin/bash
cd ${SPURDIAG_ROOT}/backbone/univla/rlds_builders/spurdiag_oracle_no_noops
export TFDS_DATA_DIR=${SPURDIAG_ROOT}/datasets/tfds
unset SPURDIAG_N_LIMIT
rm -rf ${SPURDIAG_ROOT}/datasets/tfds/spurdiag_oracle_no_noops
date; time ../../.venv-rlds/bin/tfds build --data_dir=$TFDS_DATA_DIR 2>&1 | tail -30
echo "[RLDS_FULL_DONE]"; date
