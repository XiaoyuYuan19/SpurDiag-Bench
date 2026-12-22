#!/bin/bash
cd /scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/univla/rlds_builders/spurdiag_oracle_no_noops
export TFDS_DATA_DIR=/scratch/project_2019711/xyuan/SpurDiag-Bench/datasets/tfds
unset SPURDIAG_N_LIMIT
rm -rf /scratch/project_2019711/xyuan/SpurDiag-Bench/datasets/tfds/spurdiag_oracle_no_noops
date; time ../../.venv-rlds/bin/tfds build --data_dir=$TFDS_DATA_DIR 2>&1 | tail -30
echo "[RLDS_FULL_DONE]"; date
