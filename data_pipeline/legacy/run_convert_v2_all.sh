#!/bin/bash
#SBATCH --account=project_2019711
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:4
#SBATCH --cpus-per-task=72
#SBATCH --mem=868344M
#SBATCH --time=3:00:00
#SBATCH --job-name=convv2
#SBATCH --output=/scratch/project_2019711/xyuan/SpurDiag-Bench/experiments/22_1_basket_fix/logs/convv2_%j.log
set -e
SB=/scratch/project_2019711/xyuan/SpurDiag-Bench
cd $SB/experiments/22_1_basket_fix

# per_object has to be <= the smallest per-object yield or convert_basket22.py aborts
PO=$($SB/backbone/mimicgen_env/.venv/bin/python - << 'PY'
import glob, os, collections
c = collections.Counter()
for f in glob.glob("/scratch/project_2019711/xyuan/SpurDiag-Bench/data/demos_basket_v2/ep_*.npz"):
    c[os.path.basename(f).split("__")[1]] += 1
print(min(c.values()) if len(c) == 6 else 0)
PY
)
echo "episodes per object -> per_object=$PO"
if [ "$PO" -lt 100 ]; then echo "too few per object, aborting"; exit 1; fi

for m in holeout full inhole; do
  echo "=================== $m ==================="
  MODE=$m N_SHARDS=36 PER_OBJECT=$PO bash run_shard_v2.sh
done
echo ALLDONE
