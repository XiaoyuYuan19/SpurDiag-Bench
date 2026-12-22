"""exp64 #62 b: extra base arms OpenVLA-OFT, Spatial-Forcing, pi0, pi0.5 (merged by arms64.py).
Settings are those of each model's SpurDiag 180x6 run:
  OFT_base            = 47_fig1a_repro/oft/run_sr180.sbatch, job 1495317 (results/oft/sr180_base):
                        MODEL=oft CKPT_SRC=<moojink snapshot> TF_FORK=1, UNNORM_KEY default libero_object_no_noops
  SpatialForcing_base = same sbatch, job 1495318 (results/spatialforcing/sr180_base): MODEL=spatialforcing
  pi0_base            = 51_rerun180/arms17.py "pi0_base", imported unchanged
  pi05_base           = 23_train/run_eval_180.sh, job 959754 (eval/sr180_base): CONFIG=pi05_libero
                        CKPT=backbone/openpi_cache/openpi-assets/checkpoints/pi05_libero"""
import sys
SB = "/scratch/project_2019711/xyuan/SpurDiag-Bench"
sys.path.insert(0, f"{SB}/experiments/51_rerun180")
from arms17 import ARMS as _A17

HF = "/scratch/project_2019711/xyuan/hf_cache/hub"
NEW = {
 "OFT_base": ("OpenVLA-OFT", "base", dict(
     CKPT=f"{HF}/models--moojink--openvla-7b-oft-finetuned-libero-object/snapshots/4c89574e1c538b6c102f43f0526d60a9d3650148",
     UNNORM_KEY="libero_object_no_noops", TF_FORK="1", OFT_MODEL="oft")),
 "SpatialForcing_base": ("Spatial-Forcing", "base", dict(
     CKPT=f"{HF}/models--haofuly--spatial-forcing-7b-finetuned-libero-object/snapshots/7dae9150e87b05ee02d867d4e0f36343a46a8d77",
     UNNORM_KEY="libero_object_no_noops", TF_FORK="1", OFT_MODEL="spatialforcing")),
 "pi0_base": _A17["pi0_base"],
 "pi05_base": ("pi05", "base", dict(
     CKPT=f"{SB}/backbone/openpi_cache/openpi-assets/checkpoints/pi05_libero", CONFIG="pi05_libero")),
}
MAXSTEPS_NEW = {"OpenVLA-OFT": 400, "Spatial-Forcing": 400, "pi0": 400, "pi05": 400}   # all four 180x6 clients: MAX_STEPS = 400
