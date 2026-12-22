"""exp64 #62 b: FLOWER / DreamVLA / RynnVLA base arms (merged into arms64.ARMS by arms64.py).
Checkpoints = exactly those of the 47_fig1a_repro/<model>/run_sr180.sbatch runs (sr180_base):
  FLOWER   CKPT_DIR = hf_cache mbreuss/flower_libero_object snapshot (the only snapshot; sr180 log prints it)
  DreamVLA CKPT     = $DREAMVLA_ASSETS/libero_obj_94.pth (basket_grid_dreamvla.py default), ENSEMBLING_TEMP 0.01
  RynnVLA  CKPT/TOK/YAML = run_sr180.sbatch lines CKPT/TOK/YAML
Horizon: basket180.MAX_STEPS = 400 for all three (= arms64 default), so no MAXSTEPS_NEW entry."""
import sys as _sys

SB = "/scratch/project_2019711/xyuan/SpurDiag-Bench"
RV = f"{SB}/backbone/rynnvla"
NEW = {
    "FLOWER_base": ("FLOWER", "base", {
        "CKPT": "/scratch/project_2019711/xyuan/hf_cache/hub/models--mbreuss--flower_libero_object/snapshots/"
                "6353955e81eec05bdb084572ad204898cecd1950"}),
    "DreamVLA_base": ("DreamVLA", "base", {
        "CKPT": f"{SB}/backbone/DreamVLA/checkpoints/libero_obj_94.pth", "ENSEMBLING_TEMP": "0.01"}),
    "RynnVLA_base": ("RynnVLA", "base", {
        "CKPT": f"{RV}/rynnvla-002/ckpts/libero_object",
        "TOK": f"{RV}/rynnvla-002/ckpts/models--Alpha-VLLM--Lumina-mGPT-7B-768/snapshots/"
               "9624463a82ea5ce814af9b561dcd08a31082c3af",
        "YAML": f"{RV}/rynnvla-002/configs/libero_object/his_2_third_view_wrist_w_state_5_256_nopretokenize.yaml"}),
}

# make_tasks.py asserts every tag is in arms64.TAGS (the fixed list of 5); register ours there too so
# `submit64.sh smoke|full FLOWER_base,...` works. Touches only the in-memory list of the importing arms64 module.
_m = _sys.modules.get("arms64")
if _m is not None and hasattr(_m, "TAGS"):
    _m.TAGS.extend(t for t in NEW if t not in _m.TAGS)
