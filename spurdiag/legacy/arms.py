"""Replay recipe registry for the 20 arms. Every entry was read from the model's own eval script, not guessed.

Fields:
  actdir   directory of stored actions, layout <actdir>/<scene>/<scene>.npy, each a (6,) ragged object array
  refdir   authoritative source of final_in (per-scene json). None = decide by episode length (see succ_from_len)
  maxsteps policy step limit (excluding the 10 DUMMY warm-up steps)
  is_delta whether actions are deltas or absolute poses (decides the D_var path, and whether replay must disable use_delta)
  seed     the number passed to env.seed()
  succ_from_len  True: this harness breaks on success, so len(ep) < maxsteps means success
"""
import os
E = os.environ["SPURDIAG_ROOT"] + "/experiments"

ARMS = [
 # model        arm        actdir                                              refdir                                  maxsteps is_delta seed succ_from_len
 ("pi0.5",     "base",    f"{E}/23_train/eval/dvar_actions/base_action_files",       f"{E}/23_train/eval/sr180_base",        400, 1, 7, False),
 ("pi0.5",     "frzact",  f"{E}/23_train/eval/dvar_actions/frzact5999_action_files", f"{E}/23_train/eval/sr180_frzact5999",  400, 1, 7, False),
 ("pi0.5",     "lora",    f"{E}/23_train/eval/dvar_actions/lora5999_action_files",   f"{E}/23_train/eval/sr180_lora5999",    400, 1, 7, False),
 ("VLA-JEPA",  "base",    f"{E}/31_dvar/base_action_files",                    f"{E}/31_dvar/results_base",           400, 1, 7, False),
 ("VLA-JEPA",  "frzact",  f"{E}/31_dvar/frzact22k_action_files",               f"{E}/31_dvar/results_frzact22k",      400, 1, 7, False),
 ("VLA-JEPA",  "oracle",  f"{E}/31_dvar/oracle22k_action_files",               f"{E}/31_dvar/results_oracle22k",      400, 1, 7, False),
 # NOTE: JEPA base rerun with the official gripper sign (GRIP_MODE=flip), see FINDINGS.md section 4.
 # The old base_action_files had the gripper closed throughout (closed 76% / 83 flips / SR exactly 0.000): wrong sign.
 ("VLA-JEPA",  "base_gflip", f"{E}/31_dvar/base_gflip_action_files",  f"{E}/31_dvar/results_base_gflip", 400, 1, 7, False),
 ("UniVLA",    "base",    f"{E}/24_univla/dvar_actions/base_action_files",      f"{E}/24_univla/dvar_actions/eval_base",      400, 1, 7, False),
 ("UniVLA",    "frzact",  f"{E}/24_univla/dvar_actions/frzact30k_action_files", f"{E}/24_univla/dvar_actions/eval_frzact30k", 400, 1, 7, False),
 ("UniVLA",    "oracle",  f"{E}/24_univla/dvar_actions/oracle30k_action_files", f"{E}/24_univla/dvar_actions/eval_oracle30k", 400, 1, 7, False),
 ("MemoryVLA", "base",    f"{E}/34_memvla_official_basket/dvar_actions/base_action_files",   f"{E}/34_memvla_official_basket/dvar_sr/base",   400, 1, 7, False),
 ("MemoryVLA", "frzact",  f"{E}/34_memvla_official_basket/dvar_actions/frzact_action_files", f"{E}/34_memvla_official_basket/dvar_sr/frzact", 400, 1, 7, False),
 ("MemoryVLA", "oracle",  f"{E}/34_memvla_official_basket/dvar_actions/oracle_action_files", f"{E}/34_memvla_official_basket/dvar_sr/oracle", 400, 1, 7, False),
 ("OpenVLA",   "base",    f"{E}/35_openvla_official_basket/dvar_actions/base_action_files",   f"{E}/35_openvla_official_basket/dvar_sr/base",   400, 1, 7, False),
 ("OpenVLA",   "oracle",  f"{E}/35_openvla_official_basket/dvar_actions/oracle_action_files", f"{E}/35_openvla_official_basket/dvar_sr/oracle", 400, 1, 7, False),
 ("X-VLA",     "base",    f"{E}/36_xvla_official_basket/dvar_actions/base_action_files",      None, 800, 0, 142, True),
 ("X-VLA",     "frzact",  f"{E}/36_xvla_official_basket/dvar_actions/frzact20k_action_files", None, 800, 0, 142, True),
 ("X-VLA",     "oracle",  f"{E}/36_xvla_official_basket/dvar_actions/oracle20k_action_files", None, 800, 0, 142, True),
 ("pi0",       "base",    f"{E}/37_pi0_official_basket/dvar_actions/base_action_files",   f"{E}/37_pi0_official_basket/dvar_sr/base",   400, 1, 7, False),
 ("pi0",       "frzact",  f"{E}/37_pi0_official_basket/dvar_actions/frzact_action_files", f"{E}/37_pi0_official_basket/dvar_sr/frzact", 400, 1, 7, False),
 ("pi0",       "oracle",  f"{E}/37_pi0_official_basket/dvar_actions/oracle_action_files", f"{E}/37_pi0_official_basket/dvar_sr/oracle", 400, 1, 7, False),
 # NOTE 2026-09-26: pi0 30 scenes re-recorded under the main-table protocol (rotation dims masked at eval), see 37_pi0_official_basket/run_dvar_pi0_mask.sh
 ("pi0",       "base_mask",   f"{E}/37_pi0_official_basket/dvar_actions_mask/base_action_files",   f"{E}/37_pi0_official_basket/dvar_sr_mask/base",   400, 1, 7, False),
 ("pi0",       "frzact_mask", f"{E}/37_pi0_official_basket/dvar_actions_mask/frzact_action_files", f"{E}/37_pi0_official_basket/dvar_sr_mask/frzact", 400, 1, 7, False),
 ("pi0",       "oracle_mask", f"{E}/37_pi0_official_basket/dvar_actions_mask/oracle_action_files", f"{E}/37_pi0_official_basket/dvar_sr_mask/oracle", 400, 1, 7, False),
]

KEYS = ("model", "arm", "actdir", "refdir", "maxsteps", "is_delta", "seed", "succ_from_len")

def rows():
    return [dict(zip(KEYS, a)) for a in ARMS]

def tag(r):
    return "%s_%s" % (r["model"].replace(".", "").replace("-", ""), r["arm"])
