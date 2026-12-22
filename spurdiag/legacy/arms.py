"""20 个臂的重放配方注册表。每一条都是从各模型自己的 eval 脚本里读出来的，不是猜的。

字段说明:
  actdir   存动作的目录, 布局 <actdir>/<scene>/<scene>.npy, 里面是 (6,) ragged object array
  refdir   final_in 的权威来源 (逐场景 json)。None = 用 episode 长度判 (见 succ_from_len)
  maxsteps 策略步上限 (不含 10 步 DUMMY 预热)
  is_delta 动作是增量还是绝对位姿 (决定 D_var 的 path, 也决定重放要不要关 use_delta)
  seed     env.seed() 吃的数
  succ_from_len  True: 该 harness 成功即 break, 所以 len(ep) < maxsteps 就是成功
"""
E = "/scratch/project_2019711/xyuan/SpurDiag-Bench/experiments"

ARMS = [
 # model        arm        actdir                                              refdir                                  maxsteps is_delta seed succ_from_len
 ("pi0.5",     "base",    f"{E}/23_train/eval/dvar_actions/base_action_files",       f"{E}/23_train/eval/sr180_base",        400, 1, 7, False),
 ("pi0.5",     "frzact",  f"{E}/23_train/eval/dvar_actions/frzact5999_action_files", f"{E}/23_train/eval/sr180_frzact5999",  400, 1, 7, False),
 ("pi0.5",     "lora",    f"{E}/23_train/eval/dvar_actions/lora5999_action_files",   f"{E}/23_train/eval/sr180_lora5999",    400, 1, 7, False),
 ("VLA-JEPA",  "base",    f"{E}/31_dvar/base_action_files",                    f"{E}/31_dvar/results_base",           400, 1, 7, False),
 ("VLA-JEPA",  "frzact",  f"{E}/31_dvar/frzact22k_action_files",               f"{E}/31_dvar/results_frzact22k",      400, 1, 7, False),
 ("VLA-JEPA",  "oracle",  f"{E}/31_dvar/oracle22k_action_files",               f"{E}/31_dvar/results_oracle22k",      400, 1, 7, False),
 # ★ JEPA base 用官方夹爪符号(GRIP_MODE=flip)重跑的一版,见 FINDINGS.md 第4节。
 # 旧的 base_action_files 夹爪全程并着(闭合76%/翻转83次/SR恰好0.000),那是错符号。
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
 # ★ 2026-09-26: pi0 按主表口径(评测时 mask 旋转维)重录的 30 场景,见 37_pi0_official_basket/run_dvar_pi0_mask.sh
 ("pi0",       "base_mask",   f"{E}/37_pi0_official_basket/dvar_actions_mask/base_action_files",   f"{E}/37_pi0_official_basket/dvar_sr_mask/base",   400, 1, 7, False),
 ("pi0",       "frzact_mask", f"{E}/37_pi0_official_basket/dvar_actions_mask/frzact_action_files", f"{E}/37_pi0_official_basket/dvar_sr_mask/frzact", 400, 1, 7, False),
 ("pi0",       "oracle_mask", f"{E}/37_pi0_official_basket/dvar_actions_mask/oracle_action_files", f"{E}/37_pi0_official_basket/dvar_sr_mask/oracle", 400, 1, 7, False),
]

KEYS = ("model", "arm", "actdir", "refdir", "maxsteps", "is_delta", "seed", "succ_from_len")

def rows():
    return [dict(zip(KEYS, a)) for a in ARMS]

def tag(r):
    return "%s_%s" % (r["model"].replace(".", "").replace("-", ""), r["arm"])
