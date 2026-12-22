"""Idempotent patches for the UniVLA SpurDiag frozen-action fine-tune:
  (1) register dataset `spurdiag_oracle_no_noops` in oxe configs/transforms/mixtures
      (clone of libero_object_no_noops -> reuse libero_dataset_transform unchanged)
  (2) add `freeze_action_decoder` mode to finetune_libero.py (freeze the ACTION head,
      keep VLA-LoRA trainable) + a [FREEZE] summary/assert.
Run from backbone/univla/.  Prints PATCHED/skip per hunk; asserts anchors exist.
"""
import io
import os

ROOT = "/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/univla"


def patch(path, hunks):
    p = os.path.join(ROOT, path)
    s = open(p).read()
    orig = s
    for tag, anchor, addition, guard in hunks:
        if guard in s:
            print(f"  skip (present): {path} :: {tag}")
            continue
        assert anchor in s, f"ANCHOR NOT FOUND in {path} :: {tag}\n---\n{anchor[:200]}"
        s = s.replace(anchor, addition, 1)
        print(f"  PATCHED: {path} :: {tag}")
    if s != orig:
        open(p, "w").write(s)


# ---------- (1a) configs.py ----------
cfg_anchor = '''    "libero_object_no_noops": {
        "image_obs_keys": {"primary": "image", "secondary": None, "wrist": "wrist_image"},
        "depth_obs_keys": {"primary": None, "secondary": None, "wrist": None},
        "state_obs_keys": ["EEF_state", None, "gripper_state"],
        "state_encoding": StateEncoding.POS_EULER,
        "action_encoding": ActionEncoding.EEF_POS,
    },
'''
cfg_add = cfg_anchor + '''    "spurdiag_oracle_no_noops": {  # SpurDiag oracle pick repair data (= libero_object schema)
        "image_obs_keys": {"primary": "image", "secondary": None, "wrist": "wrist_image"},
        "depth_obs_keys": {"primary": None, "secondary": None, "wrist": None},
        "state_obs_keys": ["EEF_state", None, "gripper_state"],
        "state_encoding": StateEncoding.POS_EULER,
        "action_encoding": ActionEncoding.EEF_POS,
    },
'''
patch("prismatic/vla/datasets/rlds/oxe/configs.py",
      [("cfg", cfg_anchor, cfg_add, '"spurdiag_oracle_no_noops": {')])

# ---------- (1b) transforms.py ----------
tf_anchor = '    "libero_object_no_noops": libero_dataset_transform,\n'
tf_add = tf_anchor + '    "spurdiag_oracle_no_noops": libero_dataset_transform,\n'
patch("prismatic/vla/datasets/rlds/oxe/transforms.py",
      [("transform", tf_anchor, tf_add, '"spurdiag_oracle_no_noops": libero_dataset_transform')])

# ---------- (1c) mixtures.py ----------
mix_anchor = '''    "libero_object_no_noops": [
        ("libero_object_no_noops", 1.0),
    ],
'''
mix_add = mix_anchor + '''    "spurdiag_oracle_no_noops": [
        ("spurdiag_oracle_no_noops", 1.0),
    ],
'''
patch("prismatic/vla/datasets/rlds/oxe/mixtures.py",
      [("mixture", mix_anchor, mix_add, '"spurdiag_oracle_no_noops": [')])

# ---------- (2) finetune_libero.py ----------
FT = "vla-scripts/finetune_libero.py"

# 2A config field
a_field = "    freeze_vla: bool = False\n"
add_field = a_field + "    freeze_action_decoder: bool = False                            # SpurDiag: freeze ACTION head, train VLA-LoRA (frozen-action arm)\n"

# 2B Wrapped_Model signature + freeze logic
a_sig = "    def __init__(self, vla, freeze_vla = False, window_size = 12):"
add_sig = "    def __init__(self, vla, freeze_vla = False, window_size = 12, freeze_action_decoder = False):"
a_freeze = "        if freeze_vla:\n            self.vla.requires_grad_(False)\n"
add_freeze = a_freeze + "\n        if freeze_action_decoder:\n            self.action_decoder.requires_grad_(False)\n"

# 2C instantiation
a_inst = "wrapped_model = Wrapped_Model(vla = vla, freeze_vla = cfg.freeze_vla, window_size=cfg.window_size).to(device_id)"
add_inst = "wrapped_model = Wrapped_Model(vla = vla, freeze_vla = cfg.freeze_vla, window_size=cfg.window_size, freeze_action_decoder = cfg.freeze_action_decoder).to(device_id)"

# 2D freeze summary
a_sum = "    print('Total Trainable Params: ', trainable_total_params)\n"
add_sum = a_sum + '''
    # --- SpurDiag freeze summary/assert ---
    _ad = wrapped_model.action_decoder
    _ad_tr = sum(p.numel() for p in _ad.parameters() if p.requires_grad)
    _ad_tot = sum(p.numel() for p in _ad.parameters())
    _vla_tr = sum(p.numel() for p in wrapped_model.vla.parameters() if p.requires_grad)
    print(f"[FREEZE] action_decoder trainable {_ad_tr}/{_ad_tot} | VLA trainable {_vla_tr} | "
          f"freeze_vla={cfg.freeze_vla} freeze_action_decoder={cfg.freeze_action_decoder}")
    if cfg.freeze_action_decoder:
        assert _ad_tr == 0, "frozen-action requested but action_decoder still trainable!"
        assert _vla_tr > 0, "frozen-action needs VLA trainable (LoRA)!"
        print("[FREEZE] MODE=frozen-action -> action_decoder FROZEN, VLA-LoRA trainable")
'''

patch(FT, [
    ("2A field", a_field, add_field, "freeze_action_decoder: bool"),
    ("2B sig", a_sig, add_sig, "freeze_action_decoder = False):"),
    ("2B freeze", a_freeze, add_freeze, "self.action_decoder.requires_grad_(False)"),
    ("2C inst", a_inst, add_inst, "freeze_action_decoder = cfg.freeze_action_decoder"),
    ("2D summary", a_sum, add_sum, "[FREEZE] action_decoder trainable"),
])

print("DONE. syntax-check finetune_libero.py:")
import ast
ast.parse(open(os.path.join(ROOT, FT)).read())
print("  finetune_libero.py parses OK")
