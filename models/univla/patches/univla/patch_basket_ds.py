"""Idempotent registration of dataset `spurdiag_basket_no_noops` in UniVLA's OXE registry
(clone of the already-registered `spurdiag_oracle_no_noops` -> reuse libero_dataset_transform).
This is the CORRECT place-in-basket holeout data (475). The grasp-only spurdiag_oracle_no_noops
stays registered but is no longer the fine-tune target. Run from backbone/univla/."""
import os

ROOT = "/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/univla"


def patch(path, anchor, addition, guard):
    p = os.path.join(ROOT, path)
    s = open(p).read()
    if guard in s:
        print(f"  skip (present): {path}")
        return
    assert anchor in s, f"ANCHOR NOT FOUND in {path}\n---\n{anchor[:200]}"
    s = s.replace(anchor, addition, 1)
    open(p, "w").write(s)
    print(f"  PATCHED: {path}")


# ---------- configs.py ----------
cfg_anchor = '''    "spurdiag_oracle_no_noops": {  # SpurDiag oracle pick repair data (= libero_object schema)
        "image_obs_keys": {"primary": "image", "secondary": None, "wrist": "wrist_image"},
        "depth_obs_keys": {"primary": None, "secondary": None, "wrist": None},
        "state_obs_keys": ["EEF_state", None, "gripper_state"],
        "state_encoding": StateEncoding.POS_EULER,
        "action_encoding": ActionEncoding.EEF_POS,
    },
'''
cfg_add = cfg_anchor + '''    "spurdiag_basket_no_noops": {  # SpurDiag place-in-basket holeout repair data (= libero_object schema)
        "image_obs_keys": {"primary": "image", "secondary": None, "wrist": "wrist_image"},
        "depth_obs_keys": {"primary": None, "secondary": None, "wrist": None},
        "state_obs_keys": ["EEF_state", None, "gripper_state"],
        "state_encoding": StateEncoding.POS_EULER,
        "action_encoding": ActionEncoding.EEF_POS,
    },
'''
patch("prismatic/vla/datasets/rlds/oxe/configs.py", cfg_anchor, cfg_add, '"spurdiag_basket_no_noops": {')

# ---------- transforms.py ----------
tf_anchor = '    "spurdiag_oracle_no_noops": libero_dataset_transform,\n'
tf_add = tf_anchor + '    "spurdiag_basket_no_noops": libero_dataset_transform,\n'
patch("prismatic/vla/datasets/rlds/oxe/transforms.py", tf_anchor, tf_add,
      '"spurdiag_basket_no_noops": libero_dataset_transform')

# ---------- mixtures.py ----------
mix_anchor = '''    "spurdiag_oracle_no_noops": [
        ("spurdiag_oracle_no_noops", 1.0),
    ],
'''
mix_add = mix_anchor + '''    "spurdiag_basket_no_noops": [
        ("spurdiag_basket_no_noops", 1.0),
    ],
'''
patch("prismatic/vla/datasets/rlds/oxe/mixtures.py", mix_anchor, mix_add, '"spurdiag_basket_no_noops": [')

print("done. verify membership:")
for f, key in [("prismatic/vla/datasets/rlds/oxe/configs.py", '"spurdiag_basket_no_noops"'),
               ("prismatic/vla/datasets/rlds/oxe/transforms.py", '"spurdiag_basket_no_noops"'),
               ("prismatic/vla/datasets/rlds/oxe/mixtures.py", '"spurdiag_basket_no_noops"')]:
    print(f"  {key in open(os.path.join(ROOT, f)).read()}  {f}")
