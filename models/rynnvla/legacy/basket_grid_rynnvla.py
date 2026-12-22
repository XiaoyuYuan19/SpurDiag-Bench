#!/usr/bin/env python3
"""exp47 — RynnVLA-002 base eval on SpurDiag-Bench 180x6.

Scenes / success criterion / MAX_STEPS come from common/basket180.py; the model side (image preprocessing, `his` history,
state concatenation, action de-normalisation) copies line by line the rollout inner loop of the official
`eval_solver_libero_continous_w_state.py`, nothing home-made. No text patches here; the official module is imported as a library.

Command-line arguments are the same as the official eval sh (parsed by Solver.get_args_parser).
env: SCENE_IDXS / JSON_DIR / RYNNVLA_ROOT / SPURDIAG_ROOT
"""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

RV = Path(os.environ["RYNNVLA_ROOT"])
sys.path.insert(0, str(RV))
sys.path.insert(0, str(RV / "rynnvla-002"))
sys.path.insert(0, os.environ["SPURDIAG_ROOT"] + "/experiments/47_fig1a_repro/common")

import basket180  # noqa: E402

_src = RV / "rynnvla-002" / "eval_solver_libero_continous_w_state.py"
_spec = importlib.util.spec_from_file_location("rynn_eval_solver", _src)
S = importlib.util.module_from_spec(_spec)
sys.modules["rynn_eval_solver"] = S
_spec.loader.exec_module(S)


class RynnPolicy:
    def __init__(self, solver, item_processor):
        self.s = solver
        self.ip = item_processor
        self.resize = solver.args.resolution
        self.reset()

    def reset(self):
        self.his_img, self.his_wrist, self.his_action, self.chunk = [], [], [], []

    def act(self, obs, instruction):
        img = S.get_libero_image(obs, self.resize)
        wrist = S.get_libero_image(obs, self.resize, "robot0_eye_in_hand_image")
        state = np.concatenate((obs["robot0_eef_pos"],
                                S.quat2axisangle(obs["robot0_eef_quat"]),
                                obs["robot0_gripper_qpos"]))
        cur_img, cur_wrist = Image.fromarray(img), Image.fromarray(wrist)

        if not self.chunk:
            acts = S.get_action_Chameleon_dis_awm_ck_continous_action(
                self.s.model, cur_img, cur_wrist, instruction, self.ip,
                self.his_img, self.his_wrist, state, self.his_action,
                self.s.args.his, self.s.args.action_steps)
            self.chunk.extend(a.cpu().float().detach().numpy() for a in acts)

        a_raw = self.chunk.pop(0)
        a = self.s.unnorm_action_min_max(a_raw)
        self.his_img.append(cur_img)
        self.his_wrist.append(cur_wrist)
        self.his_action.append(a_raw)
        return a


def main():
    json_dir = os.environ["JSON_DIR"]
    scene_idxs = basket180.parse_scene_idxs()

    args = S.Solver.get_args_parser().parse_args()
    solver = S.Solver(args)
    solver.model, _ = solver._model_func(args.resume_path)
    solver.model = solver.model.to(torch.device(f"cuda:{args.device}")).eval()
    item_processor = S.ItemProcessor(target_size=args.resolution,
                                     tokenizer=args.tokenizer_path)

    print(f"scenes={scene_idxs} json_dir={json_dir} his={args.his} "
          f"action_steps={args.action_steps} res={args.resolution}", flush=True)
    basket180.run_grid(RynnPolicy(solver, item_processor), json_dir, scene_idxs)


if __name__ == "__main__":
    main()
