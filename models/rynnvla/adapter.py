"""RynnVLA-002 adapter: wraps the official LIBERO evaluation solver
(`rynnvla-002/eval_solver_libero_continous_w_state.py`): history of images and actions,
action chunk, min-max un-normalization, all unchanged.

Environment: RYNNVLA_ROOT (clone of RynnVLA-002), CKPT (libero_object checkpoint dir),
TOK (Lumina-mGPT-7B-768 tokenizer snapshot), YAML (data config, see legacy/).
The official solver parses its own argument list; the values below are those of the
official LIBERO evaluation and of legacy/run_sr180.sbatch.
"""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

from spurdiag.policy import Policy


def _load_solver_module(rv):
    src = rv / "rynnvla-002" / "eval_solver_libero_continous_w_state.py"
    spec = importlib.util.spec_from_file_location("rynn_eval_solver", src)
    S = importlib.util.module_from_spec(spec)
    sys.modules["rynn_eval_solver"] = S
    spec.loader.exec_module(S)
    return S


class RynnPolicy(Policy):
    def __init__(self, S, solver, item_processor):
        self.S, self.s, self.ip = S, solver, item_processor
        self.resize = solver.args.resolution
        self.reset()

    def reset(self):
        self.his_img, self.his_wrist, self.his_action, self.chunk = [], [], [], []

    def act(self, obs, instruction):
        from PIL import Image
        S = self.S
        img = S.get_libero_image(obs, self.resize)
        wrist = S.get_libero_image(obs, self.resize, "robot0_eye_in_hand_image")
        state = np.concatenate((obs["robot0_eef_pos"], S.quat2axisangle(obs["robot0_eef_quat"]),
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


def make_policy(ckpt=None, tok=None, yaml=None, device="0", **_):
    import torch
    rv = Path(os.environ["RYNNVLA_ROOT"])
    sys.path.insert(0, str(rv))
    sys.path.insert(0, str(rv / "rynnvla-002"))
    S = _load_solver_module(rv)
    ckpt, tok, yaml = ckpt or os.environ["CKPT"], tok or os.environ["TOK"], yaml or os.environ["YAML"]
    argv = ["--device", str(device), "--task_suite_name", "libero_object",
            "--his", "his_2_third_view_wrist_w_state",
            "--no_auto_resume", "--resume_path", ckpt, "--tokenizer_path", tok,
            "--eval_only", "True", "--model_size", "7B",
            "--batch_size", "4", "--accum_iter", "1", "--epochs", "1", "--warmup_epochs", "0.01",
            "--lr", "5e-6", "--min_lr", "5e-6", "--wd", "0.1", "--clip_grad", "4",
            "--action_dim", "7", "--time_horizon", "5",
            "--data_config_train", yaml, "--data_config_val_ind", yaml, "--data_config_val_ood", yaml]
    args = S.Solver.get_args_parser().parse_args(argv)
    solver = S.Solver(args)
    solver.model, _ = solver._model_func(args.resume_path)
    solver.model = solver.model.to(torch.device(f"cuda:{args.device}")).eval()
    item_processor = S.ItemProcessor(target_size=args.resolution, tokenizer=args.tokenizer_path)
    return RynnPolicy(S, solver, item_processor)
