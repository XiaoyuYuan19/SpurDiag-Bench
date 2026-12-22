"""VLA-JEPA adapter: client of the official policy server
(`deployment/model_server/server_policy.py`), using the official websocket client. One
inference per action chunk (future_action_window_size + 1 steps, from the run's
config.yaml); actions are un-normalized with the min/max statistics stored next to the
checkpoint, as the official LIBERO evaluation does.

Gripper convention (GRIP_MODE): the released checkpoint outputs channel 7 as
"open gripper" (high = open) while the environment expects +1 = closed, so the released
weights use `flip` (1 - 2*(v > 0.5)); our fine-tuned checkpoints, whose action head was
retrained on the demonstrations, use `norm` (2*(v > 0.5) - 1).

Environment: VLA_JEPA_ROOT (clone of VLA-JEPA with patches applied), CKPT (checkpoint
file; config.yaml and dataset_statistics.json are read from its run directory, two levels
up), HOST / PORT of the server, GRIP_MODE (flip | norm).
"""
import json
import math
import os
import pathlib
import sys

import numpy as np

from spurdiag.policy import Policy


def _quat2axisangle(q):
    q = np.array(q, np.float64)
    q[3] = min(1.0, max(-1.0, q[3]))
    den = math.sqrt(1.0 - q[3] * q[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (q[:3] * 2.0 * math.acos(q[3])) / den


def _unnormalize(na, stats):
    mask = np.asarray(stats.get("mask", np.ones_like(stats["min"], dtype=bool)))
    hi, lo = np.array(stats["max"]), np.array(stats["min"])
    a = np.clip(na, -1, 1)
    a[:, 6] = np.where(a[:, 6] < 0.5, 0, 1)
    return np.where(mask, 0.5 * (a + 1) * (hi - lo) + lo, a)


class JepaPolicy(Policy):
    def __init__(self, ckpt, host="127.0.0.1", port=15100, grip_mode="flip", unnorm_key=None, resize=224):
        import yaml
        sys.path.insert(0, os.environ["VLA_JEPA_ROOT"])
        from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy
        run_dir = pathlib.Path(ckpt).parents[1]
        cfg = yaml.safe_load(open(run_dir / "config.yaml"))
        stats_all = json.load(open(run_dir / "dataset_statistics.json"))
        self.key = unnorm_key or next(iter(stats_all.keys()))
        self.stats = stats_all[self.key]["action"]
        self.chunk = cfg["framework"]["action_model"]["future_action_window_size"] + 1
        self.client = WebsocketClientPolicy(host, int(port))
        self.grip_mode, self.resize = grip_mode, int(resize)
        self.reset()

    def reset(self):
        self.step, self.raw = 0, None

    def act(self, obs, instruction):
        import cv2
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        state = np.concatenate((obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]),
                                obs["robot0_gripper_qpos"]))
        if self.step % self.chunk == 0:
            im = [cv2.resize(img, (self.resize, self.resize), interpolation=cv2.INTER_AREA),
                  cv2.resize(wrist, (self.resize, self.resize), interpolation=cv2.INTER_AREA)]
            resp = self.client.infer({"batch_images": [im], "instructions": [instruction], "unnorm_key": self.key,
                                      "do_sample": False, "use_ddim": True, "num_ddim_steps": 10,
                                      "state": [state[None]]})
            self.raw = _unnormalize(np.asarray(resp["data"]["normalized_actions"])[0], self.stats)
        act = self.raw[self.step % self.chunk]
        self.step += 1
        g = float(act[6])
        grip = (1.0 - 2.0 * (g > 0.5)) if self.grip_mode == "flip" else (2.0 * (g > 0.5) - 1.0)
        return np.concatenate([act[:6], [grip]]).astype(np.float32)


def make_policy(ckpt=None, host=None, port=None, grip_mode=None, unnorm_key=None, **_):
    return JepaPolicy(ckpt or os.environ["CKPT"], host or os.environ.get("HOST", "127.0.0.1"),
                      port or os.environ.get("PORT", "15100"), grip_mode or os.environ.get("GRIP_MODE", "flip"),
                      unnorm_key or os.environ.get("UNNORM_KEY"))
