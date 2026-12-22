"""UniVLA adapter: the official LIBERO evaluation path of the UniVLA repository
(get_latent_action with the history-action prompt, the latent ActionDecoder with a window of
12, q01/q99 un-normalization, gripper normalisation and inversion), unchanged.

Environment: UNIVLA_ROOT (clone of UniVLA), CKPT (VLA checkpoint dir with
dataset_statistics.json), AD (action_decoder .pt). Set UNIVLA_ATTN=sdpa.
"""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

from spurdiag.policy import Policy

WINDOW = 12
LAT_DETOK = [f"<ACT_{i}>" for i in range(32)]


class UniVLAPolicy(Policy):
    def __init__(self, ckpt, ad_path, unnorm_key=None):
        import torch
        sys.path.insert(0, os.environ["UNIVLA_ROOT"])
        os.environ.setdefault("UNIVLA_ATTN", "sdpa")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from experiments.robot.libero.libero_utils import get_libero_image, quat2axisangle
        from experiments.robot.openvla_utils import get_processor
        from experiments.robot.robot_utils import (get_latent_action, get_model, get_image_resize_size,
                                                   invert_gripper_action, normalize_gripper_action)
        from experiments.robot.libero.run_libero_eval import ActionDecoder
        self._img, self._q2aa = get_libero_image, quat2axisangle
        self._latent, self._norm, self._inv = get_latent_action, normalize_gripper_action, invert_gripper_action
        if unnorm_key is None:
            unnorm_key = list(json.load(open(os.path.join(ckpt, "dataset_statistics.json"))).keys())[0]
        self.cfg = SimpleNamespace(model_family="openvla", pretrained_checkpoint=ckpt,
                                   load_in_8bit=False, load_in_4bit=False, task_suite_name="libero_object",
                                   unnorm_key=unnorm_key, center_crop=True)
        self.model = get_model(self.cfg)
        self.processor = get_processor(self.cfg)
        self.resize_size = get_image_resize_size(self.cfg)
        self.decoder = ActionDecoder(WINDOW).cuda()
        self.decoder.net.load_state_dict(torch.load(ad_path))
        self.decoder.eval()
        assert unnorm_key in self.model.norm_stats, f"unnorm_key {unnorm_key} not in checkpoint"
        self.reset()

    def reset(self):
        self.decoder.reset()
        self.prev_hist = [""]

    def act(self, obs, instruction):
        observation = {"full_image": self._img(obs, self.resize_size),
                       "state": np.concatenate((obs["robot0_eef_pos"], self._q2aa(obs["robot0_eef_quat"]),
                                                obs["robot0_gripper_qpos"]))}
        latent, visual_embed, generated_ids = self._latent(
            self.cfg, self.model, observation, instruction, processor=self.processor,
            hist_action=self.prev_hist[-1])
        self.prev_hist.append("".join(LAT_DETOK[lid.item() - 32001] for lid in generated_ids[0]))
        stats = self.model.get_action_stats(self.cfg.unnorm_key)
        mask = stats.get("mask", np.ones_like(stats["q01"], dtype=bool))
        a = self.decoder(latent, visual_embed, mask, np.array(stats["q01"]), np.array(stats["q99"]))
        a = self._norm(a, binarize=True)
        return self._inv(a)


def make_policy(ckpt=None, ad=None, unnorm_key=None, **_):
    return UniVLAPolicy(ckpt or os.environ["CKPT"], ad or os.environ["AD"], unnorm_key or os.environ.get("UNNORM_KEY"))
