"""OpenVLA adapter: the official `experiments/robot` helpers (get_model, get_processor,
get_action, gripper normalisation and inversion) of the OpenVLA repository, unchanged.

Environment: OPENVLA_ROOT (clone of openvla), CKPT (checkpoint dir with
dataset_statistics.json; the released openvla/openvla-7b-finetuned-libero-object or one of
our fine-tuned checkpoints). The un-normalization key is the one stored in the checkpoint.
"""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

from spurdiag.policy import Policy


class OpenVLAPolicy(Policy):
    def __init__(self, ckpt, unnorm_key=None):
        sys.path.insert(0, os.environ["OPENVLA_ROOT"])
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from experiments.robot.libero.libero_utils import get_libero_image, quat2axisangle
        from experiments.robot.openvla_utils import get_processor
        from experiments.robot.robot_utils import (get_action, get_model, get_image_resize_size,
                                                   invert_gripper_action, normalize_gripper_action)
        self._img, self._q2aa = get_libero_image, quat2axisangle
        self._get_action, self._norm, self._inv = get_action, normalize_gripper_action, invert_gripper_action
        if unnorm_key is None:
            unnorm_key = list(json.load(open(os.path.join(ckpt, "dataset_statistics.json"))).keys())[0]
        self.cfg = SimpleNamespace(model_family="openvla", pretrained_checkpoint=ckpt,
                                   load_in_8bit=False, load_in_4bit=False,
                                   unnorm_key=unnorm_key, center_crop=True)
        self.model = get_model(self.cfg)
        self.processor = get_processor(self.cfg)
        self.resize_size = get_image_resize_size(self.cfg)
        assert unnorm_key in self.model.norm_stats, f"unnorm_key {unnorm_key} not in checkpoint"

    def reset(self):
        pass

    def act(self, obs, instruction):
        observation = {"full_image": self._img(obs, self.resize_size),
                       "state": np.concatenate((obs["robot0_eef_pos"], self._q2aa(obs["robot0_eef_quat"]),
                                                obs["robot0_gripper_qpos"]))}
        a = self._get_action(self.cfg, self.model, observation, instruction, processor=self.processor)
        a = self._norm(a, binarize=True)
        return self._inv(a)


def make_policy(ckpt=None, unnorm_key=None, **_):
    return OpenVLAPolicy(ckpt or os.environ["CKPT"], unnorm_key or os.environ.get("UNNORM_KEY"))
