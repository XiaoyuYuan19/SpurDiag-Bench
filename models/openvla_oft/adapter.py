"""OpenVLA-OFT / Spatial-Forcing adapter: the official `run_libero_eval.py` helpers
(initialize_model, prepare_observation, get_action, process_action) with the official
LIBERO settings (two images, proprio, L1 head, chunk of 8 open-loop steps).

Environment: OPENVLA_OFT_ROOT (clone of openvla-oft, with the transformers fork installed),
CKPT (checkpoint dir or Hugging Face id), UNNORM_KEY (default libero_object_no_noops).
Spatial-Forcing uses the same code path with its own checkpoint.
"""
import os
import sys
from collections import deque

from spurdiag.policy import Policy


class OftPolicy(Policy):
    def __init__(self, ckpt, unnorm_key="libero_object_no_noops", use_proprio=True,
                 use_l1=True, use_diffusion=False):
        sys.path.insert(0, os.environ["OPENVLA_OFT_ROOT"])
        from experiments.robot.libero.run_libero_eval import (
            GenerateConfig, initialize_model, prepare_observation, process_action,
            get_action, get_image_resize_size, set_seed_everywhere)
        self._prepare, self._get_action, self._process = prepare_observation, get_action, process_action
        self.cfg = GenerateConfig(pretrained_checkpoint=ckpt, task_suite_name="libero_object",
                                  unnorm_key=unnorm_key, center_crop=True, num_images_in_input=2,
                                  use_proprio=use_proprio, use_l1_regression=use_l1,
                                  use_diffusion=use_diffusion, lora_rank=32, num_open_loop_steps=8,
                                  num_steps_wait=10, seed=7)
        set_seed_everywhere(self.cfg.seed)
        (self.model, self.action_head, self.proprio_projector,
         self.noisy_action_projector, self.processor) = initialize_model(self.cfg)
        self.resize_size = get_image_resize_size(self.cfg)
        self.q = deque(maxlen=self.cfg.num_open_loop_steps)

    def reset(self):
        self.q.clear()

    def act(self, obs, instruction):
        observation, _ = self._prepare(obs, self.resize_size)
        if not self.q:
            self.q.extend(self._get_action(
                self.cfg, self.model, observation, instruction, processor=self.processor,
                action_head=self.action_head, proprio_projector=self.proprio_projector,
                noisy_action_projector=self.noisy_action_projector, use_film=self.cfg.use_film))
        return self._process(self.q.popleft(), self.cfg.model_family)


def _flag(v, default):
    return str(os.environ.get(v, default)).lower() in ("1", "true", "yes")


def make_policy(ckpt=None, unnorm_key=None, **_):
    return OftPolicy(ckpt or os.environ["CKPT"],
                     unnorm_key or os.environ.get("UNNORM_KEY", "libero_object_no_noops"),
                     _flag("USE_PROPRIO", "1"), _flag("USE_L1", "1"), _flag("USE_DIFFUSION", "0"))
