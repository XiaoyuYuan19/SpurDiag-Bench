"""X-VLA adapter: client of the official X-VLA deploy server (`python -m deploy`), using the
official `ClientModel` and `LiberoAbsActionProcessor` of `evaluation/libero/libero_client.py`.

X-VLA predicts absolute end-effector poses: the robosuite controller is switched to
absolute mode at the start of each episode. As in the official LIBERO client, the horizon
is 800 steps, the environment seed is 142, and the episode ends at the first success.

Environment: XVLA_ROOT (clone of X-VLA), SERVER_IP / SERVER_PORT of the running deploy
server (eval.sh starts it with the checkpoint, e.g. 2toINF/X-VLA-Libero).
"""
import os
import sys

from spurdiag.policy import Policy


class XVLAPolicy(Policy):
    max_steps = 800
    stop_at_first_success = True
    env_seed = 142
    wants_env = True

    def __init__(self, server_ip="127.0.0.1", server_port=8010):
        sys.path.insert(0, os.environ["XVLA_ROOT"])
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from evaluation.libero.libero_client import ClientModel, LiberoAbsActionProcessor
        self.policy = ClientModel(server_ip, int(server_port))
        self.proc = LiberoAbsActionProcessor()

    def reset(self):
        self.policy.reset()

    def on_episode_start(self, env):
        for robot in env.env.robots:
            robot.controller.use_delta = False

    def act(self, obs, instruction, env=None):
        ctrl = env.env.robots[0].controller
        obs["robo_ori"] = self.proc.Mat_to_Rotate6D(ctrl.ee_ori_mat)
        obs["robo_pos"] = ctrl.ee_pos
        return self.policy.step(obs, instruction)


def make_policy(server_ip=None, server_port=None, **_):
    return XVLAPolicy(server_ip or os.environ.get("SERVER_IP", "127.0.0.1"),
                      server_port or os.environ.get("SERVER_PORT", "8010"))
