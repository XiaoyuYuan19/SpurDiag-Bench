"""MemoryVLA adapter: client of the official HTTP server (`deploy.py`), using the official
LIBERO observation helpers of the MemoryVLA repository. The server returns a chunk of 8
actions per request (official `--action_chunking --action_chunking_window 8`); the chunk
is executed open loop, and the gripper channel is remapped as in the official client
(1 -> -1, 0 -> +1).

Environment: MEMVLA_ROOT (clone of MemoryVLA), PORT of the running server. eval.sh starts
the server with the checkpoint and its un-normalization key (`libero_object_no_noops` for
the released checkpoint, `spurdiag_basket_no_noops` for ours).
"""
import os
import sys
from collections import deque

import numpy as np

from spurdiag.policy import Policy

RES, ADIM = 256, 7


class MemoryVLAPolicy(Policy):
    def __init__(self, port=8000, host="localhost"):
        sys.path.insert(0, os.environ["MEMVLA_ROOT"])
        from evaluation.libero.libero_utils import get_libero_image, quat2axisangle
        self._img, self._q2aa = get_libero_image, quat2axisangle
        self.url = f"http://{host}:{int(port)}/process_frame"
        self.reset()

    def reset(self):
        self.first = "True"
        self.q = deque()

    def _call(self, text, img, state):
        import cv2
        import requests
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        assert ok
        r = requests.post(self.url, data={"text": text, "episode_first_frame": self.first},
                          files={"image": enc.tobytes(),
                                 "states": ("states.npy", state.astype(np.float32).tobytes())})
        self.first = "False"
        return r.json().get("response")

    def act(self, obs, instruction):
        if not self.q:
            img = self._img(obs, RES)
            state = np.concatenate((obs["robot0_eef_pos"], self._q2aa(obs["robot0_eef_quat"]),
                                    obs["robot0_gripper_qpos"]))
            a = np.array([float(x) for x in self._call(instruction, img, state).replace(";", " ").split()])
            for i in range(ADIM - 1, len(a), ADIM):
                if a[i] == 1.0:
                    a[i] = -1.0
                elif a[i] == 0.0:
                    a[i] = 1.0
            self.q.extend(a[i:i + ADIM] for i in range(0, len(a) - ADIM + 1, ADIM))
        return self.q.popleft()


def make_policy(port=None, host=None, **_):
    return MemoryVLAPolicy(port or os.environ.get("PORT", "8000"), host or os.environ.get("HOST", "localhost"))
