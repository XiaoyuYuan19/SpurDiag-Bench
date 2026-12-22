"""π0 / π0.5 adapter: client of the openpi websocket policy server.

Start the server first (eval.sh does this):
    python scripts/serve_policy.py --env LIBERO policy:checkpoint \
        --policy.config pi05_libero --policy.dir <checkpoint>

Observation preprocessing follows openpi's examples/libero/main.py: 180-degree rotation,
resize-with-pad to 224, state = eef position + axis-angle + gripper, and a chunk of
`replan_steps` actions executed open loop between inferences.
"""
import collections
import math

import numpy as np

from spurdiag.policy import Policy


def _quat2axisangle(quat):
    quat = np.array(quat, np.float64)
    quat[3] = min(1.0, max(-1.0, quat[3]))
    den = math.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


class OpenpiPolicy(Policy):
    def __init__(self, host="127.0.0.1", port=8000, replan_steps=5, resize_size=224):
        from openpi_client import websocket_client_policy as wcp
        self.client = wcp.WebsocketClientPolicy(host, int(port))
        self.replan_steps, self.resize_size = int(replan_steps), int(resize_size)
        self.plan = collections.deque()

    def reset(self):
        self.plan.clear()

    def _element(self, obs, instruction):
        from openpi_client import image_tools
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, self.resize_size, self.resize_size))
        wrist = image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist, self.resize_size, self.resize_size))
        state = np.concatenate((obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]),
                                obs["robot0_gripper_qpos"]))
        return {"observation/image": img, "observation/wrist_image": wrist,
                "observation/state": state, "prompt": str(instruction)}

    def act(self, obs, instruction):
        if not self.plan:
            chunk = self.client.infer(self._element(obs, instruction))["actions"]
            self.plan.extend(chunk[: self.replan_steps])
        return self.plan.popleft()


def make_policy(host="127.0.0.1", port="8000", replan_steps="5", resize_size="224", **_):
    return OpenpiPolicy(host, port, replan_steps, resize_size)
