"""Per-step position log, recorded during evaluation for the failure decomposition.

Before every policy action the end-effector position, the gripper joint positions and
the six object positions are stored; at the end of the episode the final state and the
basket bounds are added. One compressed npz per layout, six episodes each.
"""
import pathlib

import numpy as np

from .. import layouts as L


def _snap(obs):
    return (np.asarray(obs["robot0_eef_pos"][:3], np.float32),
            np.asarray(obs["robot0_gripper_qpos"], np.float32),
            np.concatenate([np.asarray(obs[f"{o}_pos"][:3], np.float32) for o in L.OBJECTS]))


class PosLog:
    def __init__(self, out_dir):
        self.out = pathlib.Path(out_dir) if out_dir else None
        self.eps, self._cur = [], []

    @property
    def on(self):
        return self.out is not None

    def pre(self, obs):
        if self.on:
            self._cur.append(_snap(obs))

    def end(self, obs, sim, target, final_in):
        if not self.on:
            return
        nact = len(self._cur)
        self._cur.append(_snap(obs))
        lb, ub = L.basket_box(sim)
        e, g, o = zip(*self._cur)
        self.eps.append(dict(target=target, eef=np.stack(e), grip=np.stack(g), objs=np.stack(o),
                             lb=lb, ub=ub, final_in=bool(final_in), nact=nact))
        self._cur = []

    def save(self, name):
        if not self.on:
            return
        assert [r["target"] for r in self.eps] == L.OBJECTS, [r["target"] for r in self.eps]
        z = {}
        for i, r in enumerate(self.eps):
            z[f"eef{i}"], z[f"grip{i}"], z[f"objs{i}"] = r["eef"], r["grip"], r["objs"]
            z[f"lb{i}"], z[f"ub{i}"] = r["lb"], r["ub"]
        z["targets"] = np.array([r["target"] for r in self.eps])
        z["final_in"] = np.array([r["final_in"] for r in self.eps])
        z["ref_in"] = z["final_in"].copy()
        z["has_ref"] = np.array([True])
        z["nact"] = np.array([r["nact"] for r in self.eps])
        self.out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.out / f"{name}.npz", **z)
        self.eps = []
