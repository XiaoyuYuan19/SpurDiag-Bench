"""The policy interface. One adapter per model implements it (models/<name>/adapter.py)."""
import numpy as np


class Policy:
    """A closed-loop policy evaluated by spurdiag.runner.

    The adapter owns everything model-specific: observation preprocessing (including the
    180-degree image rotation of the LIBERO evaluation scripts), the prompt template,
    action chunking and un-normalization. Copy these from the model's official LIBERO
    evaluation code.
    """

    max_steps = None  # None -> layouts.MAX_STEPS; X-VLA sets 800

    def reset(self):
        """Called at the start of every episode. Clear action chunks and history."""

    def act(self, obs, instruction):
        """Return one 7-dof LIBERO action (float array of shape (7,)) for this step.

        obs is the raw LIBERO observation dict (agentview_image, robot0_eye_in_hand_image,
        robot0_eef_pos, robot0_eef_quat, robot0_gripper_qpos, ...). instruction is the
        protocol string from layouts.instruction_for.
        """
        raise NotImplementedError


def make_policy_from_module(name, **kwargs):
    """Import models/<name>/adapter.py and call its make_policy(**kwargs)."""
    import importlib
    mod = importlib.import_module(f"models.{name}.adapter")
    policy = mod.make_policy(**kwargs)
    assert isinstance(policy, Policy) or (hasattr(policy, "reset") and hasattr(policy, "act"))
    return policy


def as_action(a):
    return np.asarray(a, np.float32).reshape(-1)[:7]
