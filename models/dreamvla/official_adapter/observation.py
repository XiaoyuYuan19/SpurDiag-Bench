"""The single SpurDiag-to-DreamVLA data translation boundary.

SpurDiag demonstrations were cached immediately before ``env.step(action)``
with both cameras stored as ``raw[::-1, ::-1]`` and end-effector orientation
stored as an axis-angle vector.  DreamVLA's official LIBERO converter writes
the observation and action at the same source index, while its online
evaluator consumes the current observation and converts the end-effector
quaternion to Euler XYZ.  The official translation therefore keeps timestep
``t`` paired with action ``t`` and converts axis-angle state to Euler XYZ.

Keeping this contract explicit prevents post-action label leakage and a
training/evaluation state-representation mismatch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


RotationRepresentation = Literal["axis_angle", "euler_xyz"]
TemporalAlignment = Literal["post_action", "causal"]
GripperRepresentation = Literal["signed", "binary"]


def quaternion_xyzw_to_euler_xyz(quaternion: np.ndarray) -> np.ndarray:
    x, y, z, w = np.asarray(quaternion, dtype=np.float64)
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sin_pitch = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(sin_pitch)
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.asarray([roll, pitch, yaw], dtype=np.float32)


def axis_angle_to_euler_xyz(axis_angle: np.ndarray) -> np.ndarray:
    value = np.asarray(axis_angle, dtype=np.float64)
    angle = float(np.linalg.norm(value))
    if angle < 1e-12:
        quaternion = np.asarray([0.0, 0.0, 0.0, 1.0])
    else:
        quaternion = np.concatenate((value / angle * np.sin(angle / 2.0), [np.cos(angle / 2.0)]))
    return quaternion_xyzw_to_euler_xyz(quaternion)


@dataclass(frozen=True)
class DreamVLADataTranslator:
    """Translate cached SpurDiag rows into one documented DreamVLA contract.

    ``post_action`` means translated step ``t`` uses source observation
    ``t + 1`` and source action ``t``.  ``causal`` keeps both source indices at
    ``t``.  DreamVLA's official LIBERO training and evaluation paths both use
    the causal contract.
    """

    name: str
    rotation_representation: RotationRepresentation
    temporal_alignment: TemporalAlignment

    @property
    def observation_offset(self) -> int:
        return 1 if self.temporal_alignment == "post_action" else 0

    def source_indices(self, translated_step: int) -> tuple[int, int]:
        """Return ``(observation_index, action_index)`` for one output step."""

        if translated_step < 0:
            raise IndexError(f"translated step must be non-negative: {translated_step}")
        return translated_step + self.observation_offset, translated_step

    def translated_episode_length(self, source_length: int) -> int:
        """Number of complete observation/action pairs available for export."""

        if source_length < 0:
            raise ValueError(f"source length must be non-negative: {source_length}")
        return max(0, source_length - self.observation_offset)

    def window_count(
        self,
        source_length: int,
        *,
        observation_span: int,
        action_span: int,
    ) -> int:
        """Count complete source windows without padding or synthetic no-ops.

        A window beginning at source action ``t`` consumes observations
        ``t + observation_offset .. + observation_span - 1`` and actions
        ``t .. + action_span - 1``.
        """

        if observation_span <= 0 or action_span <= 0:
            raise ValueError("observation_span and action_span must be positive")
        last_relative_index = max(
            self.observation_offset + observation_span - 1,
            action_span - 1,
        )
        return max(0, source_length - last_relative_index)

    def translate_cached_observation(
        self,
        image: np.ndarray,
        wrist_image: np.ndarray,
        state: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return model-ready primary image, wrist image, and 8-D state."""

        converted_state = np.asarray(state, dtype=np.float32).copy()
        if converted_state.shape != (8,):
            raise ValueError(f"expected SpurDiag state [8], got {converted_state.shape}")
        if self.rotation_representation == "euler_xyz":
            converted_state[3:6] = axis_angle_to_euler_xyz(converted_state[3:6])
        elif self.rotation_representation != "axis_angle":
            raise ValueError(
                f"unsupported rotation representation: {self.rotation_representation}"
            )

        source_primary = np.asarray(image)
        source_wrist = np.asarray(wrist_image)
        if source_primary.ndim != 3 or source_wrist.ndim != 3:
            raise ValueError(
                "expected HWC camera arrays, got "
                f"primary={source_primary.shape}, wrist={source_wrist.shape}"
            )
        # The cache contains raw[::-1, ::-1].  DreamVLA consumes
        # agentview[::-1] for primary and raw for wrist.
        primary = np.ascontiguousarray(source_primary[:, ::-1])
        wrist = np.ascontiguousarray(source_wrist[::-1, ::-1])
        return primary, wrist, converted_state

    @staticmethod
    def translate_actions(
        actions: np.ndarray,
        *,
        gripper_representation: GripperRepresentation,
    ) -> np.ndarray:
        """Validate 7-D LIBERO actions and select the gripper encoding.

        DreamVLA's native HDF5 files store signed ``-1/+1`` commands, while
        the model loss consumes binary ``0/1`` labels.
        """

        converted = np.asarray(actions, dtype=np.float32).copy()
        if converted.ndim < 1 or converted.shape[-1] != 7:
            raise ValueError(f"expected actions ending in dimension 7, got {converted.shape}")
        if not np.isfinite(converted).all():
            raise ValueError("actions contain non-finite values")
        if np.any(converted < -1.0001) or np.any(converted > 1.0001):
            raise ValueError("DreamVLA expects normalized actions in [-1, 1]")
        if gripper_representation == "binary":
            converted[..., -1] = (converted[..., -1] + 1.0) / 2.0
        elif gripper_representation != "signed":
            raise ValueError(f"unsupported gripper representation: {gripper_representation}")
        return converted

    @staticmethod
    def model_images_to_native_disk(
        primary: np.ndarray, wrist: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Encode model-ready images for DreamVLA's ``DiskLiberoDataset``.

        The upstream loader flips ``image_primary.jpg`` vertically and reads
        ``image_wrist.jpg`` unchanged.
        """

        return np.ascontiguousarray(np.asarray(primary)[::-1]), np.ascontiguousarray(wrist)


OFFICIAL_TRAINING_TRANSLATOR = DreamVLADataTranslator(
    name="official_training",
    rotation_representation="euler_xyz",
    temporal_alignment="causal",
)

# The incorrectly labelled v2 conversion is retained only for controlled
# ablations and reproducibility of already-completed negative experiments.
LEGACY_POST_ACTION_AXIS_ANGLE_TRANSLATOR = DreamVLADataTranslator(
    name="legacy_post_action_axis_angle",
    rotation_representation="axis_angle",
    temporal_alignment="post_action",
)

# Backward-compatible name used by earlier on-the-fly adapters.  Its semantics
# now match the corrected official contract, but the alias keeps old configs
# reproducible without silently selecting the post-action conversion.
LEGACY_CAUSAL_EULER_TRANSLATOR = DreamVLADataTranslator(
    name="legacy_causal_euler",
    rotation_representation="euler_xyz",
    temporal_alignment="causal",
)

TRANSLATION_PROFILES = {
    translator.name: translator
    for translator in (
        OFFICIAL_TRAINING_TRANSLATOR,
        LEGACY_POST_ACTION_AXIS_ANGLE_TRANSLATOR,
        LEGACY_CAUSAL_EULER_TRANSLATOR,
    )
}


def translation_profile(name: str) -> DreamVLADataTranslator:
    try:
        return TRANSLATION_PROFILES[name]
    except KeyError as error:
        raise ValueError(
            f"unknown DreamVLA translation profile {name!r}; "
            f"expected one of {sorted(TRANSLATION_PROFILES)}"
        ) from error


def openpi_cache_to_dreamvla(
    image: np.ndarray,
    wrist_image: np.ndarray,
    state: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Translate a cached observation for DreamVLA online inference.

    This compatibility wrapper uses the same Euler/current-observation
    semantics as the official training converter.
    """

    return OFFICIAL_TRAINING_TRANSLATOR.translate_cached_observation(
        image, wrist_image, state
    )


def libero_obs_to_dreamvla(obs: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    primary = np.ascontiguousarray(obs["agentview_image"][::-1])
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"])
    state = np.concatenate(
        (
            obs["robot0_eef_pos"],
            quaternion_xyzw_to_euler_xyz(obs["robot0_eef_quat"]),
            obs["robot0_gripper_qpos"],
        )
    ).astype(np.float32)
    return primary, wrist, state
