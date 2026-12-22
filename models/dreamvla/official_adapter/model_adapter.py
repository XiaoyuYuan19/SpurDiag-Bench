"""Standalone adapter around the official DreamVLA implementation.

The official evaluator assumes torch.distributed/DDP and exposes no feature
API.  This adapter loads the same checkpoint in a single process, preserves
the official seven-frame history/action-chunk semantics, and captures the
representations needed by Table 2 without modifying the vendored upstream
checkout under ``backbone/``.
"""

from __future__ import annotations

import collections
import contextlib
import os
import pathlib
import sys
from typing import Any

import numpy as np

# DreamVLA has one legacy ``np.int`` use in its timestep sampler. Roihu's
# aarch64 PyTorch wheels require a newer NumPy C API than the upstream 1.23
# pin, so provide the removed alias at the adapter boundary.
if "int" not in np.__dict__:
    np.int = int  # type: ignore[attr-defined]

try:
    from .config import ModelConfig
except ImportError:  # direct script execution
    from config import ModelConfig


def _official_imports(root: pathlib.Path):
    root = root.resolve()
    if not (root / "models" / "dreamvla_model.py").is_file():
        raise FileNotFoundError(f"not an official DreamVLA checkout: {root}")
    sys.path.insert(0, str(root))
    try:
        import clip
        import torch
        from models.dreamvla_model import DreamVLA
        from utils.data_utils import preprocess_image, preprocess_text_calvin
    finally:
        sys.path.pop(0)
    return torch, clip, DreamVLA, preprocess_image, preprocess_text_calvin


def _strip_ddp_prefix(state: dict[str, Any]) -> dict[str, Any]:
    return {key.removeprefix("module."): value for key, value in state.items()}


@contextlib.contextmanager
def _working_directory(path: pathlib.Path):
    """Resolve upstream relative checkpoint paths without leaking cwd changes."""

    previous = pathlib.Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


class FeatureCapture:
    """Forward hooks for final MAE tokens, projected tokens and GPT-2 blocks."""

    def __init__(self, model: Any, config: ModelConfig, torch: Any):
        self.model = model
        self.config = config
        self.torch = torch
        self.vision_primary = None
        self.projected_primary = None
        self.gpt_layers: list[Any] = [None] * len(model.transformer_backbone.h)
        self.handles = [
            model.perceiver_resampler.register_forward_pre_hook(self._resampler_hook),
            model.image_primary_projector.register_forward_hook(self._projector_hook),
            *[
                block.register_forward_hook(self._gpt_hook(index))
                for index, block in enumerate(model.transformer_backbone.h)
            ],
        ]

    def _resampler_hook(self, _module, inputs):
        # DreamVLA calls the shared resampler for primary and wrist in that order.
        # Capture only the first call: [B*S, 1, 1, 196, 768].
        if self.vision_primary is None:
            self.vision_primary = inputs[0].detach()

    def _projector_hook(self, _module, _inputs, output):
        self.projected_primary = output.detach()

    def _gpt_hook(self, index: int):
        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, (tuple, list)) else output
            self.gpt_layers[index] = hidden.detach()

        return hook

    def clear(self):
        self.vision_primary = None
        self.projected_primary = None
        self.gpt_layers = [None] * len(self.gpt_layers)

    def export(self, batch: int, steps: int, selected_step: int) -> dict[str, np.ndarray]:
        if (
            self.vision_primary is None
            or self.projected_primary is None
            or any(value is None for value in self.gpt_layers)
        ):
            raise RuntimeError("feature hooks did not observe a complete DreamVLA forward pass")
        query = self.config.num_resampler_query
        vision = self.vision_primary.reshape(batch, steps, 196, -1)
        projected = self.projected_primary.reshape(batch, steps, query, self.config.hidden_dim)
        tokens_per_step = self.gpt_layers[0].shape[1] // steps
        if tokens_per_step * steps != self.gpt_layers[0].shape[1]:
            raise RuntimeError("GPT token count is not divisible by sequence length")
        primary_slice = slice(2, 2 + query)  # text, state, then primary-image tokens
        action_slice = slice(tokens_per_step - self.config.action_pred_steps, tokens_per_step)
        primary, action = [], []
        for value in self.gpt_layers:
            value = value.reshape(batch, steps, tokens_per_step, self.config.hidden_dim)
            primary.append(value[:, selected_step, primary_slice])
            action.append(value[:, selected_step, action_slice])

        def numpy(value):
            return value.detach().float().cpu().numpy()

        return {
            "vision_primary": numpy(vision[:, selected_step]),
            "projected_primary": numpy(projected[:, selected_step]),
            "gpt_primary": numpy(self.torch.stack(primary, 1)),
            "gpt_action": numpy(self.torch.stack(action, 1)),
        }

    def close(self):
        for handle in self.handles:
            handle.remove()


class DreamVLAPolicy:
    def __init__(
        self,
        *,
        root: str | pathlib.Path,
        checkpoint: str | pathlib.Path,
        vit_checkpoint: str | pathlib.Path,
        device: str = "cuda",
        config: ModelConfig = ModelConfig(),
        capture_features: bool = False,
        phase: str = "evaluate",
        bf16_vision_encoder: bool = False,
    ):
        self.root = pathlib.Path(root)
        self.config = config
        torch, clip, DreamVLA, preprocess_image, preprocess_text = _official_imports(self.root)
        self.torch = torch
        self.clip = clip
        self.preprocess_image = preprocess_image
        self.preprocess_text = preprocess_text
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")

        # DreamVLA resolves CLIP and a few optional assets relative to cwd.
        # Constrain that upstream behavior to its checkout without forcing every
        # caller or Slurm script to cd into the backbone first.
        with _working_directory(self.root):
            self.model = DreamVLA(
                finetune_type="libero_object",
                clip_device=self.device,
                vit_checkpoint_path=str(vit_checkpoint),
                sequence_length=config.sequence_length,
                num_resampler_query=config.num_resampler_query,
                num_obs_token_per_image=config.num_obs_token_per_image,
                calvin_input_image_size=config.image_size,
                patch_size=16,
                action_pred_steps=config.action_pred_steps,
                obs_pred=True,
                transformer_layers=config.transformer_layers,
                hidden_dim=config.hidden_dim,
                transformer_heads=config.transformer_heads,
                phase=phase,
                gripper_width=True,
                use_dit_head=True,
                sam_feat_pred=True,
                attn_implementation="sdpa",
            ).float()
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = payload.get("model_state_dict", payload)
        missing, unexpected = self.model.load_state_dict(_strip_ddp_prefix(state), strict=False)
        if unexpected:
            raise RuntimeError(f"unexpected checkpoint keys (first 10): {unexpected[:10]}")
        # Official DreamVLA checkpoints are written by ``get_checkpoint``,
        # which deletes every requires_grad=False parameter. Those parameters
        # are restored above from the dedicated MAE/CLIP checkpoints or are
        # deterministic masks/position grids built by the constructor.
        allowed_exact = {
            "attention_mask",
            "image_decoder_position_embedding",
            "sam_decoder_position_embedding",
        }
        missing_unexpected = [
            name
            for name in missing
            if name not in allowed_exact
            and "position_ids" not in name
            and not name.startswith(("vision_encoder.", "clip_model."))
        ]
        if missing_unexpected:
            raise RuntimeError(
                f"missing checkpoint keys (first 10): {missing_unexpected[:10]}"
            )
        self.model.clip_model.requires_grad_(False)
        self.model.vision_encoder.requires_grad_(False)
        if bf16_vision_encoder:
            # Match the released DreamVLA LIBERO evaluation scripts, which run
            # fp32 globally but keep the frozen MAE vision encoder in bf16.
            self.model.vision_encoder.bfloat16()
        self.model.to(self.device)
        self.model._init_model_type()
        self.model.eval()
        self.capture = FeatureCapture(self.model, config, torch) if capture_features else None
        self.reset()

    def reset(self):
        length = self.config.sequence_length
        self.images = collections.deque(maxlen=length)
        self.wrist_images = collections.deque(maxlen=length)
        self.states = collections.deque(maxlen=length)
        self.prompt_tokens = None
        self.action_history: collections.deque[np.ndarray] = collections.deque(
            maxlen=self.config.action_pred_steps
        )

    def _image_tensor(self, image: np.ndarray):
        from PIL import Image

        fn = lambda values: self.preprocess_image(values, image_processor=self.model.image_processor)
        return fn([Image.fromarray(np.asarray(image, dtype=np.uint8))]).unsqueeze(1)

    def _text_tensor(self, prompt: str):
        return self.preprocess_text([prompt], tokenizer=self.clip).unsqueeze(1)

    def predict_chunk(
        self,
        *,
        image: np.ndarray,
        wrist_image: np.ndarray,
        state: np.ndarray,
        prompt: str,
        return_features: bool = False,
        discretize_gripper: bool = True,
    ) -> tuple[np.ndarray, dict[str, np.ndarray] | None]:
        torch = self.torch
        image_tensor = self._image_tensor(image)
        wrist_tensor = self._image_tensor(wrist_image)
        state_tensor = torch.as_tensor(state, dtype=torch.float32).reshape(1, 1, 8)
        if self.prompt_tokens is None:
            self.prompt_tokens = self._text_tensor(prompt)
        self.images.append(image_tensor)
        self.wrist_images.append(wrist_tensor)
        self.states.append(state_tensor)
        observed = len(self.images)

        def padded(queue):
            values = list(queue)
            values.extend([values[-1]] * (self.config.sequence_length - len(values)))
            return torch.cat(values, dim=1)

        primary = padded(self.images).to(self.device)
        wrist = padded(self.wrist_images).to(self.device)
        states = padded(self.states).to(self.device)
        text = self.prompt_tokens.repeat(1, self.config.sequence_length, 1).to(self.device)
        selected = observed - 1 if observed < self.config.sequence_length else self.config.sequence_length - 1
        if self.capture:
            self.capture.clear()
        with torch.inference_mode():
            output = self.model(
                image_primary=primary,
                image_wrist=wrist,
                state=states,
                text_token=text,
                action=torch.zeros(1, self.config.sequence_length, 7, device=self.device),
                mode="test",
            )
        arm, gripper = output[0], output[1]
        chunk = torch.cat((arm[:, selected], gripper[:, selected]), dim=-1)[0]
        if discretize_gripper:
            chunk[:, -1] = torch.where(chunk[:, -1] > 0.5, 1.0, -1.0)
        features = None
        if return_features:
            if self.capture is None:
                raise RuntimeError("construct policy with capture_features=True")
            features = self.capture.export(batch=1, steps=self.config.sequence_length, selected_step=selected)
            features = {key: value[0] for key, value in features.items()}
        return chunk.detach().float().cpu().numpy(), features

    def predict_action(
        self,
        *,
        image: np.ndarray,
        wrist_image: np.ndarray,
        state: np.ndarray,
        prompt: str,
        ensembling_temp: float = 0.01,
    ) -> np.ndarray:
        """Predict one action with the official overlapping-chunk ensemble."""

        chunk, _ = self.predict_chunk(
            image=image,
            wrist_image=wrist_image,
            state=state,
            prompt=prompt,
            discretize_gripper=False,
        )
        self.action_history.append(chunk)
        count = len(self.action_history)
        candidates = np.stack(
            [prediction[count - 1 - index] for index, prediction in enumerate(self.action_history)]
        )
        weights = np.exp(-float(ensembling_temp) * np.arange(count, dtype=np.float64))
        weights /= weights.sum()
        action = np.sum(candidates * weights[:, None], axis=0)
        action[-1] = 1.0 if action[-1] > 0.5 else -1.0
        return action.astype(np.float32)

    def close(self):
        if self.capture is not None:
            self.capture.close()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
        return False
