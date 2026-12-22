"""Shared DreamVLA/SpurDiag constants."""

from __future__ import annotations

from dataclasses import dataclass


OBJECTS = (
    "milk_1",
    "bbq_sauce_1",
    "chocolate_pudding_1",
    "orange_juice_1",
    "butter_1",
    "tomato_sauce_1",
)
SHORT = {
    "milk_1": "mil",
    "bbq_sauce_1": "bbq",
    "chocolate_pudding_1": "cho",
    "orange_juice_1": "ora",
    "butter_1": "but",
    "tomato_sauce_1": "tom",
}
PROMPTS = {
    "milk_1": "Pick the milk and place it in the basket",
    "bbq_sauce_1": "Pick the bbq sauce and place it in the basket",
    "chocolate_pudding_1": "Pick the chocolate pudding and place it in the basket",
    "orange_juice_1": "Pick the orange juice and place it in the basket",
    "butter_1": "Pick the butter and place it in the basket",
    "tomato_sauce_1": "Pick the tomato sauce and place it in the basket",
}


@dataclass(frozen=True)
class ModelConfig:
    sequence_length: int = 7
    num_resampler_query: int = 16
    action_pred_steps: int = 3
    transformer_layers: int = 24
    hidden_dim: int = 1024
    transformer_heads: int = 16
    # Official DreamVLA argparse/pretraining default. It must stay square
    # because the upstream decoder builds a 2-D sin/cos grid from sqrt(N).
    num_obs_token_per_image: int = 9
    image_size: int = 224


def target_slot(order: list[str] | tuple[str, ...], target: str) -> int:
    return list(order).index(SHORT[target])
