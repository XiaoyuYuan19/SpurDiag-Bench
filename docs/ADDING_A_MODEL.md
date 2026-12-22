# Evaluating a new model

A model enters SpurDiag-Bench through one adapter. The adapter owns everything that is
model-specific; the layouts, instructions, horizon, success test and metrics are shared
and must not be changed.

## 1. Set up the official code

Install the model's official repository and its LIBERO evaluation dependencies in its own
virtual environment. Do not share environments between models; the twelve models here
need different versions of `transformers`, `torch` and LIBERO.

## 2. Write the adapter

Create `models/<name>/adapter.py` implementing the policy interface of
`spurdiag/policy.py`:

```python
class Policy:
    def reset(self, instruction: str) -> None: ...
    def act(self, obs: dict) -> np.ndarray:  # 7-dof LIBERO action, one step
        ...
```

`obs` carries the two LIBERO camera images (`agentview_image`, `robot0_eye_in_hand_image`,
256×256, already rotated 180° as in the official LIBERO scripts), the proprioceptive
state, and the step index. If the model predicts action chunks, the adapter buffers
them and returns one action per call, exactly as the model's official LIBERO client does.

Copy observation preprocessing, prompt formatting, chunk handling and un-normalization
from the model's official LIBERO evaluation script. The adapters in `models/*/` do
this; the shortest ones are good templates.

If the official code serves the policy over a socket (openpi, X-VLA, MemoryVLA,
VLA-JEPA), the adapter is a client and `eval.sh` starts the server first.

## 3. Register the checkpoint

`models/<name>/eval.sh` sets the checkpoint path (or Hugging Face id), the un-normalization
key and any model flags, then calls the runner:

```bash
python -m spurdiag.runner --model <name> --tag base --out results/<name>/base
```

## 4. Run and aggregate

```bash
bash models/<name>/eval.sh
python -m spurdiag.aggregate results/<name>/base
```

The runner writes one JSON per episode (`layout`, `target`, `success`, `grasped_object`,
`steps`) and the aggregate prints SR and the failure decomposition.

## 5. Check fidelity first

Before trusting a SpurDiag number, run the model on official LIBERO-Object through the
same adapter (`--suite libero_object`). The result must match the model's reported
LIBERO-Object score to within about 2 points. All twelve adapters here pass this check
(`docs/RESULTS.md`).
