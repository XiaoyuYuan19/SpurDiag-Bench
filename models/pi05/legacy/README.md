# Reproduction reference files

The vendored openpi tree lives under `backbone/` which is gitignored, so its
training config is not tracked. This is a reference copy.

- `openpi_training_config.py` -> copy back to
  `backbone/openpi/src/openpi/training/config.py`.
  Contains the TrainConfigs used in the paper, incl.
  `pi05_libero_oracle_holeout_frozenact` (freeze action expert + Gemma base;
  train SigLIP + projector + Gemma-LoRA). Edit the absolute /scratch paths.

Data pipeline: oracle_collect.py (scripted controller demos) ->
convert_oracle.py (-> LeRobot dataset local/spurdiag_oracledemos*, fps=10,
image/wrist 256x256, state 8-dim, actions 7-dim) -> openpi train.
Eval: experiments/14_1_fullgrid/rollout_grid.py served via serve_decorr.py.
