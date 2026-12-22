# OpenVLA-OFT: fine-tuned checkpoints

Both arms start from the released LIBERO-Object checkpoint and train on the 1897
scripted demonstrations (`data_pipeline/`) with the official recipe
(`docs/RESULTS.md`, Appendix C of the paper).

| Arm | Hugging Face | Status |
|---|---|---|
| frozen head | `Xiaoyu19/spurdiag-openvla-oft-frozen-head` | upload pending |
| unfrozen head | `Xiaoyu19/spurdiag-openvla-oft-unfrozen-head` | upload pending |
Hyperparameters and steps: `docs/RESULTS.md`. Launcher used for the paper runs:
`../legacy/run_basket_roihu_8gpu.sbatch`. To evaluate a fine-tuned checkpoint, download it and pass its path as
`CKPT` to `../eval.sh` (plus the model-specific keys named in `../README.md`, e.g.
`UNNORM_KEY=spurdiag_basket_no_noops` for the OpenVLA family, `GRIP_MODE=norm` for VLA-JEPA).
