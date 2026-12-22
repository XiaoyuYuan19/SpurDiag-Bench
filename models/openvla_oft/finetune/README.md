# OpenVLA-OFT: fine-tuned checkpoints

Both arms start from the released LIBERO-Object checkpoint and train on the 1897
scripted demonstrations (`data_pipeline/`) with the official recipe
(`docs/RESULTS.md`, Appendix C of the paper).

| Arm | Hugging Face | Steps |
|---|---|---|
| frozen head | *(upload pending)* | see docs/RESULTS.md |
| unfrozen head | *(upload pending)* | see docs/RESULTS.md |

Launcher used for the paper runs: `../legacy/run_basket_roihu_8gpu.sbatch`.
