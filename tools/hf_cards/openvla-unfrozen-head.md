---
license: mit
base_model: openvla/openvla-7b-finetuned-libero-object
tags:
- robotics
- vla
- libero
- spurdiag-bench
---

# SpurDiag-Bench: OpenVLA, unfrozen-head fine-tune

Fine-tuned checkpoint released with the paper *SpurDiag-Bench* (ICLR 2027).
Code, layouts and evaluation protocol: https://github.com/XiaoyuYuan19/SpurDiag-Bench

| | |
|---|---|
| Base checkpoint | `openvla/openvla-7b-finetuned-libero-object` |
| Arm | unfrozen head (OpenVLA has no detachable action head; its actions are discrete tokens of the autoregressive VLM, so this is its only fine-tuned arm) |
| Training data | the 1,897 scripted SpurDiag-Bench demonstrations (`spurdiag_basket_no_noops`, RLDS), targets sampled over the full workspace, held-out circle removed |
| Recipe | official OpenVLA LIBERO fine-tuning recipe: LoRA r=32, lr 5e-4, batch 128, 20k steps, image augmentation; LoRA merged into the released weights |
| Paper | Appendix C (fine-tuning hyperparameters), Table 2 (results) |

## Contents

The merged model (`model-0000*-of-00004.safetensors`, `config.json`, `modeling_prismatic.py`,
`configuration_prismatic.py`) and the processor / tokenizer files. `dataset_statistics.json`
holds the un-normalization statistics; the key is `spurdiag_basket_no_noops`.

## Evaluation

```bash
# in the SpurDiag-Bench repository, after creating env.sh
export OPENVLA_ROOT=...            # clone of openvla at the pinned commit (docs/BACKBONES.md)
CKPT=Xiaoyu19/spurdiag-openvla-unfrozen-head UNNORM_KEY=spurdiag_basket_no_noops bash models/openvla/eval.sh
```

## Citation

```bibtex
@inproceedings{spurdiag2027,
  title     = {SpurDiag-Bench: Diagnosing Spurious Correlations in Vision-Language-Action Models},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
