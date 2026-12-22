# Results reported in the paper

Use these numbers to check a reproduction. With 1080 episodes, the standard error of a
success rate near 15% is about 1.1 points.

## Released checkpoints, no fine-tuning (Table 1 of the paper)

Success rate (%) on official LIBERO-Object (10 tasks × 50 episodes, measured with each
model's official evaluation code; 20 episodes per task for DreamVLA as fixed in its
code) and on SpurDiag-Bench (180 layouts × 6 instructions).

| Model | Released checkpoint | LIBERO-Object, reported | LIBERO-Object, ours | SpurDiag-Bench |
|---|---|---|---|---|
| OpenVLA | `openvla/openvla-7b-finetuned-libero-object` | 88.4 | 85.4 | 10.6 |
| OpenVLA-OFT | `moojink/openvla-7b-oft-finetuned-libero-object` | 98.4 | 97.2 | 14.9 |
| UniVLA | `qwbu/univla-7b-224-sft-libero` (`univla-libero-object`) | 96.8 | 96.4 | 12.5 |
| X-VLA | `2toINF/X-VLA-Libero` | 98.6 | 98.2 | 14.2 |
| FLOWER | `mbreuss/flower_libero_object` | 99.1 | 99.8 | 15.3 |
| π0 | openpi `pi0_libero` | 98.8 | 97.8 | 15.5 |
| π0.5 | openpi `pi05_libero` | 98.4 | 98.2 | 21.9 |
| MemoryVLA | `shihao1895/memvla-libero-object` | 98.4 | 97.4 | 13.8 |
| DreamVLA | `WenyaoZhang/DreamVLA` (`libero_obj_94.pth`) | 94.0 | 96.5 | 15.6 |
| Spatial-Forcing | `haofuly/spatial-forcing-7b-finetuned-libero-object` | 99.6 | 99.2 | 14.3 |
| RynnVLA-002 | `Alibaba-DAMO-Academy/RynnVLA-002` (`VLA_model_256/libero_object`) | 99.8 | 95.8 | 12.7 |
| VLA-JEPA | `ginwind/VLA-JEPA` (`LIBERO/VLA-JEPA-LIBERO.pt`) | 99.6 | 99.4 | 16.3 |

A policy that picks one of the six objects without reading the instruction scores 16.7%.

## Reproduction with this repository

Runs of `models/<name>/eval.sh` on a fresh clone (one GH200 per shard, 18 shards), compared
with the paper's number above:

| Model | This repository | Paper | Date |
|---|---|---|---|
| π0.5 | 22.3 (241/1080); target in its home slot 50.6, elsewhere 16.7 | 21.9 | 2026-12-22 |
| UniVLA | 12.5 (120/960, 160 of 180 layouts; the remaining 20 are queued); home slot 45.9, elsewhere 5.9 | 12.5 | 2026-12-22 |

## Fine-tuned checkpoints (Sec. 5, Appendix C)

Seven models were fine-tuned on the 1897 scripted demonstrations
(`data_pipeline/`), starting from the released LIBERO-Object checkpoint and using the
model's official LIBERO fine-tuning recipe. Two arms per model: *frozen head* (the action
module is frozen; vision-language pathway updated) and *unfrozen head* (same data and
hyperparameters, action module also updated). OpenVLA has no detachable action head and
has only the unfrozen-head arm.

| Model | Frozen module | Update | LR | Batch | Steps |
|---|---|---|---|---|---|
| OpenVLA | — | LoRA r=32 | 5e-4 | 128 | 20k |
| UniVLA | action decoder | LoRA r=32 | 3.5e-4 | 128 | 30k |
| X-VLA | action head | full, grouped LR | 1e-4 / 1e-5 | 128 | 20k |
| π0 | action expert | full | 2.5e-5 | 32 | 50k |
| π0.5 | action expert | LoRA r=16 | 2.5e-5 | 16 | 6k |
| MemoryVLA | DiT-L | full | 2e-5 | 256 | 14k |
| VLA-JEPA | action model | full, grouped LR | 1e-5 / 1e-4 / 3e-5 | 256 | 22k |

The success rates of these checkpoints are in Table 2 of the paper; the checkpoints
themselves are on Hugging Face (see `models/<name>/finetune/README.md`).
