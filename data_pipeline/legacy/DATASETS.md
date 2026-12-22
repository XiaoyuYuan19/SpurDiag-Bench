# SpurDiag-Bench data layout (Roihu + Triton annex, 2026-08-26)

Two trees. Do not mix them.

## `data/` — SpurDiag scenes + collector dumps

bddl, init_files, demos_*.npz, gt, obs. This is the benchmark/raw collection.

## `datasets/` — converted training sets (gitignored)

| dir | format | used by |
|---|---|---|
| `datasets/lerobot/` | LeRobot parquet + video | pi0, JEPA, OpenVLA, UniVLA, X-VLA |
| `datasets/tfds/` | RLDS / TFDS | MemoryVLA, UniVLA, OpenVLA, **OpenVLA-OFT** |
| `datasets/dreamvla_native/` | DreamVLA per-episode hdf5 | DreamVLA |

`env.sh`:

```
export HF_LEROBOT_HOME="$_HERE/datasets/lerobot"
export TFDS_DATA_DIR="$_HERE/datasets/tfds"
```

DreamVLA also sets `DREAMVLA_NATIVE_DATA` in `experiments/23_dreamvla/roihu_env.sh`.

Canonical 4× basket holeout (1897):

- LeRobot: `datasets/lerobot/local/spurdiag_basket_4x_no_noops_1.0.0_lerobot`
- RLDS/TFDS (OFT/OpenVLA/UniVLA): `datasets/tfds/spurdiag_basket_no_noops/1.1.0`

Do not `mv` the image-backed `spurdiag_oracledemos_basket_holeout_4x`.
Stock LIBERO-Object RLDS (OFT fidelity train): `datasets/tfds/libero_object_no_noops`.

Triton annex copies only the OFT working set; Roihu keeps the rest. See `docs/TRITON_ANNEX.md`.

## Outside the repo

| path | what |
|---|---|
| `<xyuan>/hf_cache` | HuggingFace Hub cache (`HF_HOME`). Sibling of the repo. Roihu: `/scratch/project_2019711/xyuan/hf_cache`. Triton: `/scratch/cs/sentientai-behavior/xyuan/hf_cache`. Runtime weights live in `backbone/`; cache is download leftovers. Missing Hub files re-download. |
| `/scratch/project_2019711/xyuan/LLM2QSE` | course project, not SpurDiag |
| `/scratch/project_2019711/xyuan/.recycle/2026-08-26/` | mv-not-rm recycle (eval_ood_bundles, xvla_data, libero_raw, miniforge, uv caches) |
| `/scratch/project_2019711/xyuan/MOVED.txt` | single move log |

## `backbone/` vs `hf_cache`

Working checkpoints (official PT copies + our finetunes) are under `backbone/<model>/`. `hf_cache` is HuggingFace `from_pretrained` blob storage and often duplicates those files. pi0/pi0.5 use `backbone/openpi_cache`, not `hf_cache`.
