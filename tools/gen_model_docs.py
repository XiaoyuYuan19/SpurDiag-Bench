"""Generate models/<name>/README.md, eval.sh, finetune/README.md and docs/BACKBONES.md
from one table. Run from the repository root."""
import os
import textwrap

# name, display, upstream url, pinned commit, base checkpoint, interface, legacy client,
# legacy launcher, fine-tune launcher (None if not fine-tuned), notes
MODELS = [
    ("pi0", "π0", "https://github.com/Physical-Intelligence/openpi", "15a9616",
     "openpi `pi0_libero` (gs://openpi-assets/checkpoints/pi0_libero)",
     "websocket server (`serve_pi0.py`, openpi policy server) + client",
     "basket_grid_pi0_traj.py", "run_eval_180_mask.sh", "run_basket_frzact_v2.sh",
     "Two environments: the policy server runs in openpi's main `.venv`, the client in `examples/libero/.venv` (LIBERO + robosuite). The eval client is `basket_grid_pi0_traj_maskrot.py` in the paper runs (rotation "
     "components of the action are masked for the D_var dump only; the executed action is "
     "unchanged). The openpi patch adds the `pi0_libero_basket_*` training configs and "
     "the frozen-action-expert filter."),
    ("pi05", "π0.5", "https://github.com/Physical-Intelligence/openpi", "15a9616",
     "openpi `pi05_libero`",
     "websocket server (openpi policy server) + client",
     "basket_grid_pi05.py", "run_eval_180.sh", "run_23_train.sh",
     "Two environments: the policy server runs in openpi's main `.venv`, the client in `examples/libero/.venv` (LIBERO + robosuite). Fine-tuning config: `legacy/openpi_training_config.py` (LoRA r=16, frozen action "
     "expert and frozen Gemma base, 6k steps)."),
    ("openvla", "OpenVLA", "https://github.com/openvla/openvla", "c8f03f4",
     "`openvla/openvla-7b-finetuned-libero-object`",
     "in-process (the client loads the model)",
     "basket_grid_openvla_traj.py", "basket_grid_openvla_traj.py", "run_basket_ft.sh",
     "No detachable action head: only the unfrozen-head arm exists. The patch registers "
     "the `spurdiag_basket_no_noops` RLDS dataset in `configs.py` / `mixtures.py` / "
     "`transforms.py`."),
    ("openvla_oft", "OpenVLA-OFT", "https://github.com/moojink/openvla-oft", "e4287e9",
     "`moojink/openvla-7b-oft-finetuned-libero-object`",
     "in-process",
     "basket_grid_oft.py", "run_sr180.sbatch", "run_basket_roihu_8gpu.sbatch",
     "Needs the transformers fork required by the official OpenVLA-OFT code "
     "(bidirectional attention for parallel decoding); `TF_FORK=1` in the launcher. "
     "`openvla_oft.patch` (from the paper runs) and the working-tree patch register the "
     "RLDS dataset and add the frozen-action-head option (`FREEZE_ACTION_HEAD.md`)."),
    ("spatial_forcing", "Spatial-Forcing", "https://github.com/moojink/openvla-oft", "e4287e9",
     "`haofuly/spatial-forcing-7b-finetuned-libero-object`",
     "in-process, through the OpenVLA-OFT client with `OFT_MODEL=spatialforcing`",
     "../openvla_oft/legacy/basket_grid_oft.py", "run_sr180.sbatch", None,
     "Same code path and transformers fork as OpenVLA-OFT. Evaluated only from the "
     "released checkpoint."),
    ("univla", "UniVLA", "https://github.com/OpenDriveLab/UniVLA", "0ab9e9d",
     "`qwbu/univla-7b-224-sft-libero`, subfolder `univla-libero-object` (+ `action_decoder.pt`)",
     "in-process",
     "basket_grid_univla_traj.py", "run_beval_180.sh", "run_basket_v2.sh",
     "Frozen-head arm freezes the latent action decoder; the training script asserts "
     "zero trainable parameters in it. Use `UNIVLA_ATTN=sdpa`."),
    ("vla_jepa", "VLA-JEPA", "https://github.com/ginwind/VLA-JEPA", "ec8c70f",
     "`ginwind/VLA-JEPA`, file `LIBERO/VLA-JEPA-LIBERO.pt`",
     "policy server (`deployment/model_server/server_policy.py`) + client",
     "grid_eval_jepa_traj.py", "run_grid_jepa.sh", "run30.sh",
     "Apply `patches/0001-*.patch` (PyAV decode branch; needed where decord has no AV1 "
     "support) on top of the pinned commit, then the working-tree patch. The released "
     "checkpoint expects the observation image flipped (`GRIP_MODE=flip`); our "
     "fine-tuned checkpoints use `GRIP_MODE=norm`. Fine-tuning configs: "
     "`legacy/basket_frzact_v2.yaml`, `legacy/basket_oracle_v2.yaml`."),
    ("memoryvla", "MemoryVLA", "https://github.com/shihao1895/MemoryVLA", "d732ea9",
     "`shihao1895/memvla-libero-object`",
     "HTTP server (`deploy.py`) + client",
     "basket_grid_memvla.py", "run_beval180.sh", "run_basket_v2.sh",
     "Server flags from the official LIBERO eval: `--adaptive_ensemble_alpha 0.1 "
     "--cfg_scale 1.5 --action_chunking --action_chunking_window 8`. "
     "Un-normalization key `libero_object_no_noops` for the released checkpoint, "
     "`spurdiag_basket_no_noops` for ours."),
    ("xvla", "X-VLA", "https://github.com/2toinf/X-VLA", "6bc2513",
     "`2toINF/X-VLA-Libero`",
     "HTTP server (`python -m deploy`) + client",
     "basket_grid_xvla_traj.py", "basket_grid_xvla_traj.py", "patch_frzact.py",
     "Absolute end-effector control and an 800-step horizon, as in the official LIBERO "
     "client; the episode ends at the first success. `convert_lerobot_to_xvla.py` "
     "converts the demonstrations to X-VLA's format; `patch_frzact.py` adds the "
     "frozen-head option to `train.py`."),
    ("rynnvla", "RynnVLA-002", "https://github.com/alibaba-damo-academy/RynnVLA-002", "e548ccc",
     "`Alibaba-DAMO-Academy/RynnVLA-002`, subfolder `VLA_model_256/libero_object`; tokenizer `Alpha-VLLM/Lumina-mGPT-7B-768`",
     "in-process",
     "basket_grid_rynnvla.py", "run_sr180.sbatch", None,
     "Config `legacy/his_2_third_view_wrist_w_state_5_256_nopretokenize.yaml`. "
     "No local modification of the upstream code."),
    ("dreamvla", "DreamVLA", "https://github.com/Zhangwenyao1/DreamVLA", "2318020",
     "`WenyaoZhang/DreamVLA`, file `libero_obj_94.pth`",
     "in-process",
     "basket_grid_dreamvla.py", "run_sr180.sbatch", None,
     "`ENSEMBLING_TEMP=0.01` as in the official evaluation. `official_adapter/` is the "
     "paper's model-side wrapper (official imports, CLIP text encoding, MAE ViT, overlapping-chunk "
     "ensemble, observation translation); `adapter.py` plugs it into the runner. The patch touches "
     "`utils/data_utils.py` only."),
    ("flower", "FLOWER", "https://github.com/intuitive-robots/flower_vla_calvin", "acb32ee",
     "`mbreuss/flower_libero_object`",
     "in-process",
     "basket_grid_flower.py", "run_sr180.sbatch", None,
     "The only local change is a build fix in the vendored `pyhash` package."),
]

README = """\
# {display}

| | |
|---|---|
| Upstream | {url} |
| Pinned commit | `{commit}` |
| Released checkpoint | {ckpt} |
| Interface | {iface} |
| Paper client (unchanged) | `legacy/{client}` |
| Launcher used for the paper runs | `legacy/{launcher}` |
| Fine-tuned by us | {ft} |

## Install

```bash
git clone {url} $SPURDIAG_BACKBONES/{name}
cd $SPURDIAG_BACKBONES/{name} && git checkout {commit}
{apply}# create the model's own virtual environment following its README, then install
# LIBERO from the openpi third_party checkout (see docs/BACKBONES.md).
```

## Evaluate on the 180 layouts

```bash
source env.sh
bash models/{name}/eval.sh                   # all 180 layouts -> results/{name}/base/
SCENES=0-17 OUT=results/{name}/shard0 bash models/{name}/eval.sh   # one shard
python -m spurdiag.aggregate results/{name}/base
```

`adapter.py` implements `spurdiag.policy.Policy` with the model's official observation
preprocessing, prompt handling, chunking and un-normalization; `eval.sh` sets the
environment (and starts the policy server where the model has one) and calls
`python -m spurdiag.runner --model {name}`.

## Notes

{notes}
"""

EVAL_HEAD = """\
#!/bin/bash
# {display}: 180 layouts x 6 instructions -> $OUT/<layout>.json (resumable, shardable with SCENES).
# Usage: source env.sh; [SCENES=0-17] [OUT=results/{name}/base] bash models/{name}/eval.sh
# The paper's launcher is legacy/{launcher}; this script runs the same model code through spurdiag.runner.
set -euo pipefail
: "${{SPURDIAG_ROOT:?source env.sh first}}"
cd "$SPURDIAG_ROOT"
SCENES=${{SCENES:-0-179}}
OUT=${{OUT:-$SPURDIAG_RESULTS/{name}/base}}
export MUJOCO_GL=egl TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT"
"""

# per-model body: environment, optional server, python interpreter, runner call
EVAL_BODY = {
    "pi0": """\
export OPENPI_ROOT=${OPENPI_ROOT:-$SPURDIAG_BACKBONES/openpi}
CKPT=${CKPT:-$OPENPI_ROOT/checkpoints/pi0_libero}      # released: gs://openpi-assets/checkpoints/pi0_libero
CONFIG=${CONFIG:-pi0_libero}
PORT=${PORT:-8000}
export PYTHONPATH="$OPENPI_ROOT/third_party/libero:${PYTHONPATH:-}"
"$OPENPI_ROOT/.venv/bin/python" "$OPENPI_ROOT/scripts/serve_policy.py" --env LIBERO --port "$PORT" \\
    policy:checkpoint --policy.config "$CONFIG" --policy.dir "$CKPT" > "$OUT/server.log" 2>&1 &
SRV=$!; trap 'kill $SRV 2>/dev/null' EXIT
sleep 60
# the client needs LIBERO/robosuite: openpi installs them in examples/libero/.venv (uv sync there)
"$OPENPI_ROOT/examples/libero/.venv/bin/python" -m spurdiag.runner --model pi0 --scenes "$SCENES" --out "$OUT" --opt port=$PORT
""",
    "pi05": """\
export OPENPI_ROOT=${OPENPI_ROOT:-$SPURDIAG_BACKBONES/openpi}
CKPT=${CKPT:-$OPENPI_ROOT/checkpoints/pi05_libero}     # released: gs://openpi-assets/checkpoints/pi05_libero
CONFIG=${CONFIG:-pi05_libero}
PORT=${PORT:-8000}
export PYTHONPATH="$OPENPI_ROOT/third_party/libero:${PYTHONPATH:-}"
"$OPENPI_ROOT/.venv/bin/python" "$OPENPI_ROOT/scripts/serve_policy.py" --env LIBERO --port "$PORT" \\
    policy:checkpoint --policy.config "$CONFIG" --policy.dir "$CKPT" > "$OUT/server.log" 2>&1 &
SRV=$!; trap 'kill $SRV 2>/dev/null' EXIT
sleep 60
# the client needs LIBERO/robosuite: openpi installs them in examples/libero/.venv (uv sync there)
"$OPENPI_ROOT/examples/libero/.venv/bin/python" -m spurdiag.runner --model pi05 --scenes "$SCENES" --out "$OUT" --opt port=$PORT
""",
    "openvla": """\
export OPENVLA_ROOT=${OPENVLA_ROOT:-$SPURDIAG_BACKBONES/openvla}
export CKPT=${CKPT:-openvla/openvla-7b-finetuned-libero-object}
export PYTHONPATH="$OPENVLA_ROOT:$SPURDIAG_BACKBONES/openpi/third_party/libero:${PYTHONPATH:-}"
"$OPENVLA_ROOT/.venv/bin/python" -m spurdiag.runner --model openvla --scenes "$SCENES" --out "$OUT"
""",
    "openvla_oft": """\
export OPENVLA_OFT_ROOT=${OPENVLA_OFT_ROOT:-$SPURDIAG_BACKBONES/openvla-oft}
export CKPT=${CKPT:-moojink/openvla-7b-oft-finetuned-libero-object}
export UNNORM_KEY=${UNNORM_KEY:-libero_object_no_noops}
export PYTHONPATH="$OPENVLA_OFT_ROOT:$SPURDIAG_BACKBONES/openpi/third_party/libero:${PYTHONPATH:-}"
"$OPENVLA_OFT_ROOT/.venv/bin/python" -m spurdiag.runner --model openvla_oft --scenes "$SCENES" --out "$OUT"
""",
    "spatial_forcing": """\
export OPENVLA_OFT_ROOT=${OPENVLA_OFT_ROOT:-$SPURDIAG_BACKBONES/openvla-oft}
export CKPT=${CKPT:-haofuly/spatial-forcing-7b-finetuned-libero-object}
export UNNORM_KEY=${UNNORM_KEY:-libero_object_no_noops}
export PYTHONPATH="$OPENVLA_OFT_ROOT:$SPURDIAG_BACKBONES/openpi/third_party/libero:${PYTHONPATH:-}"
"$OPENVLA_OFT_ROOT/.venv/bin/python" -m spurdiag.runner --model spatial_forcing --scenes "$SCENES" --out "$OUT"
""",
    "univla": """\
export UNIVLA_ROOT=${UNIVLA_ROOT:-$SPURDIAG_BACKBONES/univla}
export CKPT=${CKPT:-$UNIVLA_ROOT/checkpoints/univla-7b-224-sft-libero/univla-libero-object}
export AD=${AD:-$CKPT/action_decoder.pt}
export UNIVLA_ATTN=sdpa
export PYTHONPATH="$UNIVLA_ROOT:$SPURDIAG_BACKBONES/openpi/third_party/libero:${PYTHONPATH:-}"
"$UNIVLA_ROOT/.venv/bin/python" -m spurdiag.runner --model univla --scenes "$SCENES" --out "$OUT"
""",
    "vla_jepa": """\
export VLA_JEPA_ROOT=${VLA_JEPA_ROOT:-$SPURDIAG_BACKBONES/vla_jepa}
export CKPT=${CKPT:?path to VLA-JEPA-LIBERO.pt inside its run directory (config.yaml, dataset_statistics.json)}
export GRIP_MODE=${GRIP_MODE:-flip}      # flip for the released checkpoint, norm for our fine-tuned ones
export PORT=${PORT:-15100}
export UNIVLA_ATTN=sdpa
(cd "$VLA_JEPA_ROOT" && PYTHONPATH="$VLA_JEPA_ROOT" "$VLA_JEPA_ROOT/.venv/bin/python" \\
    deployment/model_server/server_policy.py --ckpt_path "$CKPT" --port "$PORT" --cuda 0 > "$OUT/server.log" 2>&1) &
SRV=$!; trap 'kill $SRV 2>/dev/null' EXIT
sleep 90
export PYTHONPATH="$VLA_JEPA_ROOT:$SPURDIAG_BACKBONES/openpi/third_party/libero:${PYTHONPATH:-}"
"$VLA_JEPA_ROOT/.venv/bin/python" -m spurdiag.runner --model vla_jepa --scenes "$SCENES" --out "$OUT"
""",
    "memoryvla": """\
export MEMVLA_ROOT=${MEMVLA_ROOT:-$SPURDIAG_BACKBONES/memvla}
CKPT=${CKPT:-$MEMVLA_ROOT/pretrained/memvla-libero-object/checkpoints/memvla-libero-object.pt}
UNNORM=${UNNORM:-libero_object_no_noops}
export PORT=${PORT:-8000}
export PYTHONPATH="$MEMVLA_ROOT:$SPURDIAG_BACKBONES/openpi/third_party/libero:${PYTHONPATH:-}"
(cd "$MEMVLA_ROOT" && "$MEMVLA_ROOT/.venv/bin/python" deploy.py --saved_model_path "$CKPT" --unnorm_key "$UNNORM" \\
    --adaptive_ensemble_alpha 0.1 --cfg_scale 1.5 --port "$PORT" --action_chunking --action_chunking_window 8 \\
    > "$OUT/server.log" 2>&1) &
SRV=$!; trap 'kill $SRV 2>/dev/null' EXIT
sleep 90
"$MEMVLA_ROOT/.venv/bin/python" -m spurdiag.runner --model memoryvla --scenes "$SCENES" --out "$OUT"
""",
    "xvla": """\
export XVLA_ROOT=${XVLA_ROOT:-$SPURDIAG_BACKBONES/xvla}
CKPT=${CKPT:-2toINF/X-VLA-Libero}
export SERVER_PORT=${SERVER_PORT:-8010}
export MUJOCO_EGL_DEVICE_ID=0
export PYTHONPATH="$XVLA_ROOT:$SPURDIAG_BACKBONES/openpi/third_party/libero:${PYTHONPATH:-}"
(cd "$XVLA_ROOT" && "$XVLA_ROOT/.venv/bin/python" -m deploy --model_path "$CKPT" --port "$SERVER_PORT" \\
    --host 127.0.0.1 --disable_slurm --output_dir "$OUT/server" > "$OUT/server.log" 2>&1) &
SRV=$!; trap 'kill $SRV 2>/dev/null' EXIT
sleep 90
"$XVLA_ROOT/.venv/bin/python" -m spurdiag.runner --model xvla --scenes "$SCENES" --out "$OUT"
""",
    "rynnvla": """\
export RYNNVLA_ROOT=${RYNNVLA_ROOT:-$SPURDIAG_BACKBONES/rynnvla}
export CKPT=${CKPT:-$RYNNVLA_ROOT/rynnvla-002/ckpts/libero_object}
export TOK=${TOK:?snapshot dir of Alpha-VLLM/Lumina-mGPT-7B-768}
export YAML=${YAML:-$SPURDIAG_ROOT/models/rynnvla/legacy/his_2_third_view_wrist_w_state_5_256_nopretokenize.yaml}
export PYTHONPATH="$RYNNVLA_ROOT:$RYNNVLA_ROOT/rynnvla-002:$SPURDIAG_BACKBONES/openpi/third_party/libero:${PYTHONPATH:-}"
"$RYNNVLA_ROOT/.venv/bin/python" -m torch.distributed.run --standalone --nproc_per_node=1 \\
    -m spurdiag.runner --model rynnvla --scenes "$SCENES" --out "$OUT"
""",
    "dreamvla": """\
export DREAMVLA_ROOT=${DREAMVLA_ROOT:-$SPURDIAG_BACKBONES/DreamVLA}
export DREAMVLA_ASSETS=${DREAMVLA_ASSETS:?directory with libero_obj_94.pth and vit_mae/mae_pretrain_vit_base.pth}
export ENSEMBLING_TEMP=${ENSEMBLING_TEMP:-0.01}
export PYTHONPATH="$DREAMVLA_ROOT:$SPURDIAG_BACKBONES/openpi/third_party/libero:${PYTHONPATH:-}"
"$DREAMVLA_ROOT/.venv/bin/python" -m spurdiag.runner --model dreamvla --scenes "$SCENES" --out "$OUT"
""",
    "flower": """\
export FLOWER_ROOT=${FLOWER_ROOT:-$SPURDIAG_BACKBONES/flower}
export CKPT_DIR=${CKPT_DIR:?snapshot dir of mbreuss/flower_libero_object}
export PYTHONPATH="$FLOWER_ROOT:$SPURDIAG_BACKBONES/openpi/third_party/libero:${PYTHONPATH:-}"
"$FLOWER_ROOT/.venv/bin/python" -m spurdiag.runner --model flower --scenes "$SCENES" --out "$OUT"
""",
}

FT = """\
# {display}: fine-tuned checkpoints

Both arms start from the released LIBERO-Object checkpoint and train on the 1897
scripted demonstrations (`data_pipeline/`) with the official recipe
(`docs/RESULTS.md`, Appendix C of the paper).

| Arm | Hugging Face | Status |
|---|---|---|
{arms}
Hyperparameters and steps: `docs/RESULTS.md`. Launcher used for the paper runs:
`../legacy/{ftl}`. To evaluate a fine-tuned checkpoint, download it and pass its path as
`CKPT` to `../eval.sh` (plus the model-specific keys named in `../README.md`, e.g.
`UNNORM_KEY=spurdiag_basket_no_noops` for the OpenVLA family, `GRIP_MODE=norm` for VLA-JEPA).
"""

HF_USER = "Xiaoyu19"
NO_FROZEN_HEAD = {"openvla"}   # no detachable action head: unfrozen-head arm only
UPLOADED = {"spurdiag-openvla-unfrozen-head"}   # repositories already on Hugging Face


def main():
    rows = []
    for (name, display, url, commit, ckpt, iface, client, launcher, ftl, notes) in MODELS:
        d = f"models/{name}"
        os.makedirs(d, exist_ok=True)
        patches = sorted(os.listdir(f"{d}/patches")) if os.path.isdir(f"{d}/patches") else []
        pfiles = [p for p in patches if p.endswith(".patch")]
        apply = "".join(f"git apply ../../models/{name}/patches/{p}\n" for p in pfiles)
        if apply:
            apply = "# apply our patches (see patches/ for what they change)\n" + apply
        ft = f"yes (`finetune/README.md`)" if ftl else "no"
        with open(f"{d}/README.md", "w") as f:
            f.write(README.format(display=display, url=url, commit=commit, ckpt=ckpt,
                                  iface=iface, client=client, launcher=launcher, ft=ft,
                                  name=name, apply=apply, notes=notes))
        with open(f"{d}/eval.sh", "w") as f:
            f.write(EVAL_HEAD.format(display=display, name=name, launcher=launcher) + EVAL_BODY[name])
        os.chmod(f"{d}/eval.sh", 0o755)
        if ftl:
            os.makedirs(f"{d}/finetune", exist_ok=True)
            arms = []
            for arm in (["unfrozen-head"] if name in NO_FROZEN_HEAD else ["frozen-head", "unfrozen-head"]):
                rid = f"spurdiag-{name.replace('_', '-')}-{arm}"
                st = f"[available](https://huggingface.co/{HF_USER}/{rid})" if rid in UPLOADED else "upload pending"
                arms.append(f"| {arm.replace('-', ' ')} | `{HF_USER}/{rid}` | {st} |")
            with open(f"{d}/finetune/README.md", "w") as f:
                f.write(FT.format(display=display, ftl=ftl, arms="\n".join(arms)))
        rows.append(f"| {display} | {url} | `{commit}` | {ckpt} | "
                    f"{', '.join('`'+p+'`' for p in pfiles) or '—'} |")
    with open("docs/BACKBONES.md", "w") as f:
        f.write(textwrap.dedent("""\
            # Official repositories

            The model code is not vendored. Clone each repository at the pinned commit and
            apply the patches in `models/<name>/patches/`. Files in `patches/` that are not
            `.patch` are helper scripts we added next to the upstream code (environment
            setup, dataset registration, format conversion); they are referenced from the
            model's README where needed.

            LIBERO: all models use the LIBERO checkout under openpi's `third_party/libero`
            at the pinned openpi commit, with one change (`weights_only=False` in
            `benchmark/__init__.py`, included in the openpi patch). `~/.libero/config.yaml`
            must point to that checkout.

            | Model | Upstream | Commit | Released checkpoint | Patches |
            |---|---|---|---|---|
            """))
        f.write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
