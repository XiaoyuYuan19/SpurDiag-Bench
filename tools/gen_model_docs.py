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
     "The eval client is `basket_grid_pi0_traj_maskrot.py` in the paper runs (rotation "
     "components of the action are masked for the D_var dump only; the executed action is "
     "unchanged). The openpi patch adds the `pi0_libero_basket_*` training configs and "
     "the frozen-action-expert filter."),
    ("pi05", "π0.5", "https://github.com/Physical-Intelligence/openpi", "15a9616",
     "openpi `pi05_libero`",
     "websocket server (openpi policy server) + client",
     "basket_grid_pi05.py", "run_eval_180.sh", "run_23_train.sh",
     "Fine-tuning config: `legacy/openpi_training_config.py` (LoRA r=16, frozen action "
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
     "`ENSEMBLING_TEMP=0.01` as in the official evaluation. The patch touches "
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
bash models/{name}/eval.sh            # calls legacy/{launcher}
```

## Notes

{notes}
"""

EVAL = """\
#!/bin/bash
# {display}: 180 layouts x 6 instructions. This wrapper calls the paper's launcher unchanged;
# it is being replaced by `python -m spurdiag.runner --model {name}`.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
: "${{SPURDIAG_ROOT:?source env.sh first}}"
echo "See $HERE/legacy/{launcher} for the exact command used in the paper;"
echo "its cluster-specific paths are being replaced by env.sh variables (docs/RELEASE_TODO.md)."
exit 1
"""

FT = """\
# {display}: fine-tuned checkpoints

Both arms start from the released LIBERO-Object checkpoint and train on the 1897
scripted demonstrations (`data_pipeline/`) with the official recipe
(`docs/RESULTS.md`, Appendix C of the paper).

| Arm | Hugging Face | Steps |
|---|---|---|
| frozen head | *(upload pending)* | see docs/RESULTS.md |
| unfrozen head | *(upload pending)* | see docs/RESULTS.md |

Launcher used for the paper runs: `../legacy/{ftl}`.
"""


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
            f.write(EVAL.format(display=display, name=name, launcher=launcher))
        os.chmod(f"{d}/eval.sh", 0o755)
        if ftl:
            os.makedirs(f"{d}/finetune", exist_ok=True)
            with open(f"{d}/finetune/README.md", "w") as f:
                f.write(FT.format(display=display, ftl=ftl))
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
