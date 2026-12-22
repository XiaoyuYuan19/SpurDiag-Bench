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
| π0 | https://github.com/Physical-Intelligence/openpi | `15a9616` | openpi `pi0_libero` (gs://openpi-assets/checkpoints/pi0_libero) | `openpi.working_tree.patch` |
| π0.5 | https://github.com/Physical-Intelligence/openpi | `15a9616` | openpi `pi05_libero` | `openpi.working_tree.patch` |
| OpenVLA | https://github.com/openvla/openvla | `c8f03f4` | `openvla/openvla-7b-finetuned-libero-object` | `openvla.working_tree.patch` |
| OpenVLA-OFT | https://github.com/moojink/openvla-oft | `e4287e9` | `moojink/openvla-7b-oft-finetuned-libero-object` | `openvla-oft.working_tree.patch` |
| Spatial-Forcing | https://github.com/moojink/openvla-oft | `e4287e9` | `haofuly/spatial-forcing-7b-finetuned-libero-object` | `openvla-oft.working_tree.patch` |
| UniVLA | https://github.com/OpenDriveLab/UniVLA | `0ab9e9d` | `qwbu/univla-7b-224-sft-libero`, subfolder `univla-libero-object` (+ `action_decoder.pt`) | `univla.working_tree.patch` |
| VLA-JEPA | https://github.com/ginwind/VLA-JEPA | `ec8c70f` | `ginwind/VLA-JEPA`, file `LIBERO/VLA-JEPA-LIBERO.pt` | `0001-exp29-add-pyav-decode-branch-default-video_backend-p.patch`, `vla_jepa.working_tree.patch` |
| MemoryVLA | https://github.com/shihao1895/MemoryVLA | `d732ea9` | `shihao1895/memvla-libero-object` | `memvla.working_tree.patch` |
| X-VLA | https://github.com/2toinf/X-VLA | `6bc2513` | `2toINF/X-VLA-Libero` | `xvla.working_tree.patch` |
| RynnVLA-002 | https://github.com/alibaba-damo-academy/RynnVLA-002 | `e548ccc` | `Alibaba-DAMO-Academy/RynnVLA-002`, subfolder `VLA_model_256/libero_object`; tokenizer `Alpha-VLLM/Lumina-mGPT-7B-768` | — |
| DreamVLA | https://github.com/Zhangwenyao1/DreamVLA | `2318020` | `WenyaoZhang/DreamVLA`, file `libero_obj_94.pth` | `DreamVLA.working_tree.patch` |
| FLOWER | https://github.com/intuitive-robots/flower_vla_calvin | `acb32ee` | `mbreuss/flower_libero_object` | `flower.working_tree.patch` |
