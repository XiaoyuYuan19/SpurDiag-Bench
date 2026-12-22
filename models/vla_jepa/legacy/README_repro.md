# exp29 — EXACT reproduction of the official VLA-JEPA LIBERO finetune

**Why:** our own JEPA basket-finetune is buggy. Before debugging it we reproduce the
official LIBERO finetune *exactly* to prove OUR training pipeline is faithful. If the
reproduced ckpt matches official (~99.6% on stock libero_object), the bug lives in our
basket recipe/data, NOT the harness.

Everything is on Roihu. `R=/scratch/project_2019711/xyuan/SpurDiag-Bench`.

## STATUS at handoff (2026-08-09)
- **FULL 30k run SUBMITTED & RUNNING = Slurm job `551338`** (2 nodes rg[1110-1111],
  gpularge, 8×GH200, eff batch 256). Log: `experiments/29_official_ft_repro/logs/full_551338.log`.
- Smoke (1-node 4-GPU, 30 steps) job `551210` = **PASSED** (losses healthy, ~2.1s/step).
- 2-node launch validation (30 steps) job `551319` = rdzv connected (`Num processes: 8`);
  check it reached `FULL_EXIT=0` + `LOSSLOG`.
- job id files: `.full_jid`, `.smoke_jid`, `.val2node_jid`.

## Consistency vs official — VERIFIED
- `config/diff_vs_official.py` deep-diffs `config/config.yaml` against the released
  `backbone/vla_jepa/checkpoints/VLA-JEPA/LIBERO/config.json`: **0 unexpected diffs**.
  Every training-critical hyperparam is byte-identical.
- Trainable/frozen set CONFIRMED from smoke `print_trainable_parameters`:
  - `qwen_vl_interface` (Qwen3-VL-2B) trained @ **1e-5**  (LR group, 625 params)
  - `action_model` (DiT-B) trained @ **1e-4**            (248 params)
  - `vj_predictor` (JEPA predictor) trained @ **3e-5** (base group, 743 params)
  - `vj_encoder` (V-JEPA2-ViTL) **frozen** (forward `no_grad`, VLA_JEPA.py:225)
  - 2770.3M params total. `freeze_modules: ''` (nothing extra frozen).

## The exact recipe (== official)
- Start ckpt: `backbone/vla_jepa/checkpoints/VLA-JEPA/Pretrain/checkpoints/VLA-JEPA-pretrain.pt`
- Foundation: Qwen3-VL-2B (`checkpoints/Qwen3-VL-2B`), V-JEPA2-ViTL (`checkpoints/vjepa2-vitl`)
- Data: `data_mix: libero_all` (4 IPEC suites, 1693 eps) — see below
- 30000 steps, warmup 5000, cosine min_lr 1e-6, AdamW(0.9,0.95) eps1e-8 wd1e-8,
  per_device 32, repeated_diffusion 8, loss_scale vla1.0/vlm0.1, WM_LOSS_W=0.1,
  grad_clip 1.0, seed 42, bf16 + grad ckpt. save_interval 10000.
- Effective batch **256 = 8 procs × per_device 32** (grad_accum is NOT wired into the
  Accelerator at train_starvla.py:48, so it stays 1 — same as official; 256 MUST come
  from GPU count). `gpumedium` QOS caps GPUs/job → **use `gpularge`** (MaxNodes=10, no cap).

## Data — location is CORRECT
- `data_root_dir: /scratch/project_2019711/xyuan/SpurDiag-Bench/datasets/lerobot/ipec_libero`
- Loader joins `data_root_dir / <mixture subdir>` (lerobot_datasets.py:37). Subdirs:
  `libero_{object,goal,spatial,10}_no_noops_1.0.0_lerobot` — all present, downloaded from
  `IPEC-COMMUNITY/*` (byte-identical source to official; video-stored, `observation.images.*`).
- eps: object 454 + goal 428 + spatial 432 + long 379 = **1693** (== official libero_all).
- `meta/modality.json` copied into all 4 from official `examples/LIBERO/modality.json`
  (video maps primary_image→observation.images.image, wrist_image→...wrist_image — exact match).
- Norm: q99 from each repo's meta stats (same data → same stats as official `franka`).

## Deviations from official (NONE change which params are trained)
1. paths → local Roihu paths.
2. `attn_implementation`: flash_attention_2 → **sdpa** (no flash-attn on aarch64).
3. `eval_interval`: 100 → 99999999 (diagnostic MAE only; no effect on weights).
4. **Video decoder**: opencv → **pyav**. IPEC videos are AV1-encoded; on this aarch64/GH200
   NONE of {opencv,decord,torchcodec,torchvision_av} can decode AV1, but PyAV (libdav1d) can.
   CODE CHANGES made (platform-necessitated, exact RGB frames, no training-semantics change):
   - `starVLA/dataloader/gr00t_lerobot/video.py`: added a `pyav` branch to
     `get_frames_by_timestamps` (decode all frames + pts via `av`, nearest-ts index, rgb24).
   - `starVLA/dataloader/lerobot_datasets.py`: `video_backend="opencv"` → `"pyav"`.
   RGB (not BGR) chosen to match decord default + our working RGB eval (base scores 100/100
   on stock libero_object with RGB, so the model expects RGB).
5. DeepSpeed ZeRO-2 → plain DDP (math-identical optimizer update).

## Smoke results (for ETA)
- losses: action_loss 0.195→0.164, wm_loss 0.138→0.136 (healthy). LR schedule OK.
- `model_time ≈ 2.1 s/step`; `data_time ≈ 0.001–0.05 s` (pyav NOT a bottleneck).
- **ETA @ ~2.4 s/step: 30k ≈ ~20 h** (2-node may be ~20–24h). Checkpoints:
  10k ≈ ~7h, 20k ≈ ~14h, 30k ≈ ~20h.

## Outputs
- output_dir = `experiments/29_official_ft_repro/run/` (run_root_dir/run_id).
- checkpoints: `run/checkpoints/steps_{10000,20000,30000}_pytorch_model.pt` (~6.2 GB each),
  final at `run/final_model/pytorch_model.pt`. Progress: `run/summary.jsonl`.
- config snapshot: `run/config.yaml` + `run/config.json`.

## NEXT STEPS (for the next Claude)
1. Confirm `551338` is TRAINING: `grep LOSSLOG logs/full_551338.log` — losses present &
   decreasing, no NCCL/rdzv hang. Also confirm val `551319` ended `FULL_EXIT=0` + had LOSSLOG.
2. Monitor checkpoints appear at step 10k/20k/30k (~7h/14h/20h). Watch `run/summary.jsonl`.
3. When a checkpoint lands, EVAL on **stock libero_object** using the exp28 harness
   (`experiments/28_libero_repro/`, remember obs flip `[::-1,::-1]`, `base_patched` config,
   franka unnorm) → expect recovery toward **~99.6%**. This is the success criterion.
   (Optionally also eval on our 180×6 basket benchmark.)
4. If reproduced ≈ official on stock → OUR pipeline is faithful → the bug is in the basket
   finetune recipe/data (batch 4 vs 256, start-from-LIBERO.pt vs pretrain.pt, 15k vs 30k).
   Go back and fix exp25 basket finetune accordingly.
5. If multinode NCCL hangs mid-training: fallbacks — (a) single node 4×GH200 with
   per_device 64 (=256 in one step; CHECK it fits 97GB — smoke used per_device 32 fine),
   or (b) wire `gradient_accumulation_steps` into Accelerator(train_starvla.py:48) and run
   4×32×accum2 (=256 effective, ~35h). Both keep eff batch 256; option (b) is a code change.

## Collaboration / git
- Repo `github.com:XiaoyuYuan19/SpurDiag-Bench` (main). DreamVLA collaborator shares the dir;
  `git add` only OUR explicit paths (exp29 files + the 2 patched loader files), never `-A`.
- The 2 patched files under `backbone/vla_jepa/starVLA/dataloader/` (video.py, lerobot_datasets.py)
  are OUR platform fix — commit them so the run is reproducible.
