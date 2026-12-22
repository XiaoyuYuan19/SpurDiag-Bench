# Release work list

Status of the public release. Items are removed when done.

## Code

- [ ] Merge the twelve `models/<name>/legacy/basket_grid_*.py` clients into
      `spurdiag/runner.py` + `models/<name>/adapter.py`. They share the episode loop,
      the layout list, the success test and the result JSON; only observation
      preprocessing, prompting, chunking and un-normalization differ.
- [ ] Replace every absolute cluster path (`/scratch/...`, `hf_cache`) by variables from
      `env.sh` (`SPURDIAG_ROOT`, `<MODEL>_ROOT`, `HF_HOME`).
- [ ] Translate the remaining non-English comments; remove Slurm account and partition
      lines from launch scripts (keep one `sbatch` example in `docs/`).
- [ ] `spurdiag/metrics/`: move the failure decomposition from `legacy/arms.py`,
      D_var from `legacy/final_dvar.py`, SR_sel from `legacy/agg_all.py`.
- [ ] `spurdiag/aggregate.py`: one entry point that prints the `docs/RESULTS.md` row.
- [ ] `env.sh.template`.

## Models

For each of the twelve: `README.md` (upstream, commit, venv, checkpoint, patch, known
issues), `eval.sh`, `patches/` applied and tested on a fresh clone of the upstream commit.

- [ ] pi0  - [ ] pi05  - [ ] openvla  - [ ] openvla_oft  - [ ] spatial_forcing
- [ ] univla  - [ ] vla_jepa  - [ ] memoryvla  - [ ] xvla  - [ ] rynnvla
- [ ] dreamvla  - [ ] flower

## Fine-tuned checkpoints (Hugging Face)

- [ ] Measure sizes; LoRA models upload adapters only.
- [ ] One repository per checkpoint with a model card: base checkpoint, data, steps,
      arm (frozen / unfrozen head), paper table row.
- [ ] Write the download path into `models/<name>/finetune/README.md`.

## Verification (needs a GPU cluster)

- [ ] Fresh clone, follow README only: π0.5 and UniVLA 180×6 within sampling error of
      `docs/RESULTS.md`.
- [ ] Smoke run (a few episodes) for the other ten.

## Publication

- [ ] Public repository, tag `v0.1`.
- [ ] Link in the camera-ready and on OpenReview.
