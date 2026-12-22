# Release work list

Status of the public release. Items are removed when done.

## Code

- [x] `spurdiag/` package: `layouts.py`, `policy.py`, `runner.py`, `aggregate.py`
      (from the paper's `basket180.py`; same result JSON schema).
- [x] Cluster paths replaced by `env.sh` variables; Slurm account lines dropped
      (`tools/depath.py`). `#SBATCH --output=` lines with `${SPURDIAG_ROOT}` do not expand
      inside Slurm directives; the legacy launchers are references, not entry points.
- [ ] `spurdiag/metrics/`: move the failure decomposition from `legacy/arms.py`
      (needs the per-step object positions of the pos-log hook, `legacy/worker.sh`),
      D_var from `legacy/final_dvar.py`, SR_sel from `legacy/agg_all.py`.
- [ ] `spurdiag/aggregate.py`: add the failure decomposition once metrics are in.

## Models

Adapter = `models/<name>/adapter.py` implementing `spurdiag.policy.Policy` with a
`make_policy(**opts)`; written from the paper's client, **not yet run** on a fresh clone.

| model | adapter | eval.sh | notes |
|---|---|---|---|
| flower | written | legacy stub | |
| pi0 / pi05 | written | legacy stub | websocket client; eval.sh must start the openpi server |
| openvla_oft / spatial_forcing | written | legacy stub | transformers fork |
| rynnvla | written | legacy stub | solver args copied from legacy sbatch |
| dreamvla | **blocked** | legacy stub | the paper client imports `config.py`, `model_adapter.py`, `observation.py` from the private `experiments/23_dreamvla/`, which is not in git; it is in the Allas archive of `experiments/` (moved 2026-12-19). Restore after the CSC closure. |
| openvla | todo | legacy stub | from `legacy/basket_grid_openvla_traj.py` |
| univla | todo | legacy stub | from `legacy/basket_grid_univla_traj.py` (history-action prompt, latent action decoder) |
| vla_jepa | todo | legacy stub | server + client; `GRIP_MODE` flip/norm |
| memoryvla | todo | legacy stub | HTTP server + client |
| xvla | todo | legacy stub | HTTP server + client; `max_steps = 800`, absolute control |

Each `eval.sh` becomes: set env vars → (start server) → `python -m spurdiag.runner`.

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
