# Release work list

Status of the public release. Items are removed when done.

## Code

- [x] `spurdiag/` package: `layouts.py`, `policy.py`, `runner.py`, `aggregate.py`
      (from the paper's `basket180.py`; same result JSON schema).
- [x] Cluster paths replaced by `env.sh` variables; Slurm account lines dropped
      (`tools/depath.py`). `#SBATCH --output=` lines with `${SPURDIAG_ROOT}` do not expand
      inside Slurm directives; the legacy launchers are references, not entry points.
- [x] `spurdiag/metrics/`: position log, failure decomposition + SR_sel (from
      `legacy/agg_all.py`), D_var with path signatures (from `legacy/final_dvar.py`);
      `spurdiag.aggregate` reports them when the run recorded positions / actions.
- [ ] Check `spurdiag.metrics.failure` against `legacy/agg_all.py` on one paper run
      (same npz in, same counts out) before the numbers are quoted.

## Models

Adapter = `models/<name>/adapter.py` implementing `spurdiag.policy.Policy` with a
`make_policy(**opts)`; written from the paper's client, **not yet run** on a fresh clone.

| model | adapter | eval.sh | notes |
|---|---|---|---|
| flower | written | written | |
| pi0 / pi05 | written | written | openpi websocket server started by eval.sh |
| openvla | written | written | |
| openvla_oft / spatial_forcing | written | written | transformers fork |
| univla | written | written | **smoke passed 2026-12-22**: layout 0001 × 6 on one GH200 in 4 min 53 s (model load included), SR 1/6, `aggregate` output as expected (`docs/slurm_example.sbatch`) |
| vla_jepa | written | written | policy server; `GRIP_MODE` flip (released) / norm (ours) |
| memoryvla | written | written | HTTP server, chunk of 8 |
| xvla | written | written | HTTP server; `max_steps = 800`, absolute control, stop at first success, env seed 142 |
| rynnvla | written | written | solver args copied from the paper launcher |
| dreamvla | **blocked** | stub | the paper client imports `config.py`, `model_adapter.py`, `observation.py` from the private `experiments/23_dreamvla/`, which is not in git; it is in the Allas archive of `experiments/` (moved 2026-12-19). Restore after the CSC closure. |

Only UniVLA has been run through the new runner so far (one layout); the other
adapters are transcribed from the paper clients and not yet executed. The server
start-up waits in `eval.sh` (`sleep 60/90`) are placeholders until then.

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
