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
| pi0 / pi05 | written | written | openpi websocket server started by eval.sh; **pi05 full 180×6 reproduced 2026-12-22**: SR 22.3% vs 21.9% in the paper (18 shards × 9 min on GH200) |
| openvla | written | written | |
| openvla_oft / spatial_forcing | written | written | transformers fork |
| univla | written | written | **smoke passed 2026-12-22**: layout 0001 × 6 on one GH200 in 4 min 53 s (model load included), SR 1/6, `aggregate` output as expected (`docs/slurm_example.sbatch`) |
| vla_jepa | written | written | policy server; `GRIP_MODE` flip (released) / norm (ours) |
| memoryvla | written | written | HTTP server, chunk of 8 |
| xvla | written | written | HTTP server; `max_steps = 800`, absolute control, stop at first success, env seed 142 |
| rynnvla | written | written | solver args copied from the paper launcher |
| dreamvla | written | written | model-side wrapper restored from the experiments archive into `official_adapter/` |

Only UniVLA has been run through the new runner so far (one layout); the other
adapters are transcribed from the paper clients and not yet executed. The server
start-up waits in `eval.sh` (`sleep 60/90`) are placeholders until then.

## Fine-tuned checkpoints (Hugging Face)

- [x] `Xiaoyu19/spurdiag-openvla-unfrozen-head` (merged LoRA, 15 GB) with model card (2026-12-22).
- [ ] The other 12 checkpoints (π0, π0.5, UniVLA, X-VLA, MemoryVLA, VLA-JEPA; two arms each) are in the
      cluster archive; upload with the same card template (`tools/hf_cards/`).
- [ ] Download paths are already in `models/<name>/finetune/README.md`; flip each row to
      "available" as it lands.

## Verification (needs a GPU cluster)

- [x] π0.5 180×6 on a fresh clone: 22.3% vs 21.9% (2026-12-22).
- [~] UniVLA 180×6: 160 layouts done, SR 12.5% vs 12.5% (2026-12-22); 20 layouts queued behind the cluster maintenance window.
- [ ] Smoke run (a few episodes) for the other ten.

## Publication

- [ ] Public repository, tag `v0.1`.
- [ ] Link in the camera-ready and on OpenReview.
