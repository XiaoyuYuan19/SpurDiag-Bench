#!/usr/bin/env python3
"""exp47 — RynnVLA-002 official LIBERO-Object, one task per shard.

Same approach as exp39 gateA_eval.py: backbone untouched, only three text patches on the source:
  1. restrict the task loop to a single TASK_ID (originally range(num_tasks_in_suite))
  2. number of episodes from N_TRIALS (official hard-codes 50; default 50 = official protocol)
  3. write a json after each task (official only prints)
The criterion is still the official `done`; we do not touch it.

env: TASK_ID / OUT_JSON_DIR / N_TRIALS(=50) / RYNNVLA_ROOT
CWD must be rynnvla-002/evals_libero so that the official hard-coded ../ckpts/... resolves.
"""
import os
from pathlib import Path

task_id = int(os.environ["TASK_ID"])
n = int(os.environ.get("N_TRIALS", "50"))
out_dir = Path(os.environ["OUT_JSON_DIR"])
out_dir.mkdir(parents=True, exist_ok=True)

root = Path(os.environ["RYNNVLA_ROOT"])
src = root / "rynnvla-002" / "eval_solver_libero_continous_w_state.py"
text = src.read_text()

patches = [
    ("            episode_range = range(num_tasks_in_suite)\n",
     f"            episode_range = range({task_id}, {task_id + 1})\n"),
    ("            for episode_idx in tqdm.tqdm(range(50)):\n",
     f"            for episode_idx in tqdm.tqdm(range({n})):\n"),
    ('            print(f"Current task success rate: {float(task_successes) / float(task_episodes)}")\n',
     '            print(f"Current task success rate: {float(task_successes) / float(task_episodes)}")\n'
     "            import json as _json\n"
     f"            _p = {str(out_dir)!r} + '/task_{task_id}.json'\n"
     "            _json.dump({'task_id': task_id, 'task_name': task.name,\n"
     "                        'language': task_description,\n"
     "                        'n_episodes': task_episodes, 'n_success': task_successes,\n"
     "                        'SR': float(task_successes) / float(task_episodes)},\n"
     "                       open(_p, 'w'), indent=1)\n"
     "            print('WROTE', _p, task_successes, '/', task_episodes)\n"),
]
for old, new in patches:
    if old not in text:
        raise SystemExit(f"patch site missing in {src}:\n{old!r}")
    text = text.replace(old, new, 1)

g = {"__name__": "__main__", "__file__": str(src), "__package__": None}
exec(compile(text, str(src), "exec"), g)
