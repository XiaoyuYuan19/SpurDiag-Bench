"""exp64 episode list: the 6 official LIBERO-Object tasks whose target is one of the SpurDiag objects,
first 30 official init states each -> 180 episodes. Episode index i in [0, 180):
    task = TASKS[i // 30]   (PB6 order: milk, bbq, pudding, orange juice, butter, tomato sauce)
    init = i % 30           (row of the official <task>.pruned_init, same file the official
                             benchmark loader get_task_init_states() returns)
Episode name = f"{i:03d}_{short}_init{k:02d}"; the eval copies (om_*.py) use it as the "scene" name
for r/<name>.json, pos/<name>.npz and r_action_files/<name>/<name>.npy.

Prompt (env OM_PROMPT): "official" (default, main run) = task.language of the official LIBERO benchmark
object = libero/benchmark/__init__.py grab_language_from_filename(task + ".bddl") = file name with "_" -> " ",
e.g. "pick up the milk and place it in the basket" (lower case, no period). All five official evals pass
task.language unchanged to the model side (see README). "bddl" (side control only) = the bddl (:language ...)
text, e.g. "Pick the milk and place it in the basket" (= the exp51 harness wording of 4 clients).

StepTracker: thin env proxy (no extra sim calls besides reading the basket site) that records, per rollout, the
env step at which `done` (= env._check_success()) first fires and every change of the in-box state of the target
(live basket box, same _basket_box/_in_box as final_in), so collect64 can re-score at a shorter step limit.

CLI (stdlib only, so the worker can call it with the system python3):
    python3 official_tasks.py name <i>     -> episode name
    python3 official_tasks.py check        -> parse the 6 bddl files, print objects + goal
"""
import os
import pathlib
import re
import sys

SB = "/scratch/project_2019711/xyuan/SpurDiag-Bench"
LIB = f"{SB}/backbone/openpi/third_party/libero/libero/libero"
BDDL_DIR = pathlib.Path(f"{LIB}/bddl_files/libero_object")
INIT_DIR = pathlib.Path(f"{LIB}/init_files/libero_object")
PB6 = ["milk_1", "bbq_sauce_1", "chocolate_pudding_1", "orange_juice_1", "butter_1", "tomato_sauce_1"]
SHORT = {"milk_1": "mil", "bbq_sauce_1": "bbq", "chocolate_pudding_1": "cho",
         "tomato_sauce_1": "tom", "orange_juice_1": "ora", "butter_1": "but"}
TASKS = [f"pick_up_the_{o[:-2]}_and_place_it_in_the_basket" for o in PB6]
N_INIT = 30
N_EP = len(TASKS) * N_INIT


def split(i):
    i = int(i)
    assert 0 <= i < N_EP, i
    return i // N_INIT, i % N_INIT


def name(i):
    t, k = split(i)
    return f"{int(i):03d}_{SHORT[PB6[t]]}_init{k:02d}"


def official_language(task):
    """verbatim copy of libero/benchmark/__init__.py grab_language_from_filename (non-LIBERO-100 branch)."""
    language = " ".join((task + ".bddl").split("_"))
    return language[:language.find(".bddl")]


def bddl_language(path):
    return re.search(r"\(:language ([^)]*)\)", open(path).read()).group(1).strip()


def prompt_for(i):
    t, _ = split(i)
    mode = os.environ.get("OM_PROMPT", "official")
    if mode == "official":
        return official_language(TASKS[t])
    if mode == "bddl":
        return bddl_language(BDDL_DIR / f"{TASKS[t]}.bddl")
    raise ValueError(f"OM_PROMPT={mode!r} (official|bddl)")


class StepTracker:
    """Wraps the LIBERO env. Counts every env.step (wait/no-op steps included; clients do 10 first), records the
    first step with done=True and the steps where the target's in-box state changes (after that step's obs).
    Everything else is forwarded to the wrapped env unchanged."""

    def __init__(self, env, target, basket_box, in_box):
        self._env, self._tgt, self._box, self._inb = env, target, basket_box, in_box
        self.n_steps, self.first_done, self.in_changes, self._in = 0, None, [], False

    def step(self, action):
        import numpy as np
        obs, r, done, info = self._env.step(action)
        self.n_steps += 1
        if done and self.first_done is None:
            self.first_done = self.n_steps
        e = self._env
        sim = e.env.sim if hasattr(e, "env") else e.sim
        _, lb, ub = self._box(sim)
        now = self._inb(np.asarray(obs[self._tgt + "_pos"][:3], np.float32), lb, ub)
        if now != self._in:
            self.in_changes.append(self.n_steps); self._in = now
        return obs, r, done, info

    def record(self):
        return dict(n_env_steps=self.n_steps, first_done_env_step=self.first_done,
                    in_box_change_env_steps=list(self.in_changes))

    def __getattr__(self, k):
        return getattr(self._env, k)


def parse_bddl(path):
    """objects (in bddl order, without the basket) and the goal object."""
    txt = open(path).read()
    objs = re.search(r"\(:objects(.*?)\)", txt, re.S).group(1)
    objs = [l.split("-")[0].strip() for l in objs.strip().splitlines() if l.strip()]
    goal = re.search(r"\(In (\S+) basket_1_contain_region\)", txt).group(1)
    return [o for o in objs if not o.startswith("basket")], goal


def resolve(i):
    """-> bddl path, episode name, init state (np array), target, scene objects (target first)."""
    import numpy as np
    import torch
    t, k = split(i)
    bddl = BDDL_DIR / f"{TASKS[t]}.bddl"
    objs, goal = parse_bddl(bddl)
    target = PB6[t]
    assert goal == target and len(objs) == 6, (bddl, goal, objs)
    init = np.asarray(torch.load(str(INIT_DIR / f"{TASKS[t]}.pruned_init"), weights_only=False))
    try:  # cross-check against the benchmark's own function when the libero package is importable
        from libero.libero.benchmark import grab_language_from_filename as g
    except Exception:  # noqa: BLE001
        g = None
    if g is not None:
        assert g(TASKS[t] + ".bddl") == official_language(TASKS[t])
    return str(bddl), name(i), init[k], target, [target] + [o for o in objs if o != target]


if __name__ == "__main__":
    if sys.argv[1] == "name":
        print(name(sys.argv[2]))
    elif sys.argv[1] == "check":
        for t, task in enumerate(TASKS):
            objs, goal = parse_bddl(BDDL_DIR / f"{task}.bddl")
            extra = [o for o in objs if o not in PB6]
            print(f"{t} {task}\n   official prompt={official_language(task)!r}  bddl prompt="
                  f"{bddl_language(BDDL_DIR / (task + '.bddl'))!r}\n   goal={goal} objs={objs}\n   non-SpurDiag distractors={extra}"
                  f"  init={os.path.exists(INIT_DIR / (task + '.pruned_init'))}")
