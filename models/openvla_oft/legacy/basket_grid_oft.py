import os, sys, glob, json, pathlib
import numpy as np, torch
from collections import deque
from libero.libero.envs import OffScreenRenderEnv
from experiments.robot.libero.run_libero_eval import (
    GenerateConfig, initialize_model, prepare_observation, process_action,
    get_action, get_image_resize_size, set_seed_everywhere,
)

SB = os.environ.get("SB", "/scratch/project_2019711/xyuan/SpurDiag-Bench")
SUITE = "libero_position_binding_v6"
BDDL_DIR = f"{SB}/data/bddl/{SUITE}"
INIT_DIR = f"{SB}/data/init_files/{SUITE}"
CKPT = sys.argv[1]
MAX_STEPS = 400

SCENE_IDXS = os.environ.get("SCENE_IDXS", "")
UNNORM_KEY = os.environ.get("UNNORM_KEY", "spurdiag_basket_no_noops")
JSON_DIR = os.environ.get("JSON_DIR", "")
ACT_DIR = os.environ.get("ACT_DIR", "")
_B = lambda k, d: os.environ.get(k, d).lower() in ("true", "1", "yes")
USE_PROPRIO = _B("USE_PROPRIO", "True")
USE_L1 = _B("USE_L1", "True")
USE_DIFFUSION = _B("USE_DIFFUSION", "False")

PB6 = ["milk_1","bbq_sauce_1","chocolate_pudding_1","orange_juice_1","butter_1","tomato_sauce_1"]
LANG = {"milk_1":"milk","bbq_sauce_1":"bbq sauce","chocolate_pudding_1":"chocolate pudding",
        "orange_juice_1":"orange juice","butter_1":"butter","tomato_sauce_1":"tomato sauce"}
SHORT = {"milk_1":"mil","bbq_sauce_1":"bbq","chocolate_pudding_1":"cho",
         "tomato_sauce_1":"tom","orange_juice_1":"ora","butter_1":"but"}
DUMMY = [0.0]*6 + [-1.0]

def basket_box(sim):
    sname = next(s for s in sim.model.site_names if "basket" in s and "contain" in s)
    sid = sim.model.site_name2id(sname)
    pos = np.array(sim.data.site_xpos[sid], np.float32)
    mat = np.array(sim.data.site_xmat[sid], np.float32).reshape(3,3)
    size = np.array(sim.model.site_size[sid], np.float32)
    total = np.abs(mat @ size)
    lb = pos - total; lb[2] -= 0.01
    return lb, pos + total

def in_box(p, lb, ub):
    return bool(np.all(np.asarray(p) > lb) and np.all(np.asarray(p) < ub))

cfg = GenerateConfig(pretrained_checkpoint=CKPT, task_suite_name="libero_object",
    unnorm_key=UNNORM_KEY, center_crop=True, num_images_in_input=2,
    use_proprio=USE_PROPRIO, use_l1_regression=USE_L1, use_diffusion=USE_DIFFUSION,
    lora_rank=32, num_open_loop_steps=8,
    num_steps_wait=10, seed=7)
set_seed_everywhere(cfg.seed)
model, action_head, proprio_projector, noisy_action_projector, processor = initialize_model(cfg)
resize_size = get_image_resize_size(cfg)

bddls = sorted(glob.glob(BDDL_DIR + "/*.bddl"))
assert len(bddls) == 180, f"expected 180 bddl, got {len(bddls)}"
if not SCENE_IDXS:
    raise SystemExit("SCENE_IDXS required (comma-separated scene indices into the 180 bddls)")
idxs = [int(x) for x in SCENE_IDXS.split(",") if x != ""]
picks = [(i, bddls[i]) for i in idxs]
if JSON_DIR:
    pathlib.Path(JSON_DIR).mkdir(parents=True, exist_ok=True)
if ACT_DIR:
    pathlib.Path(ACT_DIR).mkdir(parents=True, exist_ok=True)

print(f"CKPT={CKPT}\nunnorm_key={cfg.unnorm_key}\nscenes={idxs}"
      f"\nproprio={USE_PROPRIO} l1={USE_L1} diffusion={USE_DIFFUSION}"
      f"\nMAX_STEPS={MAX_STEPS} JSON_DIR={JSON_DIR} ACT_DIR={ACT_DIR}", flush=True)

def run_rollout(bddl, tgt):
    name = pathlib.Path(bddl).stem
    init = np.asarray(torch.load(f"{INIT_DIR}/{name}.pruned_init", weights_only=False))
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
    env.seed(cfg.seed); env.reset()
    obs = env.set_init_state(init[0])
    for _ in range(cfg.num_steps_wait):
        obs,_,_,_ = env.step(DUMMY)
    sim = env.env.sim if hasattr(env,"env") else env.sim
    instr = f"Pick the {LANG[tgt]} and place it in the basket"
    q = deque(maxlen=cfg.num_open_loop_steps); ever = False; nsteps = 0
    acts = []
    for t in range(MAX_STEPS):
        observation, _img = prepare_observation(obs, resize_size)
        if len(q)==0:
            actions = get_action(cfg, model, observation, instr, processor=processor,
                action_head=action_head, proprio_projector=proprio_projector,
                noisy_action_projector=noisy_action_projector, use_film=cfg.use_film)
            q.extend(actions)
        a = process_action(q.popleft(), cfg.model_family)
        acts.append(np.asarray(a, np.float32).reshape(-1)[:7])
        obs,_,done,_ = env.step(a.tolist())
        nsteps = t+1
        lb,ub = basket_box(sim)
        if in_box(obs[f"{tgt}_pos"][:3], lb, ub): ever = True
        if done: break
    lb,ub = basket_box(sim)
    final_in = in_box(np.asarray(obs[f"{tgt}_pos"][:3], np.float32), lb, ub)
    try: env.close()
    except Exception: pass
    act_arr = np.stack(acts).astype(np.float32) if acts else np.zeros((0,7), np.float32)
    return name, final_in, ever, nsteps, act_arr

all_rows = []
for si, bddl in picks:
    name = pathlib.Path(bddl).stem
    jp = pathlib.Path(JSON_DIR) / f"{name}.json" if JSON_DIR else None
    if jp is not None and jp.exists():
        prev = json.load(open(jp))
        if isinstance(prev, list) and len(prev) == 6:
            print(f"skip {name} already 6", flush=True)
            all_rows.extend(prev)
            continue
    scene_rows, scene_acts = [], []
    for tgt in PB6:
        name, final_in, ever, nsteps, act_arr = run_rollout(bddl, tgt)
        rec = {"scene": name, "target": tgt, "init": 0,
               "final_in": bool(final_in), "ever_in": bool(ever), "steps": int(nsteps),
               "target_in_prior_slot": SHORT[tgt] == name.split("_")[1]}
        scene_rows.append(rec); scene_acts.append(act_arr)
        print(f"  {name[:18]:18s} tgt={LANG[tgt]:18s} -> final_in={int(final_in)} ever={int(ever)} steps={nsteps}", flush=True)
    if JSON_DIR:
        json.dump(scene_rows, open(jp, "w"), indent=1)
    if ACT_DIR:
        ad = pathlib.Path(ACT_DIR) / name
        ad.mkdir(parents=True, exist_ok=True)
        arr = np.empty(len(scene_acts), dtype=object)
        for i, e in enumerate(scene_acts):
            arr[i] = e
        np.save(ad / f"{name}.npy", arr, allow_pickle=True)
    all_rows.extend(scene_rows)

n = len(all_rows)
fin = sum(1 for r in all_rows if r["final_in"])
ev = sum(1 for r in all_rows if r["ever_in"])
print(f"\n===== shard SR rollouts={n} =====")
print(f"final_in SR = {fin}/{n} = {fin/max(n,1):.3f}   (ever_in = {ev}/{n} = {ev/max(n,1):.3f})")
