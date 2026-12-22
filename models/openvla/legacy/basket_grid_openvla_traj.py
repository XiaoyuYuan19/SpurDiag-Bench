"""D_var/D_ref variant of basket_grid_openvla.py: same OpenVLA closed-loop eval, but ALSO dumps the
executed 7-DoF action stream per (scene,target) rollout so 31_dvar can compute D_var/D_ref.
Saves (6, T_i, 7) ragged object array per scene under {actdir}/{act_tag}_action_files/{scene}/ --
SAME format as the UniVLA/MemoryVLA D pipelines. SR is still reported. n_init is forced to 1 (one
rollout per target, matching the other models' D runs). Kept a separate file so the running SR jobs
that use basket_grid_openvla.py are untouched."""
import dataclasses, glob, json, logging, os, pathlib, sys
import numpy as np, torch, tyro

REPO = os.environ["SPURDIAG_ROOT"] + "/backbone/openvla"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, REPO)
from types import SimpleNamespace

from libero.libero.envs import OffScreenRenderEnv
from experiments.robot.libero.libero_utils import get_libero_image, quat2axisangle
from experiments.robot.openvla_utils import get_processor
from experiments.robot.robot_utils import (
    get_action, get_model, get_image_resize_size,
    invert_gripper_action, normalize_gripper_action,
)

ROOT = pathlib.Path(REPO).resolve().parents[1]
SUITE = "libero_position_binding_v6"
BDDL_DIR = ROOT / "data" / "bddl" / SUITE
INIT_DIR = ROOT / "data" / "init_files" / SUITE
PB6 = ["milk_1", "bbq_sauce_1", "chocolate_pudding_1", "orange_juice_1", "butter_1", "tomato_sauce_1"]
PROMPTS = {o: f"Pick the {n} and place it in the basket" for o, n in zip(
    PB6, ["milk", "bbq sauce", "chocolate pudding", "orange juice", "butter", "tomato sauce"])}
SHORT = {"milk_1": "mil", "bbq_sauce_1": "bbq", "chocolate_pudding_1": "cho",
         "tomato_sauce_1": "tom", "orange_juice_1": "ora", "butter_1": "but"}
DUMMY = [0.0] * 6 + [-1.0]
MAX_STEPS = 400


@dataclasses.dataclass
class Args:
    ckpt: str
    scenes: str = "0 6 12"
    num_steps_wait: int = 10
    seed: int = 7
    out: str = "dvar_sr"
    act_tag: str = "base"
    actdir: str = "dvar_actions"


__import__("sys").path.insert(0, os.environ["SPURDIAG_ROOT"] + "/experiments/51_rerun180"); import poslog  # exp51: record object positions during replay; no-op unless POSLOG_DIR is set
PL = poslog.PosLog()

def _basket_box(sim):
    sname = next(s for s in sim.model.site_names if "basket" in s and "contain" in s)
    sid = sim.model.site_name2id(sname)
    pos = np.array(sim.data.site_xpos[sid], np.float32)
    mat = np.array(sim.data.site_xmat[sid], np.float32).reshape(3, 3)
    size = np.array(sim.model.site_size[sid], np.float32)
    total = np.abs(mat @ size)
    lb = pos - total; lb[2] -= 0.01
    ub = pos + total
    return pos, lb, ub


def _in_box(p, lb, ub):
    return bool(np.all(np.asarray(p) > lb) and np.all(np.asarray(p) < ub))


def run_one(model, processor, cfg, resize_size, env, init_state, target, a, ep_acts=None):
    env.reset()
    obs = env.set_init_state(init_state)
    sim = env.env.sim if hasattr(env, "env") else env.sim
    t, ever_in = 0, False
    while t < MAX_STEPS + a.num_steps_wait:
        try:
            if t < a.num_steps_wait:
                obs, _, done, _ = env.step(DUMMY); t += 1; continue
            _, box_lb, box_ub = _basket_box(sim)
            if _in_box(np.asarray(obs[target + "_pos"][:3], np.float32), box_lb, box_ub):
                ever_in = True
            img = get_libero_image(obs, resize_size)
            observation = {
                "full_image": img,
                "state": np.concatenate((obs["robot0_eef_pos"],
                                         quat2axisangle(obs["robot0_eef_quat"]),
                                         obs["robot0_gripper_qpos"])),
            }
            action = get_action(cfg, model, observation, PROMPTS[target], processor=processor)
            action = normalize_gripper_action(action, binarize=True)
            action = invert_gripper_action(action)
            if ep_acts is not None:
                ep_acts.append(np.asarray(action, np.float32))     # executed 7-DoF (D_var)
            PL.pre(obs)
            obs, _, done, _ = env.step(action.tolist())
            if done:
                break
            t += 1
        except Exception as e:
            logging.error(f"step {t}: {e}"); break
    _, box_lb, box_ub = _basket_box(sim)
    final_in = _in_box(np.asarray(obs[target + "_pos"][:3], np.float32), box_lb, box_ub)
    PL.end(obs, sim, target, final_in)
    return bool(final_in), bool(ever_in), t


def run_scene(scene_idx, model, processor, cfg, resize_size, a, out_dir, act_root):
    bddls = sorted(glob.glob(str(BDDL_DIR / "*.bddl")))
    assert len(bddls) == 180, f"expected 180 bddl, got {len(bddls)}"
    bddl = bddls[scene_idx]
    name = pathlib.Path(bddl).stem
    init = np.asarray(torch.load(str(INIT_DIR / f"{name}.pruned_init"), weights_only=False))
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
    env.seed(a.seed)
    results, scene_eps = [], []
    for target in PB6:                       # x6: every scene asks for all 6 objects, one rollout each
        ep_acts = []
        final_in, ever_in, steps = run_one(model, processor, cfg, resize_size,
                                           env, init[0], target, a, ep_acts)
        scene_eps.append(np.asarray(ep_acts, np.float32))
        results.append({"scene": name, "target": target, "init": 0,
                        "final_in": final_in, "ever_in": ever_in, "steps": steps,
                        "target_in_prior_slot": SHORT[target] == name.split("_")[1]})
        json.dump(results, open(out_dir / f"{name}.json", "w"), indent=1)
        logging.info(f"[{name}] ask={SHORT[target]} final_in={final_in} ever_in={ever_in} steps={steps}")
    env.close()
    PL.save(name)
    # save (6, T_i, 7) ragged object array — same format as UniVLA/MemoryVLA D_var
    ad = act_root / name; ad.mkdir(parents=True, exist_ok=True)
    arr = np.empty(len(scene_eps), dtype=object)
    for i, e in enumerate(scene_eps):
        arr[i] = e
    np.save(ad / f"{name}.npy", arr, allow_pickle=True)
    sr = float(np.mean([r["final_in"] for r in results]))
    print(f"=== [{name}] SR {sr:.3f} ({sum(r['final_in'] for r in results)}/6)  saved {len(scene_eps)} eps ===")
    return results


def main(a: Args) -> None:
    assert torch.cuda.is_available(), "need a GPU node"
    stats = json.load(open(os.path.join(a.ckpt, "dataset_statistics.json")))
    unnorm_key = list(stats.keys())[0]
    cfg = SimpleNamespace(model_family="openvla", pretrained_checkpoint=a.ckpt,
                          load_in_8bit=False, load_in_4bit=False,
                          unnorm_key=unnorm_key, center_crop=True)
    logging.info(f"[load] ckpt={a.ckpt}  unnorm_key={unnorm_key}")
    model = get_model(cfg)
    processor = get_processor(cfg)
    resize_size = get_image_resize_size(cfg)
    assert unnorm_key in model.norm_stats, f"unnorm_key {unnorm_key} not in norm_stats"

    here = pathlib.Path(__file__).resolve().parent
    out_dir = here / a.out / a.act_tag; out_dir.mkdir(parents=True, exist_ok=True)
    act_root = here / a.actdir / (a.act_tag + "_action_files")
    scene_list = [int(s) for s in a.scenes.replace(",", " ").split()]
    logging.info(f"[scenes] {scene_list}  act_tag={a.act_tag}")
    allr = []
    for si in scene_list:
        allr += run_scene(si, model, processor, cfg, resize_size, a, out_dir, act_root)
    sr = float(np.mean([r["final_in"] for r in allr]))
    print(f"\n=== OVERALL SR {sr:.3f} ({sum(r['final_in'] for r in allr)}/{len(allr)}) "
          f"over {len(scene_list)} scenes ===")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
