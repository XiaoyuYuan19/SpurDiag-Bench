"""S4.1 grid eval for UniVLA (CORRECT eval set). Structure = exp14.1 rollout_grid.py:
iterate the 180 libero_position_binding_v6 bddl (each = one position order placing the 6 objects
at the FIXED 2x3 grid slots), use the bddl's jittered init states (NO teleport), and for EACH
scene ask for ALL 6 objects (x6) x n_init. Success = the PROMPTED target ends up INSIDE the LIVE
basket box (_in_box placement, matching S4.3) -- NOT the old z-rise grasp judge (that was a bug).
Policy = UniVLA native in-process inference (get_latent_action + temporal-ensemble ActionDecoder
+ hist_action + unnorm + gripper), same as run_libero_eval.py. Saves an mp4 for every rollout."""
import collections, dataclasses, glob, json, logging, math, os, pathlib, sys
import numpy as np, torch, tyro, imageio

REPO = os.environ["SPURDIAG_ROOT"] + "/backbone/univla"
os.environ.setdefault("UNIVLA_ATTN", "sdpa")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, REPO)
from types import SimpleNamespace

from libero.libero.envs import OffScreenRenderEnv
from experiments.robot.libero.libero_utils import get_libero_image, quat2axisangle
from experiments.robot.openvla_utils import get_processor
from experiments.robot.robot_utils import (
    get_latent_action, get_model, get_image_resize_size,
    invert_gripper_action, normalize_gripper_action,
)
from experiments.robot.libero.run_libero_eval import ActionDecoder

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
MAX_STEPS = 400          # placement horizon (grasp-only rollout_grid used 280)
WINDOW = 12
LAT_DETOK = [f'<ACT_{i}>' for i in range(32)]


@dataclasses.dataclass
class Args:
    ckpt: str
    ad_path: str
    scenes: str = "0 1 2 3 4 5"      # bddl scene indices to eval (default first 6)
    n_init: int = 1                  # jittered init states per (scene,target)
    save_video: int = 1              # 1=save every rollout, 0=none
    save_actions: int = 0            # 1=dump executed 7-DoF action stream per scene
    act_tag: str = "base"           # tag for {tag}_action_files dir
    actdir: str = "dvar_actions"    # root dir for action files
    num_steps_wait: int = 10
    seed: int = 7
    fps: int = 20
    out: str = "results_grid"
    viddir: str = "videos_grid"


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


def run_one(model, processor, decoder, cfg, resize_size, env, init_state, target, a, frames):
    """UniVLA closed-loop from a grid init state. SUCCESS = target ends inside the LIVE basket box."""
    env.reset()
    obs = env.set_init_state(init_state)
    sim = env.env.sim if hasattr(env, "env") else env.sim
    decoder.reset()
    prev_hist = ['']
    t, ever_in = 0, False
    ep_actions = []
    while t < MAX_STEPS + a.num_steps_wait:
        frames.append(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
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
            latent_action, visual_embed, generated_ids = get_latent_action(
                cfg, model, observation, PROMPTS[target], processor=processor, hist_action=prev_hist[-1])
            hist = ''
            for lid in generated_ids[0]:
                hist += LAT_DETOK[lid.item() - 32001]
            prev_hist.append(hist)
            stats = model.get_action_stats(cfg.unnorm_key)
            mask = stats.get("mask", np.ones_like(stats["q01"], dtype=bool))
            action_high, action_low = np.array(stats["q99"]), np.array(stats["q01"])
            action = decoder(latent_action, visual_embed, mask, action_low, action_high)
            action = normalize_gripper_action(action, binarize=True)
            action = invert_gripper_action(action)
            ep_actions.append(np.asarray(action, np.float32))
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
    return bool(final_in), bool(ever_in), t, ep_actions


def run_scene(scene_idx, model, processor, decoder, cfg, resize_size, a, here, out_dir):
    bddls = sorted(glob.glob(str(BDDL_DIR / "*.bddl")))
    assert len(bddls) == 180, f"expected 180 bddl, got {len(bddls)}"
    bddl = bddls[scene_idx]
    name = pathlib.Path(bddl).stem
    init = np.asarray(torch.load(str(INIT_DIR / f"{name}.pruned_init"), weights_only=False))
    n_init = min(a.n_init, init.shape[0])
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
    env.seed(a.seed)
    results = []
    scene_eps = []
    for target in PB6:                       # <-- the x6: every scene asks for all 6 objects
        for k in range(n_init):
            frames = []
            final_in, ever_in, steps, ep_acts = run_one(model, processor, decoder, cfg, resize_size,
                                               env, init[k], target, a, frames)
            if a.save_actions and k == 0:
                scene_eps.append(np.asarray(ep_acts, np.float32))
            results.append({"scene": name, "target": target, "init": k,
                            "final_in": final_in, "ever_in": ever_in, "steps": steps,
                            "target_in_prior_slot": SHORT[target] == name.split("_")[1]})
            if a.save_video and frames:
                vd = here / a.viddir / name; vd.mkdir(parents=True, exist_ok=True)
                imageio.mimwrite(vd / f"ask-{SHORT[target]}_init{k}_{'IN' if final_in else 'OUT'}.mp4",
                                 frames, fps=a.fps, quality=8)
            json.dump(results, open(out_dir / f"{name}.json", "w"), indent=1)
            logging.info(f"[{name}] ask={SHORT[target]} init{k} final_in={final_in} "
                         f"ever_in={ever_in} steps={steps}")
    env.close()
    PL.save(name)
    if a.save_actions and scene_eps:
        ad = here / a.actdir / (a.act_tag + "_action_files") / name
        ad.mkdir(parents=True, exist_ok=True)
        arr = np.empty(len(scene_eps), dtype=object)
        for i, e in enumerate(scene_eps): arr[i] = e
        np.save(ad / (name + ".npy"), arr, allow_pickle=True)
        logging.info(f"[saved actions] {ad} ({len(scene_eps)} eps)")
    sr = float(np.mean([r["final_in"] for r in results]))
    print(f"=== [{name}] placement SR {sr:.3f} ({sum(r['final_in'] for r in results)}/{len(results)}) ===")
    return results


def main(a: Args) -> None:
    assert torch.cuda.is_available(), "need a GPU node"
    stats = json.load(open(os.path.join(a.ckpt, "dataset_statistics.json")))
    unnorm_key = list(stats.keys())[0]
    cfg = SimpleNamespace(
        model_family="openvla", pretrained_checkpoint=a.ckpt,
        load_in_8bit=False, load_in_4bit=False,
        task_suite_name="libero_object", unnorm_key=unnorm_key, center_crop=True,
    )
    logging.info(f"[load] ckpt={a.ckpt}\n[load] ad_path={a.ad_path}  unnorm_key={unnorm_key}")
    model = get_model(cfg)
    processor = get_processor(cfg)
    resize_size = get_image_resize_size(cfg)
    decoder = ActionDecoder(WINDOW).cuda()
    decoder.net.load_state_dict(torch.load(a.ad_path))
    decoder.eval()
    assert unnorm_key in model.norm_stats, f"unnorm_key {unnorm_key} not in norm_stats"

    here = pathlib.Path(__file__).resolve().parent
    out_dir = here / a.out; out_dir.mkdir(parents=True, exist_ok=True)
    scene_list = [int(s) for s in a.scenes.replace(",", " ").split()]
    logging.info(f"[scenes] {scene_list}  n_init={a.n_init}")
    allr = []
    for si in scene_list:
        allr += run_scene(si, model, processor, decoder, cfg, resize_size, a, here, out_dir)
    sr = float(np.mean([r["final_in"] for r in allr]))
    print(f"\n=== OVERALL placement SR {sr:.3f} ({sum(r['final_in'] for r in allr)}/{len(allr)}) "
          f"over {len(scene_list)} scenes x6 targets ===")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
