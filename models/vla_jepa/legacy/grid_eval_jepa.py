"""JEPA grid basket eval -- THIN websocket client (runs in UniVLA venv for libero+basket).
Server = deployment/model_server/server_policy.py (JEPA venv) hosts the model. Same S4.1 180-grid
(fixed-slot bddl + jittered pruned_init, NO teleport) x6 targets + in_box placement judge as
basket_grid_univla.py. Actions come from server predict_action; unnorm + gripper + action-chunk
replay replicate examples/LIBERO M1Inference exactly."""
import dataclasses, glob, json, logging, os, pathlib, sys
import numpy as np, torch, tyro, imageio, cv2, yaml

VJ = "/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/vla_jepa"
sys.path.insert(0, VJ)
os.environ.setdefault("MUJOCO_GL", "egl")
from libero.libero.envs import OffScreenRenderEnv
from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy

ROOT = pathlib.Path("/scratch/project_2019711/xyuan/SpurDiag-Bench")
SUITE = "libero_position_binding_v6"
BDDL_DIR = ROOT / "data" / "bddl" / SUITE
INIT_DIR = ROOT / "data" / "init_files" / SUITE
PB6 = ["milk_1","bbq_sauce_1","chocolate_pudding_1","orange_juice_1","butter_1","tomato_sauce_1"]
NAMES = {"milk_1":"milk","bbq_sauce_1":"bbq sauce","chocolate_pudding_1":"chocolate pudding","orange_juice_1":"orange juice","butter_1":"butter","tomato_sauce_1":"tomato sauce"}
SHORT = {"milk_1":"mil","bbq_sauce_1":"bbq","chocolate_pudding_1":"cho","tomato_sauce_1":"tom","orange_juice_1":"ora","butter_1":"but"}
DUMMY = [0.0]*6+[-1.0]

def quat2axisangle(q):
    q = np.asarray(q, dtype=np.float64)
    if q[3] > 1.0: q[3] = 1.0
    elif q[3] < -1.0: q[3] = -1.0
    den = np.sqrt(1.0 - q[3]*q[3])
    if den < 1e-8: return np.zeros(3)
    return (q[:3]*2.0*np.arccos(q[3]))/den

def _basket_box(sim):
    sname = next(s for s in sim.model.site_names if "basket" in s and "contain" in s)
    sid = sim.model.site_name2id(sname); pos = np.array(sim.data.site_xpos[sid], np.float32)
    mat = np.array(sim.data.site_xmat[sid], np.float32).reshape(3,3); size = np.array(sim.model.site_size[sid], np.float32)
    total = np.abs(mat @ size); lb = pos-total; lb[2] -= 0.01; ub = pos+total
    return pos, lb, ub
def _in_box(p, lb, ub): return bool(np.all(np.asarray(p) > lb) and np.all(np.asarray(p) < ub))

def unnormalize(na, stats):
    mask = np.asarray(stats.get("mask", np.ones_like(stats["min"], dtype=bool)))
    hi, lo = np.array(stats["max"]), np.array(stats["min"])
    a = np.clip(na, -1, 1)
    a[:, 6] = np.where(a[:, 6] < 0.5, 0, 1)
    return np.where(mask, 0.5*(a+1)*(hi-lo)+lo, a)

@dataclasses.dataclass
class Args:
    ckpt: str
    host: str = "127.0.0.1"
    port: int = 15100
    scenes: str = "0 1 2 3 4 5"
    n_init: int = 1
    max_steps: int = 400
    num_steps_wait: int = 10
    seed: int = 7
    resize: int = 224
    save_video: int = 1
    out: str = "results_grid"
    viddir: str = "videos_grid"
    unnorm_key: str = ""

def main(a: Args):
    ck = pathlib.Path(a.ckpt); run_dir = ck.parents[1]
    cfg = yaml.safe_load(open(run_dir/"config.yaml"))
    stats_all = json.load(open(run_dir/"dataset_statistics.json"))
    key = a.unnorm_key or next(iter(stats_all.keys()))
    stats = stats_all[key]["action"]
    chunk = cfg["framework"]["action_model"]["future_action_window_size"] + 1
    logging.info("unnorm_key=%s chunk=%d run_dir=%s" % (key, chunk, run_dir))
    client = WebsocketClientPolicy(a.host, a.port)
    here = pathlib.Path(__file__).resolve().parent; out_dir = here/a.out; out_dir.mkdir(parents=True, exist_ok=True)
    bddls = sorted(glob.glob(str(BDDL_DIR/"*.bddl"))); assert len(bddls) == 180, len(bddls)
    allr = []
    for si in [int(s) for s in a.scenes.replace(","," ").split()]:
        name = pathlib.Path(bddls[si]).stem
        init = np.asarray(torch.load(str(INIT_DIR/(name+".pruned_init")), weights_only=False))
        env = OffScreenRenderEnv(bddl_file_name=bddls[si], camera_heights=256, camera_widths=256); env.seed(a.seed)
        results = []
        for target in PB6:
            instr = "Pick the %s and place it in the basket" % NAMES[target]
            for k in range(min(a.n_init, init.shape[0])):
                frames = []; env.reset(); obs = env.set_init_state(init[k])
                sim = env.env.sim if hasattr(env, "env") else env.sim
                t = 0; raw = None
                while t < a.max_steps + a.num_steps_wait:
                    if t < a.num_steps_wait:
                        obs, _, done, _ = env.step(DUMMY); t += 1; continue
                    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                    frames.append(img)
                    state = np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]))
                    step = t - a.num_steps_wait
                    if step % chunk == 0:
                        im = [cv2.resize(img, (a.resize, a.resize), interpolation=cv2.INTER_AREA),
                              cv2.resize(wrist, (a.resize, a.resize), interpolation=cv2.INTER_AREA)]
                        resp = client.infer({"batch_images":[im], "instructions":[instr], "unnorm_key":key,
                                             "do_sample":False, "use_ddim":True, "num_ddim_steps":10, "state":[state[None]]})
                        raw = unnormalize(np.asarray(resp["data"]["normalized_actions"])[0], stats)
                    act = raw[step % chunk]
                    grip = 2.0*(float(act[6]) > 0.5) - 1.0  # env +1=close/-1=open (basket needs this, cf UniVLA invert_gripper_action)
                    delta = np.concatenate([act[:3], act[3:6], [grip]])
                    obs, _, done, _ = env.step(delta.tolist())
                    if done: break
                    t += 1
                _, lb, ub = _basket_box(sim)
                fin = _in_box(np.asarray(obs[target+"_pos"][:3], np.float32), lb, ub)
                results.append({"scene":name, "target":target, "init":k, "final_in":bool(fin), "steps":t})
                if a.save_video and frames:
                    vd = here/a.viddir/name; vd.mkdir(parents=True, exist_ok=True)
                    imageio.mimwrite(vd/("ask-%s_init%d_%s.mp4" % (SHORT[target], k, "IN" if fin else "OUT")), frames, fps=20, quality=8)
                json.dump(results, open(out_dir/(name+".json"), "w"), indent=1)
                logging.info("[%s] ask=%s final_in=%s steps=%d" % (name, SHORT[target], fin, t))
        env.close(); allr += results
        sr = float(np.mean([r["final_in"] for r in results])); print("=== [%s] SR %.3f ===" % (name, sr))
    sr = float(np.mean([r["final_in"] for r in allr]))
    print("=== OVERALL SR %.3f (%d/%d) ===" % (sr, sum(r["final_in"] for r in allr), len(allr)))

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True); main(tyro.cli(Args))
