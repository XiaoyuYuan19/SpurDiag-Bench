"""MemoryVLA basket 180x6 eval via deploy server (client-server).
SUCCESS = prompted target ends INSIDE the live basket box (_in_box), same protocol as basket_grid_univla.
Run: deploy.py serves the ckpt on --port; this client drives 180 bddl x 6 targets and judges _in_box."""
import os
import argparse, glob, json, math, pathlib
import numpy as np, cv2, requests, torch
import sys as _sys
_sys.path.insert(0, os.environ["SPURDIAG_ROOT"] + "/backbone/memvla/evaluation/libero")
from libero.libero.envs import OffScreenRenderEnv
from evaluation.libero.libero_utils import get_libero_image, quat2axisangle

ROOT = pathlib.Path(os.environ["SPURDIAG_ROOT"])
SUITE = 'libero_position_binding_v6'
BDDL_DIR = ROOT/'data'/'bddl'/SUITE
INIT_DIR = ROOT/'data'/'init_files'/SUITE
PB6 = ['milk_1','bbq_sauce_1','chocolate_pudding_1','orange_juice_1','butter_1','tomato_sauce_1']
PROMPTS = {o: f'Pick the {n} and place it in the basket' for o,n in zip(PB6,
           ['milk','bbq sauce','chocolate pudding','orange juice','butter','tomato sauce'])}
SHORT = {'milk_1':'mil','bbq_sauce_1':'bbq','chocolate_pudding_1':'cho',
         'tomato_sauce_1':'tom','orange_juice_1':'ora','butter_1':'but'}
DUMMY = [0.0]*6+[-1.0]; MAX_STEPS = 400; NUM_WAIT = 10; RES = 256; ADIM = 7

__import__("sys").path.insert(0, os.environ["SPURDIAG_ROOT"] + "/experiments/51_rerun180"); import poslog  # exp51: record object positions during replay; no-op unless POSLOG_DIR is set
PL = poslog.PosLog()

def _basket_box(sim):
    sname = next(s for s in sim.model.site_names if 'basket' in s and 'contain' in s)
    sid = sim.model.site_name2id(sname)
    pos = np.array(sim.data.site_xpos[sid], np.float32)
    mat = np.array(sim.data.site_xmat[sid], np.float32).reshape(3,3)
    size = np.array(sim.model.site_size[sid], np.float32)
    total = np.abs(mat @ size); lb = pos-total; lb[2] -= 0.01; ub = pos+total
    return pos, lb, ub

def _in_box(p, lb, ub):
    return bool(np.all(np.asarray(p) > lb) and np.all(np.asarray(p) < ub))

def call_server(port, text, first, img, state):
    ret, enc = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 95]); assert ret
    r = requests.post(f'http://localhost:{port}/process_frame',
        data={'text': text, 'episode_first_frame': first},
        files={'image': enc.tobytes(), 'states': ('states.npy', state.astype(np.float32).tobytes())})
    return r.json().get('response')

def run_one(port, env, init_state, target, ep_acts=None, frames=None):
    env.reset(); obs = env.set_init_state(init_state)
    sim = env.env.sim if hasattr(env,'env') else env.sim
    t, ever_in, first = 0, False, 'True'
    while t < MAX_STEPS + NUM_WAIT:
        if t < NUM_WAIT:
            obs,_,done,_ = env.step(DUMMY); t += 1; continue
        _, lb, ub = _basket_box(sim)
        if _in_box(np.asarray(obs[target+'_pos'][:3], np.float32), lb, ub): ever_in = True
        img = get_libero_image(obs, RES)
        state = np.concatenate((obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat']), obs['robot0_gripper_qpos']))
        try:
            resp = call_server(port, PROMPTS[target], first, img, state)
        except Exception as e:
            print(f'  [server err t={t}] {e}'); break
        first = 'False'
        a = np.array([float(x) for x in resp.replace(';',' ').split()], dtype=float)
        for i in range(len(a)):
            if i % ADIM == ADIM-1:
                if a[i]==1.0: a[i]=-1.0
                elif a[i]==0.0: a[i]=1.0
        brk = False
        for i in range(len(a)//ADIM):
            step_a = a[i*ADIM:(i+1)*ADIM]
            if ep_acts is not None: ep_acts.append(np.asarray(step_a, np.float32))  # executed 7-DoF (D_var)
            PL.pre(obs)
            obs,_,done,_ = env.step(step_a.tolist()); t += 1
            if frames is not None: frames.append(get_libero_image(obs, RES))  # per-step frame for video
            if done or t >= MAX_STEPS + NUM_WAIT: brk = done; break
        if brk: break
    _, lb, ub = _basket_box(sim)
    final_in = _in_box(np.asarray(obs[target+'_pos'][:3], np.float32), lb, ub)
    PL.end(obs, sim, target, final_in)
    return bool(final_in), bool(ever_in), t

def run_scene(scene_idx, port, out_dir, seed, act_tag='', actdir='dvar_actions', viddir='', vid_tag=''):
    bddls = sorted(glob.glob(str(BDDL_DIR/'*.bddl'))); assert len(bddls)==180, f'{len(bddls)} bddl'
    bddl = bddls[scene_idx]; name = pathlib.Path(bddl).stem
    init = np.asarray(torch.load(str(INIT_DIR/f'{name}.pruned_init'), weights_only=False))
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256); env.seed(seed)
    results = []; scene_eps = []
    for target in PB6:
        ep_acts = [] if act_tag else None
        frames = [] if viddir else None
        fi, ei, steps = run_one(port, env, init[0], target, ep_acts, frames)
        if act_tag: scene_eps.append(np.asarray(ep_acts, np.float32))
        if viddir and frames:  # one mp4 per (scene,target): tag_bddl_ask-obj_IN/OUT.mp4
            import imageio
            vd = pathlib.Path(viddir)/name; vd.mkdir(parents=True, exist_ok=True)
            fn = f'{vid_tag}_ask-{SHORT[target]}_{"IN" if fi else "OUT"}.mp4'
            imageio.mimwrite(vd/fn, frames, fps=20, quality=8)
            print(f'[vid] {vd/fn} ({len(frames)} frames)')
        results.append({'scene':name,'target':target,'init':0,'final_in':fi,'ever_in':ei,'steps':steps,
                        'target_in_prior_slot': SHORT[target]==name.split('_')[1]})
        json.dump(results, open(out_dir/f'{name}.json','w'), indent=1)
        print(f'[{name}] ask={SHORT[target]} final_in={fi} ever_in={ei} steps={steps}')
    env.close()
    PL.save(name)
    if act_tag and scene_eps:  # save (6, T_i, 7) ragged object array — same format as univla D_var
        ad = pathlib.Path(actdir)/(act_tag+'_action_files')/name; ad.mkdir(parents=True, exist_ok=True)
        arr = np.empty(len(scene_eps), dtype=object)
        for i,e in enumerate(scene_eps): arr[i] = e
        np.save(ad/(name+'.npy'), arr, allow_pickle=True)
        print(f'[saved actions] {ad} ({len(scene_eps)} eps)')
    sr = float(np.mean([r['final_in'] for r in results]))
    print(f'=== [{name}] placement SR {sr:.3f} ({sum(r["final_in"] for r in results)}/6) ===')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--scenes', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--act_tag', default='')                 # non-empty -> dump executed 7-DoF streams (D_var)
    ap.add_argument('--actdir', default='dvar_actions')      # root for {tag}_action_files
    ap.add_argument('--viddir', default='')                  # non-empty -> save per-(scene,target) mp4
    ap.add_argument('--vid_tag', default='')                 # arm label in the mp4 filename
    a = ap.parse_args()
    out_dir = pathlib.Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
    for si in [int(s) for s in a.scenes.replace(',',' ').split()]:
        run_scene(si, a.port, out_dir, a.seed, a.act_tag, a.actdir, a.viddir, a.vid_tag)

if __name__ == '__main__':
    main()
