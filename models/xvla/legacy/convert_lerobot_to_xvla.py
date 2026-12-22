#!/usr/bin/env python
"""LeRobot v2.1 (libero / franka) -> X-VLA abs_action_6d HDF5, WITHOUT sim replay.

The LeRobot `observation.state[t]` already IS the absolute EEF pose
(xyz + axis_angle*3 + gripper*2), verified by inspection. So:
  abs_action_6d[t] = [ state.xyz(3), axisangle->rot6d(6), action.gripper(1) ]
    - pose (pos+rot6d) taken from observation.state  (absolute)
    - gripper command taken from action[:,6]         (stock {0,1} / basket {-1,1};
      X-VLA handler binarizes with >0, so either range maps correctly to close=1)
Images are read from the LeRobot mp4 videos (one frame per timestep, T frames).

Frame alignment: LiberoHandler.get_image_datasets drops the FIRST image frame.
LeRobot images are aligned 1:1 with states (T frames), so we prepend a duplicate
of frame 0 -> store T+1 frames; after the handler drops frame 0 we get the original
T frames aligned with abs_action_6d[T].

Output h5 (one per episode) is byte-for-byte the same schema LiberoHandler reads:
  abs_action_6d[T,10] float32 ; agentview[T+1] jpg vlen ; wrist[T+1] jpg vlen ; instruction str
Reused for BOTH stock libero_object and the basket data (just point --lerobot_dir).
Pure CPU (parquet + video decode + jpg encode); no sim, no GPU.
"""
import os, glob, json, argparse
import numpy as np, h5py, cv2, av
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as R


def aa_to_rot6d(aa):
    # (N,3) axis-angle -> (N,6): first two columns of the rotation matrix
    m = R.from_rotvec(aa).as_matrix()            # (N,3,3)
    return np.concatenate([m[:, :, 0], m[:, :, 1]], axis=-1).astype(np.float32)


def read_video(path):
    container = av.open(path)
    frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    container.close()
    return np.stack(frames)                       # (T,H,W,3) RGB


def encode_jpg(img):
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(img),
                           [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok
    return np.frombuffer(buf.tobytes(), dtype=np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lerobot_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--flip_agentview", action="store_true",
                    help="rotate agentview 180 (only if LeRobot images are upside-down)")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    info = json.load(open(os.path.join(a.lerobot_dir, "meta/info.json")))
    feats = info["features"]
    img_keys = [k for k, v in feats.items()
                if isinstance(v.get("shape"), list) and len(v["shape"]) == 3 and v["shape"][-1] == 3]
    wrist_key = [k for k in img_keys if "wrist" in k][0]
    main_key = [k for k in img_keys if "wrist" not in k][0]
    state_key = "observation.state" if "observation.state" in feats else "state"
    action_key = "action" if "action" in feats else "actions"
    chunks_size = info["chunks_size"]
    data_tmpl = os.path.join(a.lerobot_dir, info["data_path"])
    video_tmpl = os.path.join(a.lerobot_dir, info["video_path"])

    tasks = {}
    for line in open(os.path.join(a.lerobot_dir, "meta/tasks.jsonl")):
        j = json.loads(line); tasks[j["task_index"]] = j["task"]

    total = info["total_episodes"]
    eps = [e for e in range(total) if e % a.nshards == a.shard]
    print(f"[shard {a.shard}/{a.nshards}] main={main_key} wrist={wrist_key} "
          f"state={state_key} action={action_key} eps={len(eps)}", flush=True)

    vlen = h5py.vlen_dtype(np.uint8)
    sdt = h5py.string_dtype(encoding="utf-8")
    n = 0
    for e in eps:
        ch = e // chunks_size
        d = pq.read_table(data_tmpl.format(episode_chunk=ch, episode_index=e)).to_pydict()
        state = np.array(d[state_key], dtype=np.float32)    # (T,8)
        action = np.array(d[action_key], dtype=np.float32)  # (T,7)
        instr = tasks[int(np.array(d["task_index"])[0])]

        pos = state[:, 0:3]
        rot6d = aa_to_rot6d(state[:, 3:6])
        grip = action[:, 6:7]
        abs6d = np.concatenate([pos, rot6d, grip], axis=-1).astype(np.float32)   # (T,10)

        main_imgs = read_video(video_tmpl.format(episode_chunk=ch, episode_index=e, video_key=main_key))
        wrist_imgs = read_video(video_tmpl.format(episode_chunk=ch, episode_index=e, video_key=wrist_key))
        if a.flip_agentview:
            main_imgs = main_imgs[:, ::-1, ::-1, :]
        # prepend duplicate first frame so handler's drop-first re-aligns to T actions
        main_store = np.concatenate([main_imgs[0:1], main_imgs], axis=0)
        wrist_store = np.concatenate([wrist_imgs[0:1], wrist_imgs], axis=0)

        outp = os.path.join(a.out_dir, f"ep{e:06d}.h5")
        with h5py.File(outp, "w") as g:
            g.create_dataset("abs_action_6d", data=abs6d)
            da = g.create_dataset("agentview", (len(main_store),), dtype=vlen)
            dw = g.create_dataset("wrist", (len(wrist_store),), dtype=vlen)
            for i, im in enumerate(main_store):
                da[i] = encode_jpg(im)
            for i, im in enumerate(wrist_store):
                dw[i] = encode_jpg(im)
            g.create_dataset("instruction", data=instr, dtype=sdt)
        n += 1
        if n <= 3 or n % 50 == 0:
            print(f"  ok ep{e} T={abs6d.shape[0]} imgs={main_imgs.shape} -> {os.path.basename(outp)}", flush=True)

    print(f"[shard {a.shard}] DONE ok={n}", flush=True)


if __name__ == "__main__":
    main()
