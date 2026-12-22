"""Convert our image-backed LeRobot (images in parquet) to video-backed (mp4)
so GR00T / VLA-JEPA can read it. Uses pyav (libx264, all-intra) — no system ffmpeg.

  --init                 create DST, copy meta, rewrite info.json (video dtype), exit
  --shard K --nshards N  convert episodes with (idx % N == K): write parquet(no img) + 2 mp4
  --limit M              only first M episodes (for a quick end-to-end check)
"""
import argparse, glob, io, json, os, shutil
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
import av

SRC = os.environ.get("BASKET_VIDEO_SRC",
      "/scratch/project_2019711/xyuan/SpurDiag-Bench/datasets/lerobot/local/spurdiag_oracledemos_basket_holeout_4x")
DST = os.environ.get("BASKET_VIDEO_DST",
      "/scratch/project_2019711/xyuan/SpurDiag-Bench/datasets/lerobot/local/spurdiag_basket_4x_no_noops_1.0.0_lerobot")
VIDEO_KEYS = ["image", "wrist_image"]
FPS = 10


def ep_files():
    fs = sorted(glob.glob(SRC + "/data/**/*.parquet", recursive=True))
    return fs


def ep_index(path):
    return int(os.path.basename(path).replace("episode_", "").replace(".parquet", ""))


def decode_col(table, col):
    out = []
    for cell in table.column(col).to_pylist():
        raw = cell["bytes"] if isinstance(cell, dict) else cell
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        out.append(np.asarray(im))
    return out  # list of (H,W,3) uint8


def encode_mp4(frames, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    H, W = frames[0].shape[:2]
    container = av.open(out_path, mode="w")
    stream = container.add_stream("libx264", rate=FPS)
    stream.width, stream.height = W, H
    stream.pix_fmt = "yuv420p"
    stream.codec_context.gop_size = 1          # all-intra -> exact per-timestamp seek
    stream.options = {"crf": "18", "g": "1"}
    for arr in frames:
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(arr), format="rgb24")
        for pkt in stream.encode(frame):
            container.mux(pkt)
    for pkt in stream.encode(None):
        container.mux(pkt)
    container.close()


def do_init():
    os.makedirs(DST + "/meta", exist_ok=True)
    for m in ["episodes.jsonl", "episodes_stats.jsonl", "tasks.jsonl", "modality.json"]:
        s = os.path.join(SRC, "meta", m)
        if os.path.exists(s):
            shutil.copy(s, os.path.join(DST, "meta", m))
    info = json.load(open(os.path.join(SRC, "meta", "info.json")))
    for k in VIDEO_KEYS:
        feat = info["features"][k]
        feat["dtype"] = "video"
        H = feat["shape"][feat["names"].index("height")]
        W = feat["shape"][feat["names"].index("width")]
        C = feat["shape"][feat["names"].index("channel")]
        vinfo = {
            "video.fps": float(FPS),
            "video.height": int(H),
            "video.width": int(W),
            "video.channels": int(C),
            "video.codec": "h264",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "has_audio": False,
        }
        feat["video_info"] = vinfo
        feat["info"] = vinfo  # GR00T reads either video_info or info
    info["total_videos"] = info.get("total_episodes", 0) * len(VIDEO_KEYS)
    json.dump(info, open(os.path.join(DST, "meta", "info.json"), "w"), indent=4)
    print("[init] wrote", DST, "video features:", VIDEO_KEYS)


def do_shard(shard, nshards, limit):
    files = ep_files()
    if limit:
        files = files[:limit]
    mine = [f for f in files if ep_index(f) % nshards == shard]
    print(f"[shard {shard}/{nshards}] {len(mine)} episodes")
    for i, f in enumerate(mine):
        idx = ep_index(f)
        chunk = idx // 1000
        t = pq.read_table(f)
        for k in VIDEO_KEYS:
            frames = decode_col(t, k)
            outp = f"{DST}/videos/chunk-{chunk:03d}/{k}/episode_{idx:06d}.mp4"
            encode_mp4(frames, outp)
        keep = [c for c in t.column_names if c not in VIDEO_KEYS]
        t2 = t.select(keep)
        pp = f"{DST}/data/chunk-{chunk:03d}/episode_{idx:06d}.parquet"
        os.makedirs(os.path.dirname(pp), exist_ok=True)
        pq.write_table(t2, pp)
        if i % 20 == 0:
            print(f"  [{shard}] {i+1}/{len(mine)} ep{idx} done", flush=True)
    print(f"[shard {shard}] DONE {len(mine)} episodes")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.init:
        do_init()
    else:
        do_shard(a.shard, a.nshards, a.limit)
