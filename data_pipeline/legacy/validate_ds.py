"""Structural validation of a merged LeRobot v2.1 dataset (pyarrow+PIL, no LeRobot API needed)."""
import sys, json, glob, pathlib, io
import pyarrow.parquet as pq
from PIL import Image

root = pathlib.Path(sys.argv[1])
info = json.loads((root / "meta" / "info.json").read_text())
eps = [json.loads(l) for l in open(root / "meta" / "episodes.jsonl") if l.strip()]
pqs = sorted(glob.glob(str(root / "data" / "chunk-000" / "episode_*.parquet")))
assert len(pqs) == info["total_episodes"] == len(eps), (len(pqs), info["total_episodes"], len(eps))

tot = 0
expect_idx = 0
img_ok = False
for i, f in enumerate(pqs):
    t = pq.read_table(f)
    n = t.num_rows
    assert t.column("episode_index")[0].as_py() == i, f"ep_index mismatch @ {i}"
    idx = t.column("index").to_pylist()
    assert idx == list(range(expect_idx, expect_idx + n)), f"index not contiguous @ ep{i}"
    assert eps[i]["length"] == n, f"length mismatch @ ep{i}"
    expect_idx += n
    tot += n
    if not img_ok:
        b = t.column("image")[0].as_py()["bytes"]
        im = Image.open(io.BytesIO(b))
        assert im.size == (256, 256), im.size
        img_ok = True
assert tot == info["total_frames"], (tot, info["total_frames"])
# task_index within range
maxti = max(pq.read_table(pqs[-1]).column("task_index").to_pylist())
assert maxti < info["total_tasks"]
print(f"VALIDATE OK: {len(pqs)} episodes, {tot} frames, index contiguous, "
      f"image=256x256, total_tasks={info['total_tasks']}")
