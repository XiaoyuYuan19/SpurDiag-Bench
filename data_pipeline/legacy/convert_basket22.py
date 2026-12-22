"""exp22.1: convert data/demos_basket_v1/ep_*.npz -> LeRobot dataset, ONE collection -> 3 splits
via a convert-time filter on the TARGET's START xy against the held-out circle (exp19/20 geometry).
--per-object N balances the set: pick exactly N successes PER OBJECT (seeded) BEFORE the mode filter,
so full/holeout/inhole all derive from the same balanced pool.

  --mode full     keep all                                  -> local/spurdiag_oracledemos_basket
  --mode holeout  drop demos with target START inside hole  -> local/spurdiag_oracledemos_basket_holeout
  --mode inhole   keep ONLY demos with target inside hole    -> local/spurdiag_oracledemos_basket_inhole

Hole: center (-0.03, -0.09), radius 0.05 m  (target start xy = layout[target]).
Run in the server venv: $OPENPI_ROOT/.venv/bin/python.
"""
import collections, glob, pathlib, shutil
import numpy as np, tyro
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset

ROOT = pathlib.Path(__file__).resolve().parents[2]
DEMO_DIR = ROOT / "data" / "demos_basket_v1"
PB6 = ["milk_1", "bbq_sauce_1", "chocolate_pudding_1", "orange_juice_1", "butter_1", "tomato_sauce_1"]
HOLE_C = np.array([-0.03, -0.09], np.float32)
HOLE_R = 0.05
REPO = {"full": "local/spurdiag_oracledemos_basket",
        "holeout": "local/spurdiag_oracledemos_basket_holeout",
        "inhole": "local/spurdiag_oracledemos_basket_inhole"}


def in_hole(d):
    xy = d["layout"][PB6.index(str(d["target"]))]
    return float(np.linalg.norm(xy - HOLE_C)) < HOLE_R


def keep(d, mode):
    return {"full": True, "holeout": not in_hole(d), "inhole": in_hole(d)}[mode]


def select_balanced(files, per_object, seed):
    """Pick exactly `per_object` files per target object (seeded). Returns the chosen file list."""
    by_obj = collections.defaultdict(list)
    for fn in files:
        by_obj[str(np.load(fn, allow_pickle=True)["target"])].append(fn)  # lazy: reads only 'target'
    rng = np.random.default_rng(seed)
    chosen = []
    for obj in sorted(by_obj):
        fns = sorted(by_obj[obj])
        if len(fns) < per_object:
            raise SystemExit(f"{obj} has only {len(fns)} < {per_object}; lower --per-object")
        idx = sorted(rng.choice(len(fns), per_object, replace=False))
        chosen += [fns[i] for i in idx]
    print(f"balanced: {per_object}/object over {len(by_obj)} objects = {len(chosen)} episodes")
    return chosen


def main(mode: str = "full", per_object: int = 0, seed: int = 0, limit: int = 0, overwrite: bool = True, demo_dir: str = "", writer_procs: int = 5, writer_threads: int = 10, shard_id: int = 0, n_shards: int = 1, repo_suffix: str = ""):
    assert mode in REPO, f"mode must be one of {list(REPO)}"
    repo = REPO[mode] + repo_suffix
    out = HF_LEROBOT_HOME / repo
    if out.exists():
        if not overwrite:
            raise SystemExit(f"{out} exists; pass --overwrite")
        shutil.rmtree(out)

    ds = LeRobotDataset.create(
        repo_id=repo, robot_type="panda", fps=10,
        features={
            "image": {"dtype": "image", "shape": (256, 256, 3), "names": ["height", "width", "channel"]},
            "wrist_image": {"dtype": "image", "shape": (256, 256, 3), "names": ["height", "width", "channel"]},
            "state": {"dtype": "float32", "shape": (8,), "names": ["state"]},
            "actions": {"dtype": "float32", "shape": (7,), "names": ["actions"]},
        },
        image_writer_threads=writer_threads, image_writer_processes=writer_procs,
    )

    _dd = pathlib.Path(demo_dir) if demo_dir else DEMO_DIR
    files = sorted(glob.glob(str(_dd / "ep_*.npz")))
    if per_object:
        files = select_balanced(files, per_object, seed)   # balanced pool BEFORE the hole filter
    if limit:
        files = files[:limit]
    if n_shards > 1:
        files = files[shard_id::n_shards]
    kept = skipped = 0
    per_obj_kept = collections.Counter()
    for k, fn in enumerate(files):
        d = np.load(fn, allow_pickle=True)
        if not keep(d, mode):
            skipped += 1
            continue
        prompt = str(d["prompt"])
        for t in range(len(d["actions"])):
            ds.add_frame({
                "image": d["images"][t], "wrist_image": d["wrists"][t],
                "state": d["states"][t].astype(np.float32),
                "actions": d["actions"][t].astype(np.float32), "task": prompt,
            })
        ds.save_episode()
        kept += 1
        per_obj_kept[str(d["target"])[:3]] += 1
        if (k + 1) % 50 == 0 or k == len(files) - 1:
            print(f"  {k+1}/{len(files)} scanned  kept={kept} skipped={skipped}")
    print(f"CONVERT DONE [{mode}]: kept={kept} skipped={skipped}  per-object={dict(per_obj_kept)}")
    print(f"  hole C={HOLE_C.tolist()} R={HOLE_R} -> {out}")


if __name__ == "__main__":
    tyro.cli(main)
