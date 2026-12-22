"""Aggregate sharded basket-grid results: glob per-scene {name}.json under a tag dir, dedup by
(scene,target,init), print SR + home/cond slices. Pure-python (no numpy) so it runs on the login
python3. Usage: aggregate_basket.py <tag_dir>"""
import glob, json, sys

d = sys.argv[1]
allr = []
for f in glob.glob(d + "/*.json"):
    if f.endswith("_summary.json"):
        continue
    try:
        allr += json.load(open(f))
    except Exception:
        pass
seen = {}
for r in allr:
    seen[(r["scene"], r["target"], r["init"])] = r
allr = list(seen.values())
if not allr:
    print("no results in", d)
    sys.exit(0)


def sr(rows):
    return (sum(1 for r in rows if r["final_in"]) / len(rows)) if rows else float("nan")


home = [r for r in allr if r["target_in_prior_slot"]]
cond = [r for r in allr if not r["target_in_prior_slot"]]
n_in = sum(1 for r in allr if r["final_in"])
scenes = len(set(r["scene"] for r in allr))
print(f"n={len(allr)} scenes={scenes} | SR={sr(allr):.3f} ({n_in}/{len(allr)}) | "
      f"home_SR={sr(home):.3f} (n={len(home)}) | cond_SR={sr(cond):.3f} (n={len(cond)})")
