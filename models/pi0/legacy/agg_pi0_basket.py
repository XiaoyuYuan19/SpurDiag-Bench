"""Aggregate pi0 basket eval dirs: placement SR over 6 scenes x 6 targets x 2 inits.

usage: python agg_pi0_basket.py <dir1> [<dir2> ...]
"""
import glob
import json
import math
import pathlib
import sys

PB6 = ["milk_1", "bbq_sauce_1", "chocolate_pudding_1", "orange_juice_1", "butter_1", "tomato_sauce_1"]
SHORT = {"milk_1": "mil", "bbq_sauce_1": "bbq", "chocolate_pudding_1": "cho",
         "tomato_sauce_1": "tom", "orange_juice_1": "ora", "butter_1": "but"}
EXPECT_N = 36


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def rate(rows):
    k, n = sum(r["final_in"] for r in rows), len(rows)
    lo, hi = wilson(k, n)
    return k, n, (k / n if n else float("nan")), lo, hi


def report(d):
    rows, scenes = [], []
    for f in sorted(glob.glob(str(pathlib.Path(d) / "*.json"))):
        rows += json.load(open(f))
        scenes.append(pathlib.Path(f).stem)
    name = pathlib.Path(d).name
    if not rows:
        print(f"\n===== {name}  [EMPTY] =====")
        return None
    k, n, sr, lo, hi = rate(rows)
    ever = sum(r["ever_in"] for r in rows)
    status = "COMPLETE" if n == EXPECT_N else f"PARTIAL {n}/{EXPECT_N}"
    print(f"\n===== {name}  [{status}] =====")
    print(f"  SR  {sr:.3f}  ({k}/{n})   95% CI [{lo:.3f},{hi:.3f}]   ever_in {ever / n:.3f}")
    print("  per asked object: " + "  ".join(
        f"{SHORT[o]} {rate([r for r in rows if r['target'] == o])[2]:.2f}"
        for o in PB6 if any(r["target"] == o for r in rows)))
    print("  per scene:        " + "  ".join(
        f"{s.split('_')[0]} {rate([r for r in rows if r['scene'] == s])[2]:.2f}" for s in scenes))
    return dict(tag=name, SR=sr, k=k, n=n, lo=lo, hi=hi)


if __name__ == "__main__":
    out = [o for o in (report(d) for d in sys.argv[1:]) if o]
    if len(out) > 1:
        print("\n===== SUMMARY =====")
        print(f"{'tag':34s} {'N':>4s} {'SR':>7s}  95% CI")
        for o in out:
            print(f"{o['tag']:34s} {o['n']:4d} {o['SR']:7.3f}  [{o['lo']:.3f},{o['hi']:.3f}]  ({o['k']}/{o['n']})")
