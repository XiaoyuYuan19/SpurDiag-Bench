"""Aggregate 180x6 result directories and print plain SR. Protocol: see PROTOCOL.md.

usage: python3 common/sr180_agg.py <dir> [<dir> ...]
"""
import json, glob, os, sys


def agg(d):
    rows = [r for f in sorted(glob.glob(os.path.join(d, "*.json"))) for r in json.load(open(f))]
    n = len(rows)
    if n == 0:
        return None
    fin = sum(bool(r["final_in"]) for r in rows)
    eve = sum(bool(r["ever_in"]) for r in rows)
    scenes = len({r["scene"] for r in rows})
    return dict(dir=d, n=n, scenes=scenes, final_in=fin, ever_in=eve,
                SR=fin / n, SR_ever=eve / n)


if __name__ == "__main__":
    for d in sys.argv[1:]:
        a = agg(d)
        if a is None:
            print(f"{d}: empty")
            continue
        print("{dir}\n  scenes={scenes}/180  n={n}/1080  "
              "SR(final_in)={sr:.1f}%  ({final_in}/{n})  ever_in={sre:.1f}%".format(
                  sr=100 * a["SR"], sre=100 * a["SR_ever"], **a))
