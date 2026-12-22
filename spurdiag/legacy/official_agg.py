"""Aggregate official LIBERO-Object shard results. Protocol: see PROTOCOL.md.

usage: python3 common/official_agg.py results/<model>/official_<tag> [...]
"""
import glob, json, os, sys


def agg(d):
    rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "task_*.json")))]
    if not rows:
        return None
    n = sum(r["n_episodes"] for r in rows)
    k = sum(r["n_success"] for r in rows)
    return dict(dir=d, tasks=len(rows), n=n, k=k, SR=k / n, rows=rows)


if __name__ == "__main__":
    for d in sys.argv[1:]:
        a = agg(d)
        if a is None:
            print(f"{d}: empty")
            continue
        print(f"{d}\n  tasks={a['tasks']}/10  n={a['n']}  SR={100 * a['SR']:.1f}%  ({a['k']}/{a['n']})")
        for r in a["rows"]:
            print(f"    task {r['task_id']:>2}  {r['n_success']:>3}/{r['n_episodes']:<3}"
                  f"  {100 * r['SR']:5.1f}%  {r['task_name']}")
