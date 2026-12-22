import json, glob, os
EXP = os.path.dirname(os.path.abspath(__file__))
for nm, d in [("BASE", "results_base_s15"), ("10K ", "results_10k_s15")]:
    rows = []
    for f in sorted(glob.glob(os.path.join(EXP, d, "*.json"))):
        rows += json.load(open(f))
    if not rows:
        print(nm, ": no data yet"); continue
    n = len(rows)
    s = sum(1 for r in rows if r["final_in"])
    scenes = sorted(set(r["scene"] for r in rows))
    # extra breakdown for my own read (target in its prior slot vs not)
    off = [r for r in rows if not r.get("target_in_prior_slot")]
    on = [r for r in rows if r.get("target_in_prior_slot")]
    so = sum(1 for r in off if r["final_in"]); no_ = len(off)
    sh = sum(1 for r in on if r["final_in"]); nh = len(on)
    print(f"{nm}: SR {s/n:.3f} ({s}/{n})  | scenes={len(scenes)}  "
          f"| off-home {so}/{no_}={so/max(no_,1):.3f}  on-home {sh}/{nh}={sh/max(nh,1):.3f}")
