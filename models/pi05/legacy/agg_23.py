"""Aggregate exp23 placement-eval results into a frozenact-vs-lora x step x regime SR table."""
import glob, json, pathlib, collections, re
import numpy as np

here = pathlib.Path(__file__).resolve().parent
rows = collections.defaultdict(list)   # (exp, step, regime) -> [final_in...]
for d in sorted(here.glob("results_*")):
    m = re.match(r"results_(.+)_(\d+)$", d.name)
    if not m:
        continue
    exp, step = m.group(1), int(m.group(2))
    for jf in d.glob("*.json"):
        for r in json.load(open(jf)):
            rows[(exp, step, r["regime"])].append(r["final_in"])

print(f"\n{'config':24}{'step':>7}{'regime':>8}{'placeSR':>9}{'n':>5}")
print("-" * 53)
for k in sorted(rows):
    v = rows[k]
    print(f"{k[0]:24}{k[1]:>7}{k[2]:>8}{np.mean(v):>9.3f}{len(v):>5}")

# frozenact vs lora gap inside the hole (interpolation OOD), per step
print("\n=== hole-regime (interpolation OOD) frozenact vs lora ===")
steps = sorted({k[1] for k in rows})
for st in steps:
    fz = rows.get(("basket_frozenact", st, "hole"))
    lo = rows.get(("basket_lora", st, "hole"))
    if fz and lo:
        print(f"  step {st:5}: frozenact {np.mean(fz):.3f}  lora {np.mean(lo):.3f}  "
              f"gap {np.mean(fz) - np.mean(lo):+.3f}")
