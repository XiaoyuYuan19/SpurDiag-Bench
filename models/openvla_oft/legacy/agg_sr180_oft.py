#!/usr/bin/env python3
import json, sys
from collections import Counter
from pathlib import Path
tag = sys.argv[1] if len(sys.argv) > 1 else "noproprio8000"
d = Path(__file__).resolve().parent / f"sr180_{tag}"
rows = []
files = sorted(d.glob("*.json"))
incomplete = []
for f in files:
    recs = json.load(open(f))
    if not isinstance(recs, list) or len(recs) != 6:
        incomplete.append((f.name, len(recs) if isinstance(recs, list) else None))
        continue
    rows += recs
n = len(rows)
s = sum(1 for r in rows if r["final_in"])
e = sum(1 for r in rows if r["ever_in"])
sc = len({r["scene"] for r in rows})
print(f"SR {tag}: {s/max(n,1):.4f}  ({s}/{n}, scenes={sc}/180)  ever_in={e}/{n}={e/max(n,1):.4f}")
print(f"json files={len(files)} incomplete={incomplete[:8]}")
c = Counter(r["target"] for r in rows if r["final_in"])
tot = Counter(r["target"] for r in rows)
for t in tot:
    print(f"  {t:22s} {c[t]}/{tot[t]}")
