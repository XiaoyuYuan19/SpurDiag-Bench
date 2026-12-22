"""exp64 task-list generator. One line = one worker = "TAG idx idx ..." (official episode indices, see
official_tasks.py). Full: every tag x 180 episodes in chunks of --chunk (default 15 -> 12 lines per model).
Smoke: --eps "0 30" -> one line per tag with just those episodes.
Usage: python3 make_tasks.py [--tags T1,T2] [--chunk 15] [--eps "0 30"] > tasks.txt"""
import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arms64 import TAGS, ARMS
from official_tasks import N_EP

ap = argparse.ArgumentParser()
ap.add_argument("--tags", default=",".join(TAGS))
ap.add_argument("--chunk", type=int, default=15)
ap.add_argument("--eps", default="")
a = ap.parse_args()
for t in a.tags.split(","):
    assert t in ARMS, t   # ARMS includes the arms64_ext_*.py tags (#62 b)
    if a.eps:
        print(t, a.eps)
    else:
        for i in range(0, N_EP, a.chunk):
            print(t, " ".join(str(s) for s in range(i, min(i + a.chunk, N_EP))))
