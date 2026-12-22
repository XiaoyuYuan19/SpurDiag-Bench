import json, glob
for d in ["results_gridfroz6000","results_gridlora6000","results_gridbase6000",
          "results_froz6000","results_lora6000","results_bkfroz6000","results_bklora6000"]:
    files=sorted(glob.glob(d+"/*.json"))
    if not files: continue
    recs=[]
    for f in files:
        try: recs+=json.load(open(f))
        except: pass
    n=len(recs)
    if not n: continue
    sr=sum(1 for r in recs if r.get("final_in"))/n
    slot=sum(1 for r in recs if r.get("target_in_prior_slot"))/n
    print(f"{d:26s} files={len(files):4d} n={n:5d}  final_in_SR={sr:.3f}  in_prior_slot={slot:.3f}")
