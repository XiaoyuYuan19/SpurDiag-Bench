# exp22.1 — place-in-basket oracle demos (FINAL, user-approved 2026-07-26)

Fixed successor of exp22 (`experiments/22_basket_place/`). exp22's first mass run (506 eps / 423
demos, 84%) was scrapped after video review found two defects; exp22.1 fixes both and is the
approved collector. **Demos → `data/demos_basket_v1`. Videos → `videos/`.**

## What exp22.1 fixed (vs exp22)
1. **Short-object grasp did not hold** (butter 54% / chocolate 70%): phase logs showed the object
   stayed on the table (objz flat) while the eef lifted empty. Fix: GRASP hold 8→14; LIFT raises
   **straight up with eef-xy locked** at the grasp point (proven-stable pick) instead of the
   lateral `_wp_for_object` that sheared a marginal grip. → butter ~54%→~78%.
2. **Gripper rammed the basket at placement** (user watched it). Root cause: LOWER aimed the eef at
   the deep floor (`place_z≈0.05`), so the P-controller (KP=14) **blew past** the rim guard —
   released at eef≈0.107 (fingertips ≈0.096, **5 cm below the rim 0.145**). Fix below.
3. **Arm swept laterally through the neighbour objects** (they act as obstacles): APPROACH went
   diagonally down to ≈0.115, below the tallest object (milk top 0.155). Fix: **APPROACH_Z=0.24**
   (above everything; home eef is ~0.26), move over the target high, then descend vertically.

## The placement rule (the crux — "object in the basket, gripper NOT in the basket")
The gripper must stay **above the basket rim** (wall-top **z≈0.145**). You cannot lower the object
to the floor without the gripper following it below the rim, so instead we **drop it in from just
above the rim**: LOWER drives the eef down only to **`PLACE_EEF_Z = 0.155`** (fingertips ≈0.144,
at the rim) and — because the waypoint *targets* PLACE_EEF_Z rather than the floor — the controller
**settles there with no overshoot**. The object dangles below the fingertips (its lower half already
inside the opening), the gripper opens, and it **drops in**. `done` fires after it settles.
User reviewed 0.155 across all objects (incl. orange juice / milk) — nothing breaks; approved.

Everything else is inherited from the verified exp13B/exp22 controller (success predicate = pure
geometric containment; live basket box every step; per-object grasp/lift heights; grasp gate).
See `experiments/22_basket_place/README.md` §1/§5 for the predicate and measured geometry.

## Key constants (`collect_basket.py`)
`APPROACH_Z=0.24` · grasp at `z0+0.15*h`, GRASP hold 14 · `WALL_CLEAR=0.163` (lift/align altitude)
· **`PLACE_EEF_Z=0.155`** (rim-safe placement) · `KP=14` · `HOLE_C=(-0.03,-0.09) R=0.05`.

## Pipeline
1. **Collect** (DONE/running): `sbatch --export=ALL,SHARD=k,EPISODES=n[,ONLY=but,cho] --output=logs/run_s{k}.log run_basket.sh`
   — 50 shards × 14, all objects, `--account=project_2015603` (2019711 has no GPU quota; ~40 GPUs
   concurrent, extra queue as `AssocGrpGRES` = normal). `--save-video` writes one mp4/episode.
2. **Review**: `make_montage.py --shards a,b,c --out videos/montage.mp4` (grid; user views on Roihu,
   do NOT scp to local / SendUserFile).
3. **Convert** (one collection → 3 splits, convert-time filter on target start-xy vs the hole):
   `python convert_basket22.py --mode full|holeout|inhole` (server venv) →
   `local/spurdiag_oracledemos_basket[_holeout|_inhole]`.
4. **Train** `pi05_libero_basket_frozenact` + `_lora` (1000 steps; `patch_basket_configs.py`;
   ⚠ exp15: verify the action expert is ACTUALLY frozen).
5. **Eval** with the place-in-basket `done` judge; interpolation = teleport target into the hole
   (adapt `experiments/19_3_eval/hole_ood.py` to the place-done predicate).

## Files
`collect_basket.py` (approved controller) · `run_basket.sh` (2015603, ONLY-filter for smokes) ·
`make_montage.py` · `convert_basket22.py` · `tally.py` · `probe_geom.py` · `patch_basket_configs.py`.
