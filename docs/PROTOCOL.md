# Evaluation protocol

This file states the protocol of the 180×6 evaluation. It is the same as Appendix A
("Task and data setup") and Appendix B ("Evaluation interface") of the paper. A
reproduction that deviates from any item below is not comparable to the paper's numbers.

## Scene

- Simulator: LIBERO (robosuite / MuJoCo), the `libero_object` scene with one basket.
- Six objects are always present: milk, bbq sauce, chocolate pudding, orange juice,
  butter, tomato sauce.
- Six slot centers on a fixed 2×3 grid (table frame, metres):
  `(-0.119, -0.239)`, `(0.050, -0.100)`, `(-0.149, 0.058)`,
  `(0.102, -0.198)`, `(0.148, 0.030)`, `(-0.199, -0.080)`.
  The first two are the positions in which official LIBERO-Object places its targets.
- The suite contains 180 distinct object-to-slot assignments out of the 720 permutations
  (`data/bddl/libero_position_binding_v6/`, one BDDL and one init file per layout).
  Each object appears in each slot between 21 and 40 times.

## Episodes

- Every layout is run once with each of the six instructions: 180 × 6 = 1080 episodes
  per model. The instruction stored in the BDDL file is **not** used.
- Instruction text: `Pick the {object} and place it in the basket`, where `{object}` is
  one of `milk`, `bbq sauce`, `chocolate pudding`, `orange juice`, `butter`,
  `tomato sauce`. Each model's own prompt formatting (for example the OpenVLA
  `In: What action should the robot take to ...` template) is applied by the model's
  official code, unchanged.
- Initial state: the first entry of the layout's init file.
- Horizon: 400 policy steps for all models, 800 for X-VLA (its official LIBERO client
  uses 800 and stops at the first success).
- The first 10 simulator steps are no-op actions, as in the official LIBERO evaluation
  scripts, so that objects settle.

## Success

An episode succeeds if the body center of the **instructed** object lies inside the
interior region of the basket at the **final** step (about 12.2 × 12.2 × 14.9 cm). This
is geometrically the same test as the LIBERO success predicate. Success is counted on
the final state, not on "ever in the basket".

## Model interface

- Each model runs through an adapter that follows its official LIBERO evaluation code.
  Observation preprocessing (including the 180° image rotation that the LIBERO
  evaluation scripts apply), action-chunk execution and action un-normalization are
  taken from that code without change.
- Un-normalization uses the LIBERO-Object statistics stored with the checkpoint
  (`libero_object_no_noops` for the OpenVLA family).
- OpenVLA-OFT and Spatial-Forcing run with the transformers fork required by the
  official OpenVLA-OFT code (bidirectional attention for parallel action decoding).
- X-VLA predicts absolute end-effector poses; its controller runs in absolute mode.
- Rendering: `MUJOCO_GL=egl`. Policy image resolution is each model's own.

## Reported metrics

- **SR**: fraction of the 1080 episodes that succeed.
- **Failure decomposition** (Appendix G): each failed episode is one of
  *wrong target* (a non-instructed object was grasped), *not grasped*, or
  *not placed* (the instructed object was grasped but is not in the basket at the end).
- **SR_sel**: success rate given that the grasped object is the instructed one.
- **D_var**: trajectory variation across the six instructions of one layout
  (Appendix F). Comparable only between checkpoints of the same model.

The scripted controller that collected the demonstrations succeeds on 993 of the 1080
episodes (91.9%) under this protocol; this is the practical ceiling of the task.

## Spatial OOD splits (Sec. 5.3)

`data/ood_scenes/` (interpolation, 36 scenes), `data/far_level_scenes/` (extrapolation,
162 scenes in three far levels) and `data/rot_scenes/`. Only the target moves; the five
other objects stay in the training region. The level definitions (reachability,
distance from the robot base, pixel visibility in both policy cameras) are in Appendix A.3.
