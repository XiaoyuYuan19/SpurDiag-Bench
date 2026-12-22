"""Add a --freeze_action flag to X-VLA train.py for the frzact variant.
frzact = freeze ONLY the action head (action_encoder + action_decoder); train
vlm + transformer_core + soft_prompts. Matches UniVLA/JEPA convention (freeze the
action head, keep the V-L backbone trainable). Default False => oracle recipe
byte-identical. Idempotent-guarded by unique anchors."""
p = "/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/xvla/train.py"
s = open(p).read()

if "--freeze_action" in s:
    print("already patched; no change")
    raise SystemExit(0)

# 1) argparse flag right after --seed
a1 = "    parser.add_argument(\"--seed\", type=int, default=0)\n"
assert s.count(a1) == 1, f"seed anchor count={s.count(a1)}"
add1 = a1 + ("    parser.add_argument(\"--freeze_action\", action=\"store_true\", default=False,\n"
             "                        help=\"frzact: freeze ONLY the action head (action_encoder+decoder); train vlm+transformer_core+soft_prompts\")\n")
s = s.replace(a1, add1)

# 2) freeze override at the end of update_group_lrs
a2 = ("    else:\n"
      "        for name, base_lr in base.items():\n"
      "            new_lr = schedule(step, base_lr) if args.use_cosine_decay else base_lr\n"
      "            set_group_lr(optim, name, new_lr)\n")
assert s.count(a2) == 1, f"else anchor count={s.count(a2)}"
add2 = a2 + ("    if getattr(args, \"freeze_action\", False):          # frzact: freeze ONLY the action head\n"
             "        set_group_lr(optim, \"action_heads\", 0.0)     # train vlm + transformer_core + soft_prompts\n")
s = s.replace(a2, add2)

open(p, "w").write(s)
print("patched train.py: +--freeze_action (freezes action_heads ONLY)")
