import sys, torch
VJ = "/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/vla_jepa"
sys.path.insert(0, VJ)
from omegaconf import OmegaConf
from starVLA.model.framework import build_framework

cfg = OmegaConf.load(VJ + "/scripts/config/vlajepa_ft_frozenact.yaml")
print("=== building framework (qwen3vl-2b + action_model + vjepa2) ... ===", flush=True)
model = build_framework(cfg)
model.eval()
print("[BUILD] OK. top-level submodules:", [n for n, _ in model.named_children()], flush=True)

ck = cfg.trainer.pretrained_checkpoint
print("=== loading pretrained:", ck, flush=True)
sd = torch.load(ck, map_location="cpu")
if isinstance(sd, dict) and "model" in sd and not any(k.startswith(("action_model", "qwen", "vj_")) for k in list(sd.keys())[:20]):
    state = sd["model"]
    print("[LOAD] unwrapped sd['model']")
else:
    state = sd
# strip a possible 'module.' prefix
if any(k.startswith("module.") for k in list(state.keys())[:5]):
    state = {k[len("module."):]: v for k, v in state.items()}
    print("[LOAD] stripped 'module.' prefix")
missing, unexpected = model.load_state_dict(state, strict=False)
print(f"[LOAD] missing={len(missing)} unexpected={len(unexpected)}")
print("  sample missing:", list(missing)[:6])
print("  sample unexpected:", list(unexpected)[:6])
# how much of action_model got loaded?
am_keys = [n for n, _ in model.action_model.named_parameters()]
am_missing = [m for m in missing if m.startswith("action_model.")]
print(f"[LOAD] action_model params: {len(am_keys)} total, {len(am_missing)} MISSING from ckpt")

# freeze action_model (frozenact arm)
for p in model.action_model.parameters():
    p.requires_grad = False
am_tot = sum(1 for _ in model.action_model.parameters())
am_tr = sum(p.requires_grad for p in model.action_model.parameters())
other_tr = sum(p.requires_grad for n, p in model.named_parameters() if not n.startswith("action_model."))
print(f"[FREEZE] action_model trainable {am_tr}/{am_tot} | non-action trainable tensors {other_tr}")
assert am_tr == 0, "action_model NOT fully frozen!"
print("SMOKE OK: build + load + freeze(action_model) all pass")
