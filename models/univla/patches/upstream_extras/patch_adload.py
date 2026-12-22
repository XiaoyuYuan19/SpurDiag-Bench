"""Add pretrained action_decoder loading to finetune_libero.py (SpurDiag repair).
Without this, ActionDecoder starts RANDOM and freezing it is meaningless.
Loads vla_path/action_decoder.pt into wrapped_model.action_decoder.net right after
Wrapped_Model creation (before DDP wrap; requires_grad already set in __init__)."""
import ast
import os

ROOT = "/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/univla"
FT = os.path.join(ROOT, "vla-scripts/finetune_libero.py")

s = open(FT).read()
guard = "[INIT] loaded pretrained action_decoder"
anchor = "    wrapped_model = Wrapped_Model(vla = vla, freeze_vla = cfg.freeze_vla, window_size=cfg.window_size, freeze_action_decoder = cfg.freeze_action_decoder).to(device_id)\n"
addition = anchor + (
    "\n"
    "    # SpurDiag: init the action head from the pretrained checkpoint (repair from an\n"
    "    # already-finetuned VLA). Otherwise ActionDecoder is RANDOM and freezing it is meaningless.\n"
    "    _adp = os.path.join(cfg.vla_path, 'action_decoder.pt')\n"
    "    if os.path.exists(_adp):\n"
    "        wrapped_model.action_decoder.net.load_state_dict(torch.load(_adp, map_location='cpu'))\n"
    "        print('[INIT] loaded pretrained action_decoder head from ' + _adp)\n"
    "    else:\n"
    "        print('[INIT] WARNING no pretrained action_decoder at ' + _adp + ' -> fresh random init')\n"
)

if guard in s:
    print("already patched")
else:
    assert anchor in s, "anchor not found"
    s = s.replace(anchor, addition, 1)
    open(FT, "w").write(s)
    ast.parse(s)
    print("patched + parses OK")
