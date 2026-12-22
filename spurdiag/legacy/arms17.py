"""exp51: registry of the 17 arms. Each weight is the same source as the SR in Table 3 (logs checked 2026-09-26).
usage: python3 arms17.py <tag>  -> print shell variables;  python3 arms17.py --list -> list all tags"""
import os
import sys
SB = os.environ["SPURDIAG_ROOT"]
E = f"{SB}/experiments"
UV = f"{E}/33_univla_official_basket/runs/univla-libero-object+spurdiag_basket_no_noops+b16+lr-0.00035+lora-r32+dropout-0.0--basket_%s--image_aug=w-LowLevelDecoder-ws-12"
MV = f"{E}/34_memvla_official_basket/basket_runs/prism-dinosiglip-224px+oxe+diffusion+n1+b32+x42--basket_oracle--image_aug/checkpoints"

# tag: (model, arm, dict of worker env)
ARMS = {
 "OpenVLA_base":     ("OpenVLA", "base", dict(CKPT=f"{SB}/backbone/openvla/openvla-7b-finetuned-libero-object")),
 "OpenVLA_oracle":   ("OpenVLA", "oracle", dict(CKPT=f"{SB}/backbone/openvla/basket_runs/openvla-7b-finetuned-libero-object+spurdiag_basket_no_noops+b32+lr-0.0005+lora-r32+dropout-0.0--image_aug--20000_chkpt")),
 "UniVLA_base":      ("UniVLA", "base", dict(CKPT=f"{SB}/backbone/univla/checkpoints/univla-7b-224-sft-libero/univla-libero-object",
                                             AD=f"{SB}/backbone/univla/checkpoints/univla-7b-224-sft-libero/univla-libero-object/action_decoder.pt")),
 "UniVLA_frzact":    ("UniVLA", "frzact", dict(CKPT=(UV % "frzact") + "--30000_chkpt", AD=(UV % "frzact") + "/action_decoder-30000.pt")),
 "UniVLA_oracle":    ("UniVLA", "oracle", dict(CKPT=(UV % "oracle") + "--30000_chkpt", AD=(UV % "oracle") + "/action_decoder-30000.pt")),
 "XVLA_base":        ("X-VLA", "base", dict(CKPT="2toINF/X-VLA-Libero")),
 "XVLA_frzact":      ("X-VLA", "frzact", dict(CKPT=f"{E}/36_xvla_official_basket/run_basket_frzact_full/ckpt-20000")),
 "XVLA_oracle":      ("X-VLA", "oracle", dict(CKPT=f"{E}/36_xvla_official_basket/run_basket_oracle_full/ckpt-20000")),
 "VLAJEPA_base":     ("VLA-JEPA", "base", dict(CKPT=f"{E}/25_vlajepa/base_patched/checkpoints/VLA-JEPA-LIBERO.pt", GRIP_MODE="flip")),
 "VLAJEPA_frzact":   ("VLA-JEPA", "frzact", dict(CKPT=f"{E}/30_official_basket/basket_frzact/checkpoints/steps_22000_pytorch_model.pt", GRIP_MODE="norm")),
 "VLAJEPA_oracle":   ("VLA-JEPA", "oracle", dict(CKPT=f"{E}/30_official_basket/basket_oracle/checkpoints/steps_22000_pytorch_model.pt", GRIP_MODE="norm")),
 "MemoryVLA_base":   ("MemoryVLA", "base", dict(CKPT=f"{SB}/backbone/memvla/pretrained/memvla-libero-object/checkpoints/memvla-libero-object.pt", UNNORM="libero_object_no_noops")),
 "MemoryVLA_frzact": ("MemoryVLA", "frzact", dict(CKPT=f"{MV}/step-014000-epoch-11-loss=0.0059.pt", UNNORM="spurdiag_basket_no_noops")),
 "MemoryVLA_oracle": ("MemoryVLA", "oracle", dict(CKPT=f"{MV}/step-014000-epoch-11-loss=0.0023.pt", UNNORM="spurdiag_basket_no_noops")),
 "pi0_base":         ("pi0", "base", dict(CKPT=f"{SB}/backbone/openpi_cache/openpi-assets/checkpoints/pi0_libero", CONFIG="pi0_libero")),
 "pi0_frzact":       ("pi0", "frzact", dict(CKPT=f"{SB}/backbone/openpi/checkpoints/pi0_libero_basket_frozenact/basket_frzact_nodelta/50000", CONFIG="pi0_libero_basket_nodelta")),
 "pi0_oracle":       ("pi0", "oracle", dict(CKPT=f"{SB}/backbone/openpi/checkpoints/pi0_libero/basket_oracle_nodelta/50000", CONFIG="pi0_libero_basket_nodelta")),
}

if __name__ == "__main__":
    if sys.argv[1] == "--list":
        print(" ".join(ARMS)); sys.exit()
    model, arm, env = ARMS[sys.argv[1]]
    print(f"MODEL='{model}'; ARM='{arm}'")
    for k, v in env.items():
        print(f"{k}='{v}'")
