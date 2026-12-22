"""#72 LUMI track: MemoryVLA basket retrain (frozen-head / unfrozen-head arms) to the full 20k, single run.
Thin wrapper around MemoryVLA's own train.py (runpy, same CLI), so the exp34 recipe runs unchanged:
  - FREEZE_ACTION=1 reproduces Roihu's exp34 train.py patch (lines 202-209 there: after
    vla.freeze_backbones(stage), action_model.requires_grad_(False)). LUMI's train.py lacks that patch; this
    wrapper applies it at the same point (post-freeze_backbones), so the trainable set is identical.
    Unset = unfrozen-head arm (official stage logic only).
  - LUMI-only load-path shims, copied verbatim from 57_actionhead_only/memvla_e2_train.py (numerics unchanged):
    E2_LLAMA_LOCAL (Llama-2 config from the local mirror; weights come from the MemoryVLA ckpt; the model is
    built with _from_config -> default attention, i.e. no flash-attn, as on Roihu where llama2.py sets
    use_flash_attention_2=False), E2_REGISTER_DSET (basket TFDS = libero_object_no_noops config; on Roihu the
    exp34 registry entry is textually identical, checked 11-11), E2_ROCM_BF16, E2_LOAD_SLOTS.
No E2 freeze, no E2-RESUME state machinery."""
import os
import runpy
import sys
MEMVLA = os.environ.get("MEMVLA_ROOT", os.getcwd())
sys.path.insert(0, MEMVLA)
import torch  # noqa: E402
from vla import memory_vla as _mv  # noqa: E402
RANK = int(os.environ.get("RANK", "0"))

if os.environ.get("FREEZE_ACTION") == "1":
    _orig_freeze = _mv.MemoryVLA.freeze_backbones

    def _freeze_action(self, stage):
        _orig_freeze(self, stage)
        _n = 0
        for _p in self.action_model.parameters():
            _p.requires_grad_(False); _n += _p.numel()
        if RANK == 0:
            print(f"[SpurDiag frozen-action] Froze action_model (DiT-L): {_n/1e6:.1f}M params frozen", flush=True)
    _mv.MemoryVLA.freeze_backbones = _freeze_action

# ---------------- LUMI-only shims ----------------
if os.environ.get("E2_LLAMA_LOCAL"):
    from transformers import AutoConfig, LlamaForCausalLM
    from prismatic.models.backbones.llm import llama2 as _l2

    class _LlamaFromConfig(LlamaForCausalLM):
        @classmethod
        def from_pretrained(cls, path, **kw):
            return LlamaForCausalLM._from_config(AutoConfig.from_pretrained(path))

    _l2.LLAMA2_MODELS["llama2-7b-pure"]["hf_hub_path"] = os.environ["E2_LLAMA_LOCAL"]
    _l2.LLAMA2_MODELS["llama2-7b-pure"]["llm_cls"] = _LlamaFromConfig

if os.environ.get("E2_REGISTER_DSET"):
    from vla.datasets.rlds.oxe import configs as _c, mixtures as _m, transforms as _t
    d = os.environ["E2_REGISTER_DSET"]
    if d not in _c.OXE_DATASET_CONFIGS:
        _c.OXE_DATASET_CONFIGS[d] = _c.OXE_DATASET_CONFIGS["libero_object_no_noops"]
        _t.OXE_STANDARDIZATION_TRANSFORMS[d] = _t.OXE_STANDARDIZATION_TRANSFORMS["libero_object_no_noops"]
        _m.OXE_NAMED_MIXTURES[d] = [(d, 1.0)]
        if RANK == 0:
            print(f"[E2] registered dataset {d} = libero_object_no_noops config", flush=True)

if os.environ.get("E2_ROCM_BF16") == "1":
    # prismatic's check_bloat16_supported() requires torch.version.cuda (None on ROCm) -> BF16 mixed precision
    # would be refused on MI250X although the GPU supports it; keep the recipe's BF16 autocast/FSDP mixed precision.
    from training.strategies import base_strategy as _bs
    _bs.check_bloat16_supported = lambda: torch.cuda.is_bf16_supported()

if os.environ.get("E2_LOAD_SLOTS"):
    import fcntl
    _orig_fp = _mv.MemoryVLA.from_pretrained.__func__
    _slots = int(os.environ["E2_LOAD_SLOTS"])

    def _fp(cls, *a, **k):
        lk = open(os.path.join(os.environ.get("E2_LOCK_DIR", "/tmp"),
                               f"e2_load_slot{int(os.environ.get('LOCAL_RANK', '0')) % _slots}"), "w")
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            return _orig_fp(cls, *a, **k)
        finally:
            import gc
            gc.collect()
            lk.close()

    _mv.MemoryVLA.from_pretrained = classmethod(_fp)


sys.argv = [os.path.join(MEMVLA, "train.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
