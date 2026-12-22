"""Drop DeepSpeedPlugin from train_starvla.py: no nvcc on aarch64 so deepspeed's
import-time CUDA check raises. The training loop only uses standard accelerate
(accelerator.backward / optimizer.zero_grad), so a plain Accelerator(bf16) is safe."""
import ast

F = "/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/vla_jepa/starVLA/training/train_starvla.py"
s = open(F).read()
guard = "SpurDiag: no deepspeed"
old = "deepspeed_plugin = DeepSpeedPlugin()\naccelerator = Accelerator(\n    deepspeed_plugin=deepspeed_plugin,\n)"
new = "# SpurDiag: no deepspeed (no nvcc on aarch64); plain Accelerator, bf16\naccelerator = Accelerator(mixed_precision='bf16')"
if guard in s:
    print("already patched")
else:
    assert old in s, "anchor block not found"
    s = s.replace(old, new, 1)
    open(F, "w").write(s)
    ast.parse(s)
    print("patched + parses OK")
