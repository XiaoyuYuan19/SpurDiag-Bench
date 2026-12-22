"""frozenact freezes action_model -> those params get no grad -> DDP raises
'unused parameters'. Pass find_unused_parameters=True via DistributedDataParallelKwargs."""
import ast

F = "/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/vla_jepa/starVLA/training/train_starvla.py"
s = open(F).read()
guard = "find_unused_parameters=True"
if guard in s:
    print("already patched")
else:
    s = s.replace(
        "from accelerate import Accelerator, DeepSpeedPlugin",
        "from accelerate import Accelerator, DeepSpeedPlugin, DistributedDataParallelKwargs",
        1,
    )
    old = "accelerator = Accelerator(mixed_precision='bf16')"
    new = ("accelerator = Accelerator(mixed_precision='bf16', "
           "kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])")
    assert old in s, "Accelerator anchor not found"
    s = s.replace(old, new, 1)
    open(F, "w").write(s)
    ast.parse(s)
    print("patched + parses OK")
