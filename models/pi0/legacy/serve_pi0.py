"""GH200 wrapper: set XLA flags, then run official serve_policy.py as __main__.

Does not wrap SwapPolicy. Does not edit backbone/openpi.
"""
import os
import runpy
import sys

# Replace, do not append: `--xla_gpu_enable_command_buffer=` with an empty
# value will swallow the next token if we concatenate another flag after it.
os.environ["XLA_FLAGS"] = (
    "--xla_gpu_enable_triton_gemm=false --xla_gpu_enable_command_buffer="
)
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

root = os.environ.get("OPENPI_ROOT")
if not root:
    raise SystemExit("OPENPI_ROOT not set; source env.sh")
script = os.path.join(root, "scripts", "serve_policy.py")
sys.argv[0] = script
runpy.run_path(script, run_name="__main__")
