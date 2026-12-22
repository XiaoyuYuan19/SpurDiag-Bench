#!/bin/bash
#SBATCH --account=project_2015603
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --job-name=exp23ev
#SBATCH --output=run_23_eval.log
# exp23 eval: place-in-basket held-out-OOD. For each config (frozenact vs lora) x each kept
# checkpoint (2000/4000/final), serve config-aware (serve_ood.py) and roll out basket_ood.py
# over scenes; aggregate placement SR by regime (train=in-dist, hole=interpolation OOD).
# Submit chained: sbatch --dependency=afterok:<froz>:<lora> run_23_eval.sh
set -e
cd "$SLURM_SUBMIT_DIR"
source ../../env.sh
LIB="$OPENPI_ROOT/third_party/libero/libero/libero"
mkdir -p ~/.libero
printf 'benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s/../datasets\nassets: %s/assets\n' \
    "$LIB" "$LIB" "$LIB" "$LIB" "$LIB" > ~/.libero/config.yaml
export PYTHONPATH="$PYTHONPATH:$OPENPI_ROOT/third_party/libero"
export MUJOCO_GL=egl
SRV="$OPENPI_ROOT/.venv/bin/python"; CLI="$OPENPI_ROOT/examples/libero/.venv/bin/python"
SERVE="$SLURM_SUBMIT_DIR/../20_5_ood180/serve_ood.py"
EVAL="$SLURM_SUBMIT_DIR/basket_ood.py"
CKPTROOT="$OPENPI_ROOT/checkpoints"
SCENES="${SCENES:-0 1}"; NPER="${NPER:-2}"

serve_and_eval () {
    local cfg="$1" exp="$2" step="$3" port="$4"
    local ckpt="$CKPTROOT/$cfg/$exp/$step" tag="${exp}_${step}"
    echo "=== serve [$tag] $ckpt on :$port @ $(date +%T) ==="
    $SRV "$SERVE" --config "$cfg" --ckpt "$ckpt" --port "$port" &
    local pid=$!
    local up=0
    for i in $(seq 1 150); do
        $SRV -c "import socket,sys; s=socket.socket(); s.settimeout(1); sys.exit(0 if s.connect_ex(('127.0.0.1',$port))==0 else 1)" \
            && { echo "server up"; up=1; break; }
        sleep 5
    done
    [ "$up" = 1 ] || { echo "!! server for $tag never came up, skipping"; kill $pid 2>/dev/null || true; return 0; }
    for S in $SCENES; do
        echo "--- [$tag] scene $S @ $(date +%T) ---"
        $CLI "$EVAL" --scene_idx "$S" --port "$port" --n_per "$NPER" \
            --out "results_$tag" --viddir "videos_$tag" || echo "!! eval $tag scene $S failed"
    done
    kill $pid 2>/dev/null || true
    sleep 5
}

port=8410
for pair in "pi05_libero_basket_frozenact:basket_frozenact" "pi05_libero_basket_lora:basket_lora"; do
    cfg="${pair%%:*}"; exp="${pair##*:}"
    if [ -n "$ONLY_STEP" ]; then steps="$ONLY_STEP"; else
        steps=$(ls "$CKPTROOT/$cfg/$exp" 2>/dev/null | grep -E '^[0-9]+$' | sort -n); fi
    echo "=== [$exp] kept checkpoints: $(echo $steps | tr '\n' ' ') ==="
    for st in $steps; do
        serve_and_eval "$cfg" "$exp" "$st" "$port"
        port=$((port + 1))
    done
done
echo "=== EXP23 EVAL DONE @ $(date +%T); aggregate ==="
$CLI "$SLURM_SUBMIT_DIR/agg_23.py" || true
