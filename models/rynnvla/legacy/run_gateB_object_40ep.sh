#!/bin/bash
# Gate B: official nopretokenize Object 40ep from starting_point.
# Machine wrap only vs official exps_nopretokenize/libero_object_his_2_third_view_wrist_w_state_5_256_abiw.sh:
#   4 GPU × batch 8 × accum 2 = eff 64 (official 8 GPU × 8 × 1)
#   yaml raw_data_dir → our 256 no-op hdf5 (official yaml still points at t_512 placeholder)
#   --with_state --with_wrist: official sh omits them (store_true default False) but yaml/eval
#     are his_2_third_view_wrist_w_state; dataset class defaults True; Gate A 10/10 used that his.
#   --ckpt_max_keep 3: disk wrap (official 0 = keep all ~14G×40)
#   output under exp39/runs (not clone outputs/)
# Does not touch DreamVLA 957843/844, pi0 LoRA 960196/197, exp37/38.
#
# Compute: 4×GH200, 36h cap = 28800 BU max. auto_resume if wall-clock cuts.
#SBATCH --job-name=rynn-gB40
#SBATCH --account=project_2015603
#SBATCH --partition=gpumedium
#SBATCH --ntasks=1
#SBATCH --gres=gpu:gh200:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=240G
#SBATCH --time=1-12:00:00
#SBATCH --output=/scratch/project_2019711/xyuan/SpurDiag-Bench/experiments/39_rynnvla_official_basket/logs/gateB40_%j.log
set -euo pipefail
ROOT=/scratch/project_2019711/xyuan/SpurDiag-Bench
E=$ROOT/experiments/39_rynnvla_official_basket
RV=$ROOT/backbone/rynnvla
LIBERO=$ROOT/backbone/openpi/third_party/libero
PY=$RV/.venv/bin/python
INIT=$RV/rynnvla-002/ckpts/starting_point
TOK=$RV/rynnvla-002/ckpts/models--Alpha-VLLM--Lumina-mGPT-7B-768/snapshots/9624463a82ea5ce814af9b561dcd08a31082c3af
VQGAN=$RV/rynnvla-002/ckpts/chameleon/tokenizer/vqgan.ckpt
YAML=$E/configs/his_2_third_view_wrist_w_state_5_256_nopretokenize.yaml
DATA=$ROOT/datasets/rynnvla/libero_object_no_noops_t_256
OUT=$E/runs/gateB_object_40ep
MASTER_PORT=${MASTER_PORT:-29571}

mkdir -p "$E/logs" "$OUT"
arch=$(uname -m)
if [ "$arch" != "aarch64" ]; then
  echo "REFUSE: arch=$arch (need aarch64 GPU node)"
  exit 2
fi
test -x "$PY" || { echo "REFUSE: missing $PY"; exit 2; }
test -f "$INIT/model.safetensors.index.json" || { echo "REFUSE: missing starting_point $INIT"; exit 2; }
test -f "$TOK/tokenizer.json" || { echo "REFUSE: missing tokenizer $TOK"; exit 2; }
test -f "$VQGAN" || { echo "REFUSE: missing vqgan $VQGAN"; exit 2; }
test -f "$YAML" || { echo "REFUSE: missing $YAML"; exit 2; }
nh5=$(ls "$DATA"/*_demo.hdf5 2>/dev/null | wc -l)
if [ "$nh5" -ne 10 ]; then
  echo "REFUSE: expected 10 hdf5 in $DATA, got $nh5"
  exit 2
fi
ngpu=$(nvidia-smi -L | wc -l)
if [ "$ngpu" -lt 4 ]; then
  echo "REFUSE: need 4 GPU, got $ngpu"
  exit 2
fi

export RYNNVLA_ROOT="$RV"
export PYTHONPATH="$RV:$RV/rynnvla-002:$LIBERO${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME=/scratch/project_2019711/xyuan/hf_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export TF_CPP_MIN_LOG_LEVEL=2
export OMP_NUM_THREADS=4
export NCCL_ASYNC_ERROR_HANDLING=1
# xllmx dist.py: if RANK unset it takes SLURM_PROCID and hardcodes MASTER_PORT=8966.
# torchrun sets RANK/WORLD_SIZE/LOCAL_RANK; drop SLURM_PROCID so that branch is never used.
unset SLURM_PROCID || true

# CWD = exps_nopretokenize so official relative ../ckpts/chameleon/tokenizer resolves.
cd "$RV/rynnvla-002/exps_nopretokenize"

echo "host=$(hostname) ngpu=$ngpu init=$INIT data=$DATA out=$OUT"
nvidia-smi -L
echo "effective_batch_target=64 (4 * batch 8 * accum 2)"

"$PY" -m torch.distributed.run --standalone --nproc_per_node=4 --master_port="$MASTER_PORT" \
  "$RV/rynnvla-002/pretrain_solver_awm_w_ck_action_head.py" \
    --disable_length_clustering \
    --train_only True \
    --preprocess false \
    --with_action \
    --with_world_model \
    --with_state \
    --with_wrist \
    --resolution 256 \
    --init_from "$INIT" \
    --tokenizer_path "$TOK" \
    --ablation 0 \
    --model_size 7B \
    --batch_size 8 \
    --accum_iter 2 \
    --epochs 40 \
    --warmup_epochs 0.01 \
    --lr 5e-6 \
    --min_lr 5e-6 \
    --wd 0.1 \
    --clip_grad 4 \
    --action_dim 7 \
    --time_horizon 5 \
    --data_config_train "$YAML" \
    --data_config_val_ind "$YAML" \
    --data_config_val_ood "$YAML" \
    --num_workers 16 \
    --output_dir "$OUT" \
    --checkpointing \
    --max_seq_len 4096 \
    --unmask_image_logits \
    --dropout 0.05 \
    --z_loss_weight 1e-5 \
    --ckpt_max_keep 3 \
  2>&1 | tee -a "$OUT/output.log"

echo GATEB_OBJECT_40EP_DONE
