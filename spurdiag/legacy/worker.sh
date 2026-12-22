#!/bin/bash
# exp51 worker: one server + one client, runs SCENES sequentially. Environment identical to each model's original run_dvar_*.sh; only the output dir changes and POSLOG_DIR is set.
# env: TAG SCENES PORT   output: $R/$TAG/{r/*.json, r_action_files/, pos/*.npz}
set -u
SB=${SPURDIAG_ROOT}; E=$SB/experiments; D=$E/51_rerun180
R=${RUNROOT:-$D/out}
eval "$(python3 $D/arms17.py $TAG)"
O=$R/$TAG; mkdir -p $O/r $O/r_action_files $O/pos $O/logs
export POSLOG_DIR=$O/pos
# skip finished scenes (both the position npz and the action file exist)
BD=$SB/data/bddl/libero_position_binding_v6
TODO=""
for s in $SCENES; do
  n=$(ls $BD/*.bddl | sort | sed -n "$((s+1))p" | xargs basename | sed "s/.bddl$//")
  [ -f $O/pos/$n.npz ] && [ -f $O/r_action_files/$n/$n.npy ] || TODO="$TODO $s"
done
TODO=$(echo $TODO)
[ -z "$TODO" ] && { echo "[$TAG] nothing to do"; exit 0; }
echo "[$TAG] port=$PORT scenes=$TODO host=$(hostname) @ $(date +%T)"
LIBERO=$SB/backbone/openpi/third_party/libero
LIB="$LIBERO/libero/libero"; mkdir -p ~/.libero
[ -f ~/.libero/config.yaml ] || printf "benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s/../datasets\nassets: %s/assets\n" "$LIB" "$LIB" "$LIB" "$LIB" "$LIB" > ~/.libero/config.yaml
export HF_HOME=${HF_HOME} HF_HUB_OFFLINE=1
export MUJOCO_GL=egl TF_CPP_MIN_LOG_LEVEL=2 TOKENIZERS_PARALLELISM=false MKL_INTERFACE_LAYER=GNU OMP_NUM_THREADS=2
SRV=""
trap '[ -n "$SRV" ] && kill $SRV 2>/dev/null' EXIT
waitport() {  # $1 = check command
  for i in $(seq 1 240); do eval "$1" && return 0; [ -n "$SRV" ] && ! kill -0 $SRV 2>/dev/null && { echo "SERVER_DIED"; return 1; }; sleep 5; done; return 1; }

case "$MODEL" in
OpenVLA)
  OV=$SB/backbone/openvla
  export PYTHONPATH="$OV:$OV/_deps:$LIBERO:${PYTHONPATH:-}"
  cd $OV
  $SB/backbone/univla/.venv/bin/python $E/35_openvla_official_basket/basket_grid_openvla_traj.py --ckpt "$CKPT" \
    --scenes "$TODO" --out $O --act_tag r --actdir $O ;;
UniVLA)
  source $SB/env.sh; export MUJOCO_GL=egl HF_HUB_OFFLINE=1
  REPO=$SB/backbone/univla
  export PYTHONPATH="$REPO:$OPENPI_ROOT/third_party/libero:${PYTHONPATH:-}" UNIVLA_ATTN=sdpa
  cd $E/24_univla
  $REPO/.venv/bin/python $E/24_univla/basket_grid_univla_traj.py --ckpt "$CKPT" --ad_path "$AD" \
    --scenes "$TODO" --n_init 1 --out $O/r --save_video 0 --save_actions 1 --act_tag r --actdir $O ;;
X-VLA)
  XV=$SB/backbone/xvla
  export PYTHONPATH="$XV:$LIBERO:${PYTHONPATH:-}" MUJOCO_EGL_DEVICE_ID=0
  cd $XV
  $XV/.venv/bin/python -m deploy --model_path "$CKPT" --port $PORT --host 127.0.0.1 --disable_slurm --output_dir $O/logs/srv_$PORT > $O/logs/srv_$PORT.log 2>&1 &
  SRV=$!
  waitport "curl -s -o /dev/null http://127.0.0.1:$PORT/act 2>/dev/null" || exit 1; sleep 8
  $XV/.venv/bin/python $E/36_xvla_official_basket/basket_grid_xvla_traj.py --server_ip 127.0.0.1 --server_port $PORT \
    --scenes "$TODO" --act_tag r --actdir $O ;;
VLA-JEPA)
  VJ=$SB/backbone/vla_jepa; UREPO=$SB/backbone/univla
  export UNIVLA_ATTN=sdpa GRIP_MODE
  (cd $VJ && PYTHONPATH="$VJ:${PYTHONPATH:-}" $VJ/.venv/bin/python deployment/model_server/server_policy.py \
      --ckpt_path "$CKPT" --port $PORT --cuda 0 > $O/logs/srv_$PORT.log 2>&1) &
  SRV=$!
  source $SB/env.sh; export MUJOCO_GL=egl HF_HUB_OFFLINE=1
  export PYTHONPATH="$UREPO:$OPENPI_ROOT/third_party/libero:${PYTHONPATH:-}"
  cd $E/25_vlajepa
  $UREPO/.venv/bin/python $E/25_vlajepa/grid_eval_jepa_traj.py --ckpt "$CKPT" --port $PORT --scenes "$TODO" \
    --n_init 1 --out $O/r --traj_out $O/r_action_files --save_video 0 ;;
MemoryVLA)
  MEMVLA=$SB/backbone/memvla
  export PYTHONPATH="$MEMVLA:$LIBERO:${PYTHONPATH:-}"
  cd $MEMVLA
  $MEMVLA/.venv/bin/python deploy.py --saved_model_path "$CKPT" --unnorm_key $UNNORM --adaptive_ensemble_alpha 0.1 \
    --cfg_scale 1.5 --port $PORT --action_chunking --action_chunking_window 8 > $O/logs/srv_$PORT.log 2>&1 &
  SRV=$!
  waitport "c=\$(curl -s -o /dev/null -w '%{http_code}' -X POST http://localhost:$PORT/process_frame 2>/dev/null); [ -n \"\$c\" ] && [ \"\$c\" != 000 ]" || exit 1
  $MEMVLA/.venv/bin/python $E/34_memvla_official_basket/basket_grid_memvla.py --port $PORT --scenes "$TODO" \
    --out $O/r --act_tag r --actdir $O ;;
pi0)
  cd $SB; source env.sh; export MUJOCO_GL=egl HF_HUB_OFFLINE=1
  export PYTHONPATH="${PYTHONPATH:-}:$OPENPI_ROOT/third_party/libero"
  export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false --xla_gpu_enable_command_buffer=" XLA_PYTHON_CLIENT_PREALLOCATE=false
  SLOG=$O/logs/srv_$PORT.log
  "$OPENPI_ROOT/.venv/bin/python" $E/37_pi0_official_basket/serve_pi0.py --env LIBERO --port $PORT \
    policy:checkpoint --policy.config "$CONFIG" --policy.dir "$CKPT" > $SLOG 2>&1 &
  SRV=$!
  waitport "grep -q listening $SLOG 2>/dev/null" || { tail -20 $SLOG; exit 1; }
  grep -q "Loaded norm stats from" $SLOG || { echo "FATAL: norm stats not loaded"; exit 1; }
  "$OPENPI_ROOT/examples/libero/.venv/bin/python" $D/basket_grid_pi0_traj_maskrot.py --host 127.0.0.1 --port $PORT \
    --scenes "$TODO" --out $O --actdir $O --act-tag r ;;
*) echo "unknown model $MODEL"; exit 2 ;;
esac
echo "[$TAG] EXIT=$? @ $(date +%T)"
