#!/usr/bin/env bash
# Wrapper for the simple RoboEval train/inference loop.
#
#   scripts/run.sh generate [--force] [extra generate args]
#   scripts/run.sh train [--fg] [extra train args]
#   scripts/run.sh serve [--fg] [extra serve args]
#   scripts/run.sh collect [ROUND] [extra collect args]
#   scripts/run.sh loop [--rounds N] [--start N] [--fg] [extra collect args]
#   scripts/run.sh up [--generate] [--rounds N]
#   scripts/run.sh status
#   scripts/run.sh logs
#   scripts/run.sh down
#
# Global options (after the command): --run <run-dir-or-name> (default runs/run1).
# All settings can be overridden by environment variables; run with no args / help for list.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

RUN_EXPLICIT="${RUN:+1}"
STORES_EXPLICIT="${STORES:+1}"
FAMILIES_EXPLICIT="${FAMILIES:+1}"
POLICIES_EXPLICIT="${POLICIES:+1}"
TASK="${TASK:-}"
RUN="${RUN:-runs/run1}"
STORES="${STORES:-$ROOT/data/stores/scripted}"
PORT="${PORT:-8765}"
RESOLUTION="${RESOLUTION:-256}"
CAMERAS="${CAMERAS:-head front external left_wrist right_wrist}"
FAMILIES="${FAMILIES:-LiftPot LiftTray StackTwoBlocks StackSingleBookShelf CubeHandover PackBox PickSingleBookFromTable RotateValve}"
POLICIES="${POLICIES:-packbox stack rotatevalve liftpot lifttray cubehandover pickbook shelfbook}"
EPISODES="${EPISODES:-200}"
COLLECT_EPISODES="${COLLECT_EPISODES:-4}"
ROLLOUTS_PER_SEED="${ROLLOUTS_PER_SEED:-2}"
NOISE="${NOISE:-0.0}"
CHUNK_EXEC="${CHUNK_EXEC:-5}"
COLLECT_CHUNK_EXEC="${COLLECT_CHUNK_EXEC:-0}"
USE_CFG="${USE_CFG:-0}"
CFG_WEIGHT="${CFG_WEIGHT:-}"
EVAL_EPISODES="${EVAL_EPISODES:-10}"
EVAL_SEED_BASE="${EVAL_SEED_BASE:-2000000}"
EVAL_GUI_EPISODES="${EVAL_GUI_EPISODES:-20}"
EVAL_GUI_DISPLAY="${EVAL_GUI_DISPLAY:-:1}"
BATCH_SIZE="${BATCH_SIZE:-4}"
LR="${LR:-5e-5}"
TRAIN_STEPS="${TRAIN_STEPS:-30000}"
BC_STEPS="${BC_STEPS:-$TRAIN_STEPS}"
BC_GATE_SUCCESS="${BC_GATE_SUCCESS:-0.70}"
BC_GATE_TP="${BC_GATE_TP:-0.90}"
REQUIRE_BC_GATE="${REQUIRE_BC_GATE:-1}"
ROLLOUT_WINDOW="${ROLLOUT_WINDOW:-6}"
ROLLOUT_DECAY="${ROLLOUT_DECAY:-0.8}"
ROLLOUT_DECAY_STEPS="${ROLLOUT_DECAY_STEPS:-1000}"
SCRIPTED_WEIGHT="${SCRIPTED_WEIGHT:-1.0}"
RECOVERY_STORES="${RECOVERY_STORES:-}"
RECOVERY_WEIGHT="${RECOVERY_WEIGHT:-1.0}"
RECOVERY_ADVANTAGE="${RECOVERY_ADVANTAGE:--1.0}"
ROLLOUT_WEIGHT="${ROLLOUT_WEIGHT:-1.0}"
ROLLOUT_SUCCESS_ONLY="${ROLLOUT_SUCCESS_ONLY:-0}"
SCRIPTED_FORCE_ACTIVE="${SCRIPTED_FORCE_ACTIVE:-1}"
ADV_SCORE_EXACT="${ADV_SCORE_EXACT:-0}"
ADV_USE_PRED_VALUE="${ADV_USE_PRED_VALUE:-0}"
ADV_LAM="${ADV_LAM:-0.95}"
ADV_COMPLETION_WEIGHT="${ADV_COMPLETION_WEIGHT:-0.3}"
SCRIPTED_DECAY="${SCRIPTED_DECAY:-1.0}"
SCRIPTED_DECAY_STEPS="${SCRIPTED_DECAY_STEPS:-1000}"
BETA1="${BETA1:-0.9}"
BETA2="${BETA2:-0.95}"
WARMUP_STEPS="${WARMUP_STEPS:-1000}"
DECAY_STEPS="${DECAY_STEPS:-$TRAIN_STEPS}"
MIN_LR="${MIN_LR:-2.5e-6}"
SAVE_EVERY="${SAVE_EVERY:-1000}"
LOG_EVERY="${LOG_EVERY:-10}"
REFRESH_EVERY="${REFRESH_EVERY:-20}"
TRAIN_GPU="${TRAIN_GPU:-0}"
TRAIN_NPROC="${TRAIN_NPROC:-2}"
SERVE_GPU="${SERVE_GPU:-2}"
SERVE_VRAM_FRACTION="${SERVE_VRAM_FRACTION:-0.45}"
MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-2}"
ROLLOUT_CPUS="${ROLLOUT_CPUS:-20-39}"
ROLLOUT_MEM_MAX="${ROLLOUT_MEM_MAX:-32G}"
ROLLOUT_NICE="${ROLLOUT_NICE:-10}"
COLLECT_WORKERS="${COLLECT_WORKERS:-4}"
RAY_CPUS="${RAY_CPUS:-$ROLLOUT_CPUS}"
RAY_MEM_MAX="${RAY_MEM_MAX:-48G}"
RAY_NICE="${RAY_NICE:-5}"
RAY_CONCURRENCY="${RAY_CONCURRENCY:-2}"
LOOP_ROUNDS="${LOOP_ROUNDS:-100}"
LOOP_SLEEP="${LOOP_SLEEP:-30}"
SCRIPTED_ROUND_EVERY="${SCRIPTED_ROUND_EVERY:-0}"
SERVER_URL="${SERVER_URL:-http://127.0.0.1:${PORT}}"
BUCKET="${RBE_BUCKET:-kindredbluespirit/roboeval-sol-run}"
SYNC_INTERVAL="${SYNC_INTERVAL:-30}"
MLFLOW_URI="${MLFLOW_URI:-http://127.0.0.1:5000}"
RBE_TRACKING="${RBE_TRACKING:-1}"
RBE_MLFLOW_EXPERIMENT="${RBE_MLFLOW_EXPERIMENT:-roboeval}"
OPS_PY="${OPS_PY:-$ROOT/.venv-ops/bin/python}"

if [[ -z "${TRAIN_PY:-}" ]]; then
  if [[ -x "$ROOT/.venv/bin/python" ]]; then
    TRAIN_PY="$ROOT/.venv/bin/python"
  elif [[ -x "$ROOT/../lam/.venv/bin/python" ]]; then
    TRAIN_PY="$ROOT/../lam/.venv/bin/python"
  else
    TRAIN_PY="$ROOT/.venv/bin/python"
  fi
fi
if [[ -z "${SIM_PY:-}" ]]; then
  if [[ -x "$ROOT/.venv-sim/bin/python" ]]; then
    SIM_PY="$ROOT/.venv-sim/bin/python"
  elif [[ -x "/home/user/unshared/robotics_root/RoboEval/.venv/bin/python" ]]; then
    SIM_PY="/home/user/unshared/robotics_root/RoboEval/.venv/bin/python"
  else
    SIM_PY="$ROOT/.venv-sim/bin/python"
  fi
fi
export ROOT RUN STORES PORT RESOLUTION CAMERAS FAMILIES POLICIES EPISODES
export COLLECT_EPISODES ROLLOUTS_PER_SEED NOISE CHUNK_EXEC COLLECT_CHUNK_EXEC EVAL_EPISODES EVAL_SEED_BASE BATCH_SIZE LR TRAIN_STEPS
export TASK
export BC_STEPS BC_GATE_SUCCESS BC_GATE_TP REQUIRE_BC_GATE ROLLOUT_WINDOW ROLLOUT_DECAY ROLLOUT_DECAY_STEPS
export SCRIPTED_WEIGHT ROLLOUT_WEIGHT USE_CFG CFG_WEIGHT ROLLOUT_SUCCESS_ONLY SCRIPTED_FORCE_ACTIVE SCRIPTED_ROUND_EVERY SCRIPTED_DECAY SCRIPTED_DECAY_STEPS
export ADV_SCORE_EXACT ADV_USE_PRED_VALUE ADV_LAM ADV_COMPLETION_WEIGHT
export BETA1 BETA2 WARMUP_STEPS DECAY_STEPS MIN_LR
export SAVE_EVERY LOG_EVERY REFRESH_EVERY TRAIN_GPU TRAIN_NPROC SERVE_GPU LOOP_ROUNDS LOOP_SLEEP SERVER_URL
export SERVE_VRAM_FRACTION MUJOCO_EGL_DEVICE_ID COLLECT_WORKERS RAY_CONCURRENCY
export EVAL_GUI_EPISODES EVAL_GUI_DISPLAY
export BUCKET SYNC_INTERVAL
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-$MLFLOW_URI}"
export RBE_TRACKING RBE_MLFLOW_EXPERIMENT
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TRAIN_PY SIM_PY PYTHONPATH="$ROOT/src"

# Rollout/eval processes (MuJoCo EGL on the 3090) run inside a CPU/memory-limited
# systemd user scope when available, so they cannot starve the desktop.
ROLLOUT_WRAP=()
if command -v systemd-run >/dev/null 2>&1; then
  _lim=()
  [[ -n "$ROLLOUT_CPUS" ]] && _lim+=(-p "AllowedCPUs=$ROLLOUT_CPUS")
  [[ -n "$ROLLOUT_MEM_MAX" ]] && _lim+=(-p "MemoryMax=$ROLLOUT_MEM_MAX")
  if [[ ${#_lim[@]} -gt 0 ]] && systemd-run --user --scope --quiet "${_lim[@]}" -- true >/dev/null 2>&1; then
    ROLLOUT_WRAP=(systemd-run --user --scope --quiet "${_lim[@]}" --)
  fi
fi
if [[ -n "$ROLLOUT_NICE" ]]; then ROLLOUT_WRAP+=(nice -n "$ROLLOUT_NICE"); fi

cmd="${1:-help}"
shift || true
FG=0
ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --run) RUN="$2"; RUN_EXPLICIT=1; shift 2 ;;
    --run=*) RUN="${1#*=}"; RUN_EXPLICIT=1; shift ;;
    --task) TASK="$2"; shift 2 ;;
    --task=*) TASK="${1#*=}"; shift ;;
    --fg) FG=1; shift ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
task_to_policy() {
  case "$1" in
    LiftPot) echo liftpot ;;
    LiftTray) echo lifttray ;;
    StackTwoBlocks) echo stack ;;
    StackSingleBookShelf) echo shelfbook ;;
    CubeHandover) echo cubehandover ;;
    PackBox) echo packbox ;;
    PickSingleBookFromTable) echo pickbook ;;
    RotateValve) echo rotatevalve ;;
    *) return 1 ;;
  esac
}
if [[ -n "$TASK" ]]; then
  TASK_POLICY="$(task_to_policy "$TASK" || true)"
  if [[ -z "$TASK_POLICY" ]]; then
    echo "unknown --task '$TASK'; expected one of: LiftPot LiftTray StackTwoBlocks StackSingleBookShelf CubeHandover PackBox PickSingleBookFromTable RotateValve" >&2
    exit 2
  fi
  if [[ -z "$FAMILIES_EXPLICIT" ]]; then FAMILIES="$TASK"; fi
  if [[ -z "$POLICIES_EXPLICIT" ]]; then POLICIES="$TASK_POLICY"; fi
  if [[ -z "$RUN_EXPLICIT" ]]; then RUN="runs/$TASK_POLICY"; fi
  if [[ -z "$STORES_EXPLICIT" ]]; then STORES="$ROOT/data/stores/tasks/$TASK_POLICY"; fi
  export RUN FAMILIES POLICIES STORES TASK
fi
if [[ "$RUN" != /* ]]; then RUN="$ROOT/$RUN"; fi
LOG_DIR="$RUN/logs"
mkdir -p "$RUN" "$LOG_DIR" "$RUN/rollouts"

read -r -a CAMERA_ARR <<< "$CAMERAS"
read -r -a FAMILY_ARR <<< "$FAMILIES"
read -r -a POLICY_ARR <<< "$POLICIES"

usage() {
  cat <<EOF
Usage: scripts/run.sh <command> [--run DIR] [--task FAMILY] [options]

Single-task BC -> gate -> RL flow:
  scripts/run.sh bc --task LiftPot --run runs/liftpot_bc
  scripts/run.sh gate --task LiftPot --run runs/liftpot_bc
  scripts/run.sh up --task LiftPot --run runs/liftpot_bc --rounds 100
  -> defaults RUN=runs/liftpot, STORES=data/stores/tasks/liftpot,
     FAMILIES=LiftPot, POLICIES=liftpot (task-isolated stores/data)

Eval a checkpoint while the server is running (auto-starts the server from $RUN/LATEST if needed):
  scripts/run.sh eval --task LiftPot [TAG]                 # headless rollout-store eval
  scripts/run.sh show --task LiftPot --run runs/liftpot_bc_2k_e2 20
  scripts/run.sh show --task LiftPot --run runs/liftpot_rl_v7_fixed 2 --seeds 2000456 2000317 \
      --noise-temperature 0.35 --seed-noise --headless false
  -> `show` (alias `gui`) evaluates with eval_gui.py, prints success/tp/score + failing seeds
     and writes $RUN/eval/<tag>/summary.json; --headless false (default) opens the MuJoCo GUI
     on DISPLAY=$EVAL_GUI_DISPLAY (hardware GL on the display GPU), --headless true runs
     headless with MUJOCO_GL=egl; --no-gui is accepted as a shorthand for --headless true.

Commands:
  generate [--force] [args]   generate scripted stores into \$STORES (default $STORES)
  train [--fg] [args]         launch trainer on GPU $TRAIN_GPU in the background (or --fg)
  bc [--fg]                   BC-only trainer (scripted data, no rollout refresh) + policy server
  gate [TAG]                  run held-out eval on LATEST and check BC_GATE_SUCCESS/BC_GATE_TP;
                              writes \$RUN/bc_gate.json; exits non-zero on failure
  serve [--fg] [args]         launch policy server on GPU $SERVE_GPU (or --fg)
  collect [ROUND] [args]      collect one rollout round (default next free round)
  scripted [--task T] [--plain N] [--inject M] [--gen G]
                              generate one fresh scripted + injected-recovery generation
  loop [--rounds N] [--start N] [--fg] [args]
                              continuously collect rollout rounds
  up [--generate] [--rounds N]
                              require a passed BC gate for LATEST, then start RL trainer,
                              server, collector loop (REQUIRE_BC_GATE=0 to bypass)
  eval [TAG] [extra collect args]
                              held-out policy eval on the current server (success/tp/score per family)
  show|gui [N] [--seed0 S] [--seeds S ...] [--headless true|false] [--tag TAG]
           [--noise-temperature T] [--seed-noise] [--record-video PATH] [extra eval_gui args]
                              evaluate policy on the current server (auto-start server if none is
                              healthy) and print success/tp/score + failing seeds; default N=$EVAL_GUI_EPISODES,
                              seeds from EVAL_SEED_BASE=$EVAL_SEED_BASE; --headless false (default,
                              or HEADLESS=0) opens the MuJoCo GUI on DISPLAY=$EVAL_GUI_DISPLAY,
                              --headless true (HEADLESS=1) runs headless with MUJOCO_GL=egl
  status                      show pids, latest checkpoint, server health, rollout count
  logs                        tail all logs
  down                        stop trainer, server, collector loop and sync daemons
  hf <hf_sync args>           run scripts/hf_sync.py for this run (bucket sync / publish)
  sync-trainer [--fg] [args]  background hf_sync trainer daemon (push policies, pull rollouts)
  sync-collector [--fg] [args]
                              background hf_sync collector daemon (pull policy, push rollouts)
  mlflow                      install/start the local MLflow tracking server unit and wait healthy
                              (UI/API at $MLFLOW_URI; set RBE_TRACKING=0 to disable logging)
  ray [--rounds N] [--concurrency K] [--no-trainer] [--no-eval] [--start-round S]
                              Ray driver for a run: trainer actor on a4500 x2, policy-server actor on
                              rtx3090, rollout/eval tasks on egl_render slots, MLflow logged; the
                              whole Ray cluster runs inside the rollout CPU/memory scope
                              (RAY_CPUS=$RAY_CPUS, RAY_MEM_MAX=$RAY_MEM_MAX, RAY_CONCURRENCY=$RAY_CONCURRENCY)

Environment overrides (defaults):
  RUN=runs/run1 STORES=data/stores/scripted PORT=8765
  RESUME_FROM="" (optional explicit checkpoint dir to resume from; overrides --resume)
  TRAIN_GPU=0 TRAIN_NPROC=$TRAIN_NPROC (2 = DDP on both A4500s; batch_size is per GPU) SERVE_GPU=$SERVE_GPU SERVE_VRAM_FRACTION=$SERVE_VRAM_FRACTION BATCH_SIZE=4 LR=5e-5 TRAIN_STEPS=30000 BC_STEPS=$BC_STEPS
  COLLECT_WORKERS=$COLLECT_WORKERS MUJOCO_EGL_DEVICE_ID=$MUJOCO_EGL_DEVICE_ID ROLLOUT_CPUS=$ROLLOUT_CPUS ROLLOUT_MEM_MAX=$ROLLOUT_MEM_MAX
  BC_GATE_SUCCESS=$BC_GATE_SUCCESS BC_GATE_TP=$BC_GATE_TP REQUIRE_BC_GATE=$REQUIRE_BC_GATE
  ROLLOUT_WINDOW=$ROLLOUT_WINDOW ROLLOUT_DECAY=$ROLLOUT_DECAY ROLLOUT_DECAY_STEPS=$ROLLOUT_DECAY_STEPS
  SCRIPTED_WEIGHT=$SCRIPTED_WEIGHT ROLLOUT_WEIGHT=$ROLLOUT_WEIGHT
  BETA1=$BETA1 BETA2=$BETA2 WARMUP_STEPS=$WARMUP_STEPS DECAY_STEPS=$DECAY_STEPS MIN_LR=$MIN_LR
  EPISODES=200 RESOLUTION=256 COLLECT_EPISODES=4 ROLLOUTS_PER_SEED=2
  NOISE=0.0 CHUNK_EXEC=5 COLLECT_CHUNK_EXEC=0 USE_CFG=0 CFG_WEIGHT=""
  EVAL_EPISODES=10 EVAL_SEED_BASE=2000000 CAMERAS="$CAMERAS"
  ROLLOUT_SUCCESS_ONLY=0 SCRIPTED_FORCE_ACTIVE=1 SCRIPTED_DECAY=1.0 SCRIPTED_DECAY_STEPS=1000
  EVAL_GUI_EPISODES=$EVAL_GUI_EPISODES EVAL_GUI_DISPLAY=$EVAL_GUI_DISPLAY EVAL_GUI_OUT=""
  HEADLESS=0 (show/gui: 0 = MuJoCo GUI, 1 = headless)
  TASK="" (e.g. TASK=LiftPot for a one-task run; see --task)
  FAMILIES="$FAMILIES"
  POLICIES="$POLICIES"
  TRAIN_PY=$TRAIN_PY
  SIM_PY=$SIM_PY
  RBE_BUCKET="$BUCKET" SYNC_INTERVAL=30
EOF
}

pid_file() { echo "$RUN/$1.pid"; }
is_running() {
  local pf
  pf="$(pid_file "$1")"
  [[ -f "$pf" ]] && kill -0 "$(cat "$pf")" 2>/dev/null
}
log_section() {
  local log="$1"
  mkdir -p "$(dirname "$log")"
  echo "===== $(date -Is) $2 =====" >> "$log"
}
run_maybe_tty() {
  # run command, appearing on terminal and appending to log when stdout is a tty; else append to log
  local log="$1"; shift
  mkdir -p "$(dirname "$log")"
  if [[ -t 1 ]]; then
    "$@" 2>&1 | tee -a "$log"
  else
    "$@" >> "$log" 2>&1
  fi
}
next_round_idx() {
  local last=0 name n
  if compgen -G "$RUN/rollouts/round_*" > /dev/null; then
    while IFS= read -r name; do
      n="${name##*/round_}"
      n="${n%%[!0-9]*}"
      if [[ -n "$n" && $((10#$n)) -gt $last ]]; then last=$((10#$n)); fi
    done < <(find "$RUN/rollouts" -maxdepth 1 -type d -name 'round_*' -printf '%f\n')
  fi
  echo $((last + 1))
}
wait_health() {
  local tries="${1:-300}"
  for _ in $(seq 1 "$tries"); do
    if SERVER_URL="$SERVER_URL" "$TRAIN_PY" -c \
      "import os,urllib.request; urllib.request.urlopen(os.environ['SERVER_URL']+'/health', timeout=2)" \
      >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  echo "server did not become healthy at $SERVER_URL" >&2
  tail -n 30 "$LOG_DIR/server.log" >&2 || true
  return 1
}
kill_tree() {
  local pid="$1" child
  if kill -0 "$pid" 2>/dev/null; then
    for child in $(pgrep -P "$pid" 2>/dev/null || true); do kill_tree "$child"; done
    kill "$pid" 2>/dev/null || true
  fi
}
stop_service() {
  local name="$1" pf
  pf="$(pid_file "$name")"
  if [[ -f "$pf" ]]; then
    local pid
    pid="$(cat "$pf")"
    if kill -0 "$pid" 2>/dev/null; then
      kill_tree "$pid"
      echo "stopped $name (pid $pid)"
    fi
    rm -f "$pf"
  fi
}

do_generate() {
  local force=0
  local extra=()
  for a in "$@"; do
    if [[ "$a" == "--force" || "$a" == "--overwrite" ]]; then force=1; else extra+=("$a"); fi
  done
  local cmd=(
    env PYTHONPATH="$ROOT/src" MUJOCO_GL=egl "$SIM_PY" "$ROOT/scripts/generate_scripted_data.py"
    --out "$STORES" --policies "${POLICY_ARR[@]}" --episodes "$EPISODES" --seed0 0
    --cameras "${CAMERA_ARR[@]}" --resolution "$RESOLUTION"
  )
  if [[ $force -eq 1 ]]; then cmd+=(--overwrite); fi
  if [[ ${#extra[@]} -gt 0 ]]; then cmd+=("${extra[@]}"); fi
  log_section "$LOG_DIR/generate_scripted.log" "generate"
  echo "generating scripted data -> $STORES (log $LOG_DIR/generate_scripted.log)"
  run_maybe_tty "$LOG_DIR/generate_scripted.log" "${cmd[@]}"
}

do_train() {
  # Provenance manifest (git state / packages / env) for this run; logged to MLflow.
  env PYTHONPATH="$ROOT/src" "$TRAIN_PY" "$ROOT/scripts/write_manifest.py" \
    --run "$RUN" --task "${TASK:-}" --force >/dev/null 2>&1 || true
  local resume_from_args=()
  if [[ -n "${RESUME_FROM:-}" ]]; then resume_from_args=(--resume-from "$RESUME_FROM"); fi
  local success_arg=()
  if [[ "$ROLLOUT_SUCCESS_ONLY" == "1" ]]; then success_arg=(--rollout-success-only); fi
  if [[ "$SCRIPTED_FORCE_ACTIVE" == "1" ]]; then success_arg+=(--scripted-force-active); fi
  local adv_args=(--adv-lam "$ADV_LAM" --adv-completion-weight "$ADV_COMPLETION_WEIGHT")
  if [[ "$ADV_SCORE_EXACT" == "1" ]]; then adv_args+=(--score-exact-advantages); fi
  if [[ "$ADV_USE_PRED_VALUE" == "1" ]]; then adv_args+=(--adv-use-pred-value); fi
  local rec_args=()
  if [[ -n "$RECOVERY_STORES" ]]; then
    read -r -a REC_ARR <<< "$RECOVERY_STORES"
    rec_args=(--recovery-stores "${REC_ARR[@]}" --recovery-weight "$RECOVERY_WEIGHT" --recovery-advantage "$RECOVERY_ADVANTAGE")
  fi
  # DDP: TRAIN_NPROC>1 runs `torchrun --nproc_per_node` on TRAIN_GPU..TRAIN_GPU+N-1.
  local devices="$TRAIN_GPU" runner=() i
  if [[ "$TRAIN_NPROC" -gt 1 ]]; then
    for ((i = 1; i < TRAIN_NPROC; i++)); do devices+=",$((TRAIN_GPU + i))"; done
    runner=(-m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$TRAIN_NPROC")
  fi
  local -a train_args=(
    "$ROOT/scripts/train.py"
    --run "$RUN" --scripted-stores "$STORES" --rollout-dir "$RUN/rollouts"
    --steps "$TRAIN_STEPS" --batch-size "$BATCH_SIZE" --lr "$LR" --device cuda:0
    --beta1 "$BETA1" --beta2 "$BETA2" --warmup-steps "$WARMUP_STEPS" --decay-steps "$DECAY_STEPS" --min-lr "$MIN_LR"
    --rollout-window "$ROLLOUT_WINDOW" --rollout-decay "$ROLLOUT_DECAY" --rollout-decay-steps "$ROLLOUT_DECAY_STEPS"
    --scripted-weight "$SCRIPTED_WEIGHT" --rollout-weight "$ROLLOUT_WEIGHT"
    --scripted-decay "$SCRIPTED_DECAY" --scripted-decay-steps "$SCRIPTED_DECAY_STEPS"
    "${rec_args[@]}" "${success_arg[@]}" "${adv_args[@]}"
    --save-every "$SAVE_EVERY" --log-every "$LOG_EVERY" --refresh-every "$REFRESH_EVERY"
    --resume "${resume_from_args[@]}"
  )
  if [[ $FG -eq 1 ]]; then
    log_section "$LOG_DIR/train.log" "train (fg)"
    env PYTHONPATH="$ROOT/src" CUDA_VISIBLE_DEVICES="$devices" "$TRAIN_PY" "${runner[@]}" "${train_args[@]}" "$@" 2>&1 | tee -a "$LOG_DIR/train.log"
    return
  fi
  if is_running trainer; then echo "trainer already running (pid $(cat "$(pid_file trainer)"))"; return 0; fi
  log_section "$LOG_DIR/train.log" "train"
  nohup env PYTHONPATH="$ROOT/src" CUDA_VISIBLE_DEVICES="$devices" "$TRAIN_PY" "${runner[@]}" "${train_args[@]}" "$@" >> "$LOG_DIR/train.log" 2>&1 < /dev/null &
  echo $! > "$(pid_file trainer)"
  echo "started trainer pid $! (nproc=$TRAIN_NPROC devices=$devices) -> $LOG_DIR/train.log"
}

do_bc() {
  if [[ $FG -eq 1 ]]; then
    do_train --bc-only --steps "$BC_STEPS" --decay-steps "${BC_DECAY_STEPS:-$BC_STEPS}"
    return
  fi
  do_train --bc-only --steps "$BC_STEPS" --decay-steps "${BC_DECAY_STEPS:-$BC_STEPS}"
  for _ in $(seq 1 600); do
    [[ -f "$RUN/policies/LATEST" ]] && break
    sleep 1
  done
  if [[ ! -f "$RUN/policies/LATEST" ]]; then
    echo "BC trainer did not produce $RUN/policies/LATEST; see $LOG_DIR/train.log" >&2
    tail -n 30 "$LOG_DIR/train.log" >&2 || true
    return 1
  fi
  do_serve
  echo "BC phase up (scripted only, BC_STEPS=$BC_STEPS). Watch: scripts/run.sh status   |   logs"
  echo "After BC finishes/eval: scripts/run.sh gate [TAG], then scripts/run.sh up --rounds N"
}

do_serve() {
  if [[ $FG -eq 1 ]]; then
    log_section "$LOG_DIR/server.log" "serve (fg)"
    env PYTHONPATH="$ROOT/src" CUDA_VISIBLE_DEVICES="$SERVE_GPU" "$TRAIN_PY" "$ROOT/scripts/serve_policy.py" \
      --run "$RUN" --port "$PORT" --device cuda:0 --vram-fraction "$SERVE_VRAM_FRACTION" "$@" 2>&1 | tee -a "$LOG_DIR/server.log"
    return
  fi
  if is_running server; then echo "server already running (pid $(cat "$(pid_file server)"))"; wait_health 30 || true; return 0; fi
  log_section "$LOG_DIR/server.log" "serve"
  nohup env PYTHONPATH="$ROOT/src" CUDA_VISIBLE_DEVICES="$SERVE_GPU" "$TRAIN_PY" "$ROOT/scripts/serve_policy.py" \
    --run "$RUN" --port "$PORT" --device cuda:0 --vram-fraction "$SERVE_VRAM_FRACTION" "$@" >> "$LOG_DIR/server.log" 2>&1 < /dev/null &
  echo $! > "$(pid_file server)"
  echo "started server pid $! -> $LOG_DIR/server.log"
  wait_health 300
}

do_collect_round() {
  local idx="$1"; shift || true
  local round out seed_base
  round=$(printf "round_%04d" "$idx")
  out="$RUN/rollouts/$round"
  if [[ -f "$out/DONE" ]]; then
    echo "skipping $round (DONE exists)"
    return 0
  fi
  seed_base=$((6000 + idx * 1000))
  local cmd=(
    env -u DISPLAY -u WAYLAND_DISPLAY PYTHONPATH="$ROOT/src" MUJOCO_GL=egl \
    MUJOCO_EGL_DEVICE_ID="$MUJOCO_EGL_DEVICE_ID" "$SIM_PY" "$ROOT/scripts/collect_rollouts.py"
    --server "$SERVER_URL" --out "$out"
    --families "${FAMILY_ARR[@]}"
    --episodes-per-family "$COLLECT_EPISODES" --rollouts-per-seed "$ROLLOUTS_PER_SEED"
    --seed-base "$seed_base" --noise "$NOISE"
    --cameras "${CAMERA_ARR[@]}" --resolution "$RESOLUTION" --chunk-exec "$COLLECT_CHUNK_EXEC"
    --workers "$COLLECT_WORKERS"
    --run-dir "$RUN"
  )
  if [[ ${#ROLLOUT_WRAP[@]} -gt 0 ]]; then cmd=("${ROLLOUT_WRAP[@]}" "${cmd[@]}"); fi
  if [[ "$USE_CFG" == "1" ]]; then cmd+=(--use-cfg); fi
  if [[ -n "$CFG_WEIGHT" ]]; then cmd+=(--cfg-weight "$CFG_WEIGHT"); fi
  if [[ "$ADV_SCORE_EXACT" == "1" ]]; then cmd+=(--score-exact-advantages); fi
  if [[ "$ADV_USE_PRED_VALUE" == "1" ]]; then cmd+=(--adv-use-pred-value); fi
  if [[ -d "$out" ]]; then cmd+=(--overwrite); fi
  if [[ $# -gt 0 ]]; then cmd+=("$@"); fi
  log_section "$LOG_DIR/collect.log" "collect $round"
  echo "collecting $round -> $out (log $LOG_DIR/collect.log)"
  run_maybe_tty "$LOG_DIR/collect.log" "${cmd[@]}"
}

do_collect() {
  if [[ ${#ARGS[@]} -eq 0 ]]; then
    do_collect_round "$(next_round_idx)"
    return
  fi
  local first="${ARGS[0]}"
  local rest=("${ARGS[@]:1}")
  local idx
  if [[ "$first" =~ ^[0-9]+$ ]]; then
    idx=$((10#$first))
  elif [[ "$first" =~ ^round_([0-9]+)$ ]]; then
    idx=$((10#${BASH_REMATCH[1]}))
  else
    idx="$(next_round_idx)"
    rest=("${ARGS[@]}")
  fi
  do_collect_round "$idx" "${rest[@]}"
}

collector_loop_body() {
  local start="${1:-1}" rounds="${2:-$LOOP_ROUNDS}" sleep_s="${3:-$LOOP_SLEEP}"
  shift 3 || true
  local end=$((start + rounds))
  for ((i = start; i < end; i++)); do
    if do_collect_round "$i" "$@"; then
      echo "$(date -Is) $i done" >> "$LOG_DIR/collector_loop.log"
    else
      echo "$(date -Is) $i failed rc=$?" >> "$LOG_DIR/collector_loop.log"
    fi
    if [[ "$SCRIPTED_ROUND_EVERY" -gt 0 && $((i % SCRIPTED_ROUND_EVERY)) -eq 0 ]]; then
      if "$ROOT/scripts/scripted_round.sh" "$RUN" --task "${TASK:-LiftPot}" \
          >> "$LOG_DIR/scripted_round.log" 2>&1; then
        echo "$(date -Is) scripted round done after collect $i" >> "$LOG_DIR/collector_loop.log"
      else
        echo "$(date -Is) scripted round FAILED after collect $i" >> "$LOG_DIR/collector_loop.log"
      fi
    fi
    sleep "$sleep_s"
  done
}

do_loop() {
  local start="" rounds="$LOOP_ROUNDS" sleep_s="$LOOP_SLEEP"
  local extra=()
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --rounds) rounds="$2"; shift 2 ;;
      --start) start="$2"; shift 2 ;;
      --sleep) sleep_s="$2"; shift 2 ;;
      *) extra+=("$1"); shift ;;
    esac
  done
  if [[ -z "$start" ]]; then start="$(next_round_idx)"; fi
  if [[ $FG -eq 1 ]]; then
    collector_loop_body "$start" "$rounds" "$sleep_s" "${extra[@]}"
    return
  fi
  if is_running collector; then echo "collector loop already running (pid $(cat "$(pid_file collector)"))"; return 0; fi
  log_section "$LOG_DIR/collector_loop.log" "collector loop start=$start rounds=$rounds"
  nohup "$ROOT/scripts/run.sh" _collector_loop --run "$RUN" --start "$start" --rounds "$rounds" --sleep "$sleep_s" \
    "${extra[@]}" >> "$LOG_DIR/collector_loop.log" 2>&1 < /dev/null &
  echo $! > "$(pid_file collector)"
  echo "started collector loop pid $! -> $LOG_DIR/collect.log"
}

check_bc_gate() {
  if [[ ! -f "$RUN/bc_gate.json" ]]; then
    echo "BC gate missing: run 'scripts/run.sh gate' after BC training before starting RL." >&2
    return 1
  fi
  "$TRAIN_PY" - "$RUN/bc_gate.json" "$RUN/policies/LATEST" <<'PY'
import json, pathlib, sys
gate = json.loads(pathlib.Path(sys.argv[1]).read_text())
latest_path = pathlib.Path(sys.argv[2])
latest = latest_path.read_text().strip() if latest_path.exists() else ""
if not gate.get("passed"):
    print(
        f"BC gate failed: success={gate.get('success')} tp={gate.get('tp')} "
        f"(need {gate.get('thresholds')})",
        file=sys.stderr,
    )
    sys.exit(1)
if latest and gate.get("checkpoint") != latest:
    print(
        f"BC gate was for {gate.get('checkpoint')}, but LATEST is {latest}. "
        "Re-run 'scripts/run.sh gate' on the latest checkpoint.",
        file=sys.stderr,
    )
    sys.exit(1)
print(f"BC gate passed for {gate.get('checkpoint')}: success={gate.get('success')} tp={gate.get('tp')}")
PY
}

do_up() {
  local gen=0 rounds="$LOOP_ROUNDS"
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --generate) gen=1; shift ;;
      --rounds) rounds="$2"; shift 2 ;;
      *) echo "up: unknown option $1" >&2; return 2 ;;
    esac
  done
  if [[ "$REQUIRE_BC_GATE" != 0 ]]; then
    check_bc_gate || return 1
  else
    echo "WARNING: REQUIRE_BC_GATE=0, starting RL without a BC gate" >&2
  fi
  if [[ $gen -eq 1 || ! -d "$STORES" ]] || ! compgen -G "$STORES/*/meta.json" >/dev/null; then
    do_generate
  fi
  if is_running trainer && ps -p "$(cat "$(pid_file trainer)")" -o args= 2>/dev/null | grep -q -- '--bc-only'; then
    echo "BC trainer is still running; wait for it to finish (or run 'scripts/run.sh down') before starting RL." >&2
    return 1
  fi
  do_train
  for _ in $(seq 1 600); do
    [[ -f "$RUN/policies/LATEST" ]] && break
    sleep 1
  done
  if [[ ! -f "$RUN/policies/LATEST" ]]; then
    echo "trainer did not produce $RUN/policies/LATEST; see $LOG_DIR/train.log" >&2
    tail -n 30 "$LOG_DIR/train.log" >&2 || true
    return 1
  fi
  do_serve
  do_loop --rounds "$rounds"
  echo "pipeline up. run: scripts/run.sh status   |   scripts/run.sh logs   |   scripts/run.sh down"
}

do_hf() {
  PYTHONPATH="$ROOT/src" "$TRAIN_PY" "$ROOT/scripts/hf_sync.py" --run "$RUN" --bucket "$BUCKET" "$@"
}

do_sync_daemon() {
  local role="$1"; shift || true
  local name="sync_${role}" log="$LOG_DIR/sync_${role}.log"
  if [[ $FG -eq 1 ]]; then
    log_section "$log" "sync daemon $role"
    PYTHONPATH="$ROOT/src" "$TRAIN_PY" "$ROOT/scripts/hf_sync.py" --run "$RUN" --bucket "$BUCKET"       daemon --role "$role" --interval "$SYNC_INTERVAL" "$@" 2>&1 | tee -a "$log"
    return
  fi
  if is_running "$name"; then echo "sync_$role already running (pid $(cat "$(pid_file "$name")"))"; return 0; fi
  log_section "$log" "sync daemon $role"
  nohup env PYTHONPATH="$ROOT/src" "$TRAIN_PY" "$ROOT/scripts/hf_sync.py" --run "$RUN" --bucket "$BUCKET"     daemon --role "$role" --interval "$SYNC_INTERVAL" "$@" >> "$log" 2>&1 < /dev/null &
  echo $! > "$(pid_file "$name")"
  echo "started sync_$role pid $! (bucket $BUCKET) -> $log"
}

do_eval() {
  local tag=""
  if [[ ${#ARGS[@]} -gt 0 && "${ARGS[0]}" != -* ]]; then tag="${ARGS[0]}"; ARGS=("${ARGS[@]:1}"); fi
  if [[ -z "$tag" ]]; then
    local latest=""
    [[ -f "$RUN/policies/LATEST" ]] && latest="$(cat "$RUN/policies/LATEST")"
    tag="${latest:-step_latest}"
  fi
  # Make the server reload LATEST before /health reports the checkpoint for this eval.
  SERVER_URL="$SERVER_URL" "$TRAIN_PY" -c \
    "import os,urllib.request; req=urllib.request.Request(os.environ['SERVER_URL']+'/reload', data=b'{}', headers={'Content-Type':'application/json'}, method='POST'); urllib.request.urlopen(req, timeout=30).read()" \
    >/dev/null 2>&1 || true
  local out="$RUN/eval/$tag"
  local cmd=(
    env -u DISPLAY -u WAYLAND_DISPLAY PYTHONPATH="$ROOT/src" MUJOCO_GL=egl \
    MUJOCO_EGL_DEVICE_ID="$MUJOCO_EGL_DEVICE_ID" "$SIM_PY" "$ROOT/scripts/collect_rollouts.py"
    --server "$SERVER_URL" --out "$out"
    --families "${FAMILY_ARR[@]}"
    --episodes-per-family "$EVAL_EPISODES" --rollouts-per-seed 1
    --seed-base "$EVAL_SEED_BASE" --noise 0
    --cameras "${CAMERA_ARR[@]}" --resolution "$RESOLUTION" --chunk-exec "$CHUNK_EXEC"
    --workers "$COLLECT_WORKERS"
    --overwrite --run-dir "$RUN"
  )
  if [[ ${#ROLLOUT_WRAP[@]} -gt 0 ]]; then cmd=("${ROLLOUT_WRAP[@]}" "${cmd[@]}"); fi
  if [[ "$USE_CFG" == "1" ]]; then cmd+=(--use-cfg); fi
  if [[ -n "$CFG_WEIGHT" ]]; then cmd+=(--cfg-weight "$CFG_WEIGHT"); fi
  if [[ ${#ARGS[@]} -gt 0 ]]; then cmd+=("${ARGS[@]}"); fi
  mkdir -p "$RUN/eval" "$LOG_DIR"
  log_section "$LOG_DIR/eval.log" "eval $tag"
  echo "evaluating $tag -> $out (log $LOG_DIR/eval.log)"
  run_maybe_tty "$LOG_DIR/eval.log" "${cmd[@]}"
  if [[ -f "$out/summary.json" ]]; then
    "$TRAIN_PY" - "$out/summary.json" <<'PY'
import json, sys
from collections import defaultdict
d = json.load(open(sys.argv[1]))
by = defaultdict(list)
for e in d.get("episodes", []):
    by[e["family"]].append(e)
print("eval summary:")
for fam in sorted(by):
    eps = by[fam]
    n = len(eps)
    succ = sum(bool(e["success"]) for e in eps) / n
    tp = sum(float(e.get("tp", 0.0) or 0.0) for e in eps) / n
    score = sum(float(e.get("score", 0.0) or 0.0) for e in eps) / n
    print(f"  {fam:26s} n={n:3d} success={succ:.3f} tp={tp:.3f} score={score:.3f}")
PY
  fi
}

_norm_bool() {
  local v
  v="$(echo "${1:-}" | tr '[:upper:]' '[:lower:]')"
  case "$v" in
    1|true|yes|on|y) echo 1 ;;
    0|false|no|off|n) echo 0 ;;
    *) return 1 ;;
  esac
}

do_gui() {
  local -a raw=("$@")
  local episodes="$EVAL_GUI_EPISODES"
  local seed0="$EVAL_SEED_BASE"
  local headless="${HEADLESS:-0}"
  headless="$(_norm_bool "$headless" || echo 0)"
  local tag=""
  local out_override=""
  local have_seeds=0
  local -a seedvals=()
  local -a pass=()
  if [[ ${#raw[@]} -gt 0 && "${raw[0]}" =~ ^[0-9]+$ ]]; then
    episodes="${raw[0]}"; raw=("${raw[@]:1}")
  fi
  local i=0 a a2 b
  while [[ $i -lt ${#raw[@]} ]]; do
    a="${raw[$i]}"
    case "$a" in
      --headless)
        if [[ $((i + 1)) -lt ${#raw[@]} && ! "${raw[$((i + 1))]}" =~ ^- ]]; then
          b="$(_norm_bool "${raw[$((i + 1))]}")" || { echo "invalid --headless value '${raw[$((i + 1))]}' (use true/false)" >&2; return 2; }
          headless="$b"; i=$((i + 2))
        else
          headless=1; i=$((i + 1))
        fi ;;
      --headless=*)
        b="$(_norm_bool "${a#*=}")" || { echo "invalid --headless value '${a#*=}' (use true/false)" >&2; return 2; }
        headless="$b"; i=$((i + 1)) ;;
      --no-gui) headless=1; i=$((i + 1)) ;;
      --gui) headless=0; i=$((i + 1)) ;;
      --seed0) seed0="${raw[$((i + 1))]}"; i=$((i + 2)) ;;
      --seed0=*) seed0="${a#*=}"; i=$((i + 1)) ;;
      --tag) tag="${raw[$((i + 1))]}"; i=$((i + 2)) ;;
      --tag=*) tag="${a#*=}"; i=$((i + 1)) ;;
      --seeds)
        have_seeds=1; pass+=("--seeds"); i=$((i + 1))
        while [[ $i -lt ${#raw[@]} && ! "${raw[$i]}" =~ ^- ]]; do
          seedvals+=("${raw[$i]}"); pass+=("${raw[$i]}"); i=$((i + 1))
        done ;;
      --out) out_override="${raw[$((i + 1))]}"; i=$((i + 2)) ;;
      --out=*) out_override="${a#*=}"; i=$((i + 1)) ;;
      *) pass+=("$a"); i=$((i + 1)) ;;
    esac
  done
  if [[ -z "$tag" ]]; then
    if [[ $have_seeds -eq 1 && ${#seedvals[@]} -gt 0 ]]; then
      tag="show_${#seedvals[@]}eps_${seedvals[0]}-${seedvals[${#seedvals[@]}-1]}"
    else
      tag="gui_${episodes}eps_${seed0}-$((seed0 + episodes - 1))"
    fi
  fi
  local out="${out_override:-${EVAL_GUI_OUT:-$RUN/eval/$tag}}"
  # Make sure a policy server is healthy; start one from $RUN/LATEST if none is up.
  if ! SERVER_URL="$SERVER_URL" "$TRAIN_PY" -c \
    "import os,urllib.request; urllib.request.urlopen(os.environ['SERVER_URL']+'/health', timeout=2)" \
    >/dev/null 2>&1; then
    if is_running server; then
      wait_health 60 || return 1
    else
      echo "no policy server at $SERVER_URL; starting one from $RUN/LATEST ..."
      do_serve || return 1
    fi
  fi
  # Reload LATEST so /health reports the checkpoint actually evaluated (no-op if server was pinned).
  SERVER_URL="$SERVER_URL" "$TRAIN_PY" -c \
    "import os,urllib.request; req=urllib.request.Request(os.environ['SERVER_URL']+'/reload', data=b'{}', headers={'Content-Type':'application/json'}, method='POST'); urllib.request.urlopen(req, timeout=30).read()" \
    >/dev/null 2>&1 || true
  mkdir -p "$out"
  local ckpt=""
  ckpt="$(SERVER_URL="$SERVER_URL" "$TRAIN_PY" -c \
    "import os,json,urllib.request; print(json.loads(urllib.request.urlopen(os.environ['SERVER_URL']+'/health', timeout=5).read()).get('checkpoint','?'))" \
    2>/dev/null || echo '?')"
  local -a cfg=()
  if [[ "$USE_CFG" == "1" ]]; then cfg+=(--use-cfg); fi
  if [[ -n "$CFG_WEIGHT" ]]; then cfg+=(--cfg-weight "$CFG_WEIGHT"); fi
  local -a out_args=(--out "$out")
  local -a common=(
    "$ROOT/scripts/eval_gui.py"
    --server "$SERVER_URL" "${out_args[@]}" --family "${FAMILY_ARR[0]}"
    --episodes "$episodes" --seed0 "$seed0" --resolution "$RESOLUTION"
    --chunk-exec "$CHUNK_EXEC" "${cfg[@]}" "${pass[@]}" --run-dir "$RUN"
  )
  local -a envcmd
  local rc
  if [[ "$headless" == "1" ]]; then
    echo "Eval (headless, checkpoint $ckpt): $episodes episode(s), seed0=$seed0 -> $out"
    envcmd=(env -u DISPLAY -u WAYLAND_DISPLAY -u MUJOCO_GL MUJOCO_GL=egl \
      MUJOCO_EGL_DEVICE_ID="$MUJOCO_EGL_DEVICE_ID" PYTHONPATH="$ROOT/src" "$SIM_PY")
    envcmd+=("${common[@]}" --no-gui)
    if [[ ${#ROLLOUT_WRAP[@]} -gt 0 ]]; then envcmd=("${ROLLOUT_WRAP[@]}" "${envcmd[@]}"); fi
  else
    echo "Eval (GUI on $EVAL_GUI_DISPLAY, checkpoint $ckpt): $episodes episode(s), seed0=$seed0 -> $out"
    envcmd=(env -u MUJOCO_GL -u WAYLAND_DISPLAY DISPLAY="$EVAL_GUI_DISPLAY" PYTHONPATH="$ROOT/src" "$SIM_PY")
    envcmd+=("${common[@]}")
  fi
  "${envcmd[@]}"
  rc=$?
  if [[ -f "$out/summary.json" ]]; then
    "$TRAIN_PY" - "$out/summary.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
eps = d.get("episodes", [])
n = len(eps)
succ = sum(bool(e.get("success")) for e in eps)
tp = sum(float(e.get("tp", 0.0) or 0.0) for e in eps) / max(n, 1)
score = sum(float(e.get("score", 0.0) or 0.0) for e in eps) / max(n, 1)
print(f"show summary [{d.get('checkpoint', '?')}]: {succ}/{n} = {succ / max(n, 1):.3f} success, "
      f"tp={tp:.3f}, score={score:.3f}")
fails = [e.get("seed") for e in eps if not e.get("success")]
if fails:
    print("  fails:", " ".join(str(s) for s in fails))
print(f"  {sys.argv[1]}")
PY
  fi
  return "$rc"
}

do_scripted() {
  "$ROOT/scripts/scripted_round.sh" "$RUN" "${ARGS[@]}"
}

do_ray() {
  # Ray driver: trainer actor on a4500 x2, server on rtx3090, rollout/eval tasks
  # on egl_render slots; whole cluster runs in a CPU/memory-limited scope.
  local -a cmd=(env PYTHONPATH="$ROOT/src" "$TRAIN_PY" "$ROOT/scripts/ray_pipeline.py" --run "$RUN" "$@")
  if command -v systemd-run >/dev/null 2>&1; then
    local -a lim=()
    [[ -n "$RAY_CPUS" ]] && lim+=(-p "AllowedCPUs=$RAY_CPUS")
    [[ -n "$RAY_MEM_MAX" ]] && lim+=(-p "MemoryMax=$RAY_MEM_MAX")
    if [[ ${#lim[@]} -gt 0 ]] && systemd-run --user --scope --quiet "${lim[@]}" -- true >/dev/null 2>&1; then
      if [[ -n "$RAY_NICE" ]]; then
        systemd-run --user --scope --quiet "${lim[@]}" -- nice -n "$RAY_NICE" "${cmd[@]}"
      else
        systemd-run --user --scope --quiet "${lim[@]}" -- "${cmd[@]}"
      fi
      return $?
    fi
  fi
  "${cmd[@]}"
}

do_mlflow() {
  # Install/enable the per-user MLflow tracking server unit and wait for health.
  local unit_dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
  mkdir -p "$unit_dir" "$ROOT/var/mlflow/artifacts"
  if [[ ! -x "$OPS_PY" ]]; then
    echo "ops python not found at $OPS_PY (create .venv-ops with mlflow; see AGENTS.md)" >&2
    return 1
  fi
  sed -e "s|@REPO_ROOT@|$ROOT|g" -e "s|@OPS_PY@|$OPS_PY|g" \
    "$ROOT/ops/systemd/roboeval-mlflow.service" > "$unit_dir/roboeval-mlflow.service"
  systemctl --user daemon-reload
  systemctl --user enable roboeval-mlflow.service >/dev/null 2>&1 || true
  systemctl --user restart roboeval-mlflow.service || return 1
  for _ in $(seq 1 60); do
    if curl -fsS -m 2 "$MLFLOW_URI/health" >/dev/null 2>&1; then
      echo "MLflow server healthy at $MLFLOW_URI (unit roboeval-mlflow.service)"
      return 0
    fi
    sleep 1
  done
  echo "MLflow server did not become healthy at $MLFLOW_URI" >&2
  journalctl --user -u roboeval-mlflow.service -n 20 --no-pager >&2 || true
  return 1
}

do_status() {
  echo "RUN=$RUN"
  for svc in trainer server collector sync_trainer sync_collector; do
    if is_running "$svc"; then echo "$svc: running pid $(cat "$(pid_file "$svc")")";
    else echo "$svc: stopped"; fi
  done
  echo "latest checkpoint: $(cat "$RUN/policies/LATEST" 2>/dev/null || echo none)"
  if [[ -f "$RUN/bc_gate.json" ]]; then
    echo "bc gate: $(tr -d '\n' < "$RUN/bc_gate.json" | cut -c1-240)"
  else
    echo "bc gate: none"
  fi
  if SERVER_URL="$SERVER_URL" "$TRAIN_PY" -c \
    "import os,urllib.request; print(urllib.request.urlopen(os.environ['SERVER_URL']+'/health', timeout=2).read().decode())" \
    2>/dev/null; then :; else echo "server health: unreachable at $SERVER_URL"; fi
  if curl -fsS -m 2 "$MLFLOW_TRACKING_URI/health" >/dev/null 2>&1; then
    echo "mlflow: healthy at $MLFLOW_TRACKING_URI"
  else
    echo "mlflow: unreachable at $MLFLOW_TRACKING_URI"
  fi
  local n_done
  n_done=$(find "$RUN/rollouts" -mindepth 2 -maxdepth 2 -name DONE 2>/dev/null | wc -l | tr -d ' ')
  local n_dirs
  n_dirs=$(find "$RUN/rollouts" -mindepth 1 -maxdepth 1 -type d -name 'round_*' 2>/dev/null | wc -l | tr -d ' ')
  echo "rollouts: $n_done complete / $n_dirs rounds"
  if [[ -f "$RUN/train_metrics.jsonl" ]]; then
    echo "last metric: $(tail -n 1 "$RUN/train_metrics.jsonl")"
  fi
  if [[ -f "$LOG_DIR/collect.log" ]]; then
    echo "last collect: $(grep -E 'wrote |ep [0-9]+|Traceback|error' "$LOG_DIR/collect.log" | tail -n 1 || true)"
  fi
}

do_logs() {
  local files=()
  for f in "$LOG_DIR/train.log" "$LOG_DIR/server.log" "$LOG_DIR/collect.log" "$LOG_DIR/collector_loop.log"; do
    [[ -f "$f" ]] && files+=("$f")
  done
  if [[ ${#files[@]} -eq 0 ]]; then echo "no logs under $LOG_DIR"; return 0; fi
  tail -n 50 -f "${files[@]}"
}

do_down() {
  stop_service sync_collector
  stop_service sync_trainer
  stop_service collector
  stop_service server
  stop_service trainer
}

do_gate() {
  local tag=""
  if [[ ${#ARGS[@]} -gt 0 && "${ARGS[0]}" != -* ]]; then tag="${ARGS[0]}"; ARGS=("${ARGS[@]:1}"); fi
  if ! is_running server; then do_serve; fi
  if is_running trainer && ps -p "$(cat "$(pid_file trainer)")" -o args= 2>/dev/null | grep -q -- '--bc-only'; then
    echo "WARNING: BC trainer still running; LATEST may change during gate eval." >&2
  fi
  local latest=""
  [[ -f "$RUN/policies/LATEST" ]] && latest="$(cat "$RUN/policies/LATEST")"
  if [[ -z "$tag" ]]; then tag="${latest:-step_latest}"; fi
  local saved=("${ARGS[@]}")
  ARGS=("$tag" "${saved[@]}")
  if ! do_eval; then
    ARGS=("${saved[@]}")
    echo "gate: eval failed; see $LOG_DIR/eval.log" >&2
    return 1
  fi
  ARGS=("${saved[@]}")
  local summary="$RUN/eval/$tag/summary.json"
  if [[ ! -f "$summary" ]]; then
    echo "gate: eval summary missing at $summary" >&2
    return 1
  fi
  if ! "$TRAIN_PY" - "$summary" "$RUN/bc_gate.json" "$tag" "$latest" "$BC_GATE_SUCCESS" "$BC_GATE_TP" "$RUN" <<'PY'
import json, sys, time
from collections import defaultdict
from pathlib import Path

summary_path, gate_path, tag, checkpoint, succ_thr, tp_thr, run_dir = sys.argv[1:8]
succ_thr, tp_thr = float(succ_thr), float(tp_thr)
data = json.loads(Path(summary_path).read_text())
by = defaultdict(list)
for ep in data.get("episodes", []):
    by[ep["family"]].append(ep)
families = {}
for fam in sorted(by):
    eps = by[fam]
    n = len(eps)
    families[fam] = {
        "n": n,
        "success": sum(bool(e["success"]) for e in eps) / n,
        "tp": sum(float(e.get("tp", 0.0) or 0.0) for e in eps) / n,
        "score": sum(float(e.get("score", 0.0) or 0.0) for e in eps) / n,
    }
if families:
    success = sum(v["success"] for v in families.values()) / len(families)
    tp = sum(v["tp"] for v in families.values()) / len(families)
    score = sum(v["score"] for v in families.values()) / len(families)
else:
    success = tp = score = 0.0
closed_ok = all(
    v["success"] >= succ_thr and v["tp"] >= tp_thr for v in families.values()
) if families else False
passed = bool(closed_ok and success >= succ_thr and tp >= tp_thr)
gate = {
    "passed": passed,
    "tag": tag,
    "checkpoint": checkpoint,
    "success": round(success, 4),
    "tp": round(tp, 4),
    "score": round(score, 4),
    "thresholds": {"success": succ_thr, "tp": tp_thr},
    "families": families,
    "time": time.time(),
}
Path(gate_path).write_text(json.dumps(gate, indent=1))
print(
    f"BC gate {'PASS' if gate['passed'] else 'FAIL'}: checkpoint={checkpoint} "
    f"success={gate['success']:.3f} (need {succ_thr:.2f}), "
    f"tp={gate['tp']:.3f} (need {tp_thr:.2f}), score={gate['score']:.3f}"
)
for fam, v in families.items():
    print(
        f"  {fam:26s} n={v['n']:3d} success={v['success']:.3f} "
        f"tp={v['tp']:.3f} score={v['score']:.3f}"
    )
try:
    from roboeval_sol.ops.tracking import parse_step_from_checkpoint, tracker_for_run_dir
    t = tracker_for_run_dir(run_dir, require_run_id=True, tags={
        "last_phase": "gate",
        "gate_passed": bool(gate["passed"]),
        "gate_checkpoint": checkpoint,
        "gate_tag": tag,
    })
    if t is not None:
        step = parse_step_from_checkpoint(checkpoint)
        gm = {"gate/passed": 1.0 if gate["passed"] else 0.0,
              "gate/success": gate["success"], "gate/tp": gate["tp"], "gate/score": gate["score"]}
        for fam, v in families.items():
            gm[f"gate/{fam}/success"] = v["success"]
            gm[f"gate/{fam}/tp"] = v["tp"]
        t.log_metrics(gm, step=step)
        t.log_artifact(gate_path, artifact_path=f"gate/{tag}")
        t.end()
except Exception as exc:  # noqa: BLE001
    print(f"mlflow gate tracking skipped: {exc}")
sys.exit(0 if gate["passed"] else 1)
PY
  then
    echo "BC gate failed; see $RUN/bc_gate.json and $summary" >&2
    return 1
  fi
}

case "$cmd" in
  help|-h|--help) usage ;;
  generate) do_generate "${ARGS[@]}" ;;
  train) do_train "${ARGS[@]}" ;;
  bc) do_bc ;;
  gate) do_gate ;;
  serve) do_serve "${ARGS[@]}" ;;
  collect) do_collect ;;
  scripted) do_scripted ;;
  loop) do_loop "${ARGS[@]}" ;;
  _collector_loop)
    start=1; rounds="$LOOP_ROUNDS"; sleep_s="$LOOP_SLEEP"; extra=()
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --start) start="$2"; shift 2 ;;
        --rounds) rounds="$2"; shift 2 ;;
        --sleep) sleep_s="$2"; shift 2 ;;
        *) extra+=("$1"); shift ;;
      esac
    done
    collector_loop_body "$start" "$rounds" "$sleep_s" "${extra[@]}" ;;
  up) do_up "${ARGS[@]}" ;;
  eval) do_eval ;;
  show|gui) do_gui "${ARGS[@]}" ;;
  status) do_status ;;
  logs) do_logs ;;
  down) do_down ;;
  mlflow) do_mlflow ;;
  ray) do_ray "${ARGS[@]}" ;;
  hf) do_hf "${ARGS[@]}" ;;
  sync-trainer) do_sync_daemon trainer "${ARGS[@]}" ;;
  sync-collector) do_sync_daemon collector "${ARGS[@]}" ;;
  *) echo "unknown command: $cmd" >&2; usage >&2; exit 2 ;;
esac
