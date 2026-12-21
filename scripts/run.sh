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
NOISE="${NOISE:-0.01}"
CHUNK_EXEC="${CHUNK_EXEC:-5}"
EVAL_EPISODES="${EVAL_EPISODES:-10}"
EVAL_SEED_BASE="${EVAL_SEED_BASE:-2000000}"
BATCH_SIZE="${BATCH_SIZE:-4}"
LR="${LR:-5e-5}"
TRAIN_STEPS="${TRAIN_STEPS:-30000}"
SAVE_EVERY="${SAVE_EVERY:-1000}"
LOG_EVERY="${LOG_EVERY:-10}"
REFRESH_EVERY="${REFRESH_EVERY:-20}"
TRAIN_GPU="${TRAIN_GPU:-0}"
SERVE_GPU="${SERVE_GPU:-1}"
LOOP_ROUNDS="${LOOP_ROUNDS:-100}"
LOOP_SLEEP="${LOOP_SLEEP:-30}"
SERVER_URL="${SERVER_URL:-http://127.0.0.1:${PORT}}"
BUCKET="${RBE_BUCKET:-kindredbluespirit/roboeval-sol-run}"
SYNC_INTERVAL="${SYNC_INTERVAL:-30}"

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
export COLLECT_EPISODES ROLLOUTS_PER_SEED NOISE CHUNK_EXEC EVAL_EPISODES EVAL_SEED_BASE BATCH_SIZE LR TRAIN_STEPS
export TASK
export SAVE_EVERY LOG_EVERY REFRESH_EVERY TRAIN_GPU SERVE_GPU LOOP_ROUNDS LOOP_SLEEP SERVER_URL
export BUCKET SYNC_INTERVAL
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TRAIN_PY SIM_PY PYTHONPATH="$ROOT/src"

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

Single-task runs:
  scripts/run.sh up --task LiftPot --rounds 100
  -> defaults RUN=runs/liftpot, STORES=data/stores/tasks/liftpot,
     FAMILIES=LiftPot, POLICIES=liftpot (task-isolated stores/data)

Eval a checkpoint while the server is running:
  scripts/run.sh eval --task LiftPot [TAG]

Commands:
  generate [--force] [args]   generate scripted stores into \$STORES (default $STORES)
  train [--fg] [args]         launch trainer on GPU $TRAIN_GPU in the background (or --fg)
  serve [--fg] [args]         launch policy server on GPU $SERVE_GPU (or --fg)
  collect [ROUND] [args]      collect one rollout round (default next free round)
  loop [--rounds N] [--start N] [--fg] [args]
                              continuously collect rollout rounds
  up [--generate] [--rounds N]
                              generate (if needed), then start trainer, server, collector loop
  eval [TAG] [extra collect args]
                              held-out policy eval on the current server (success/tp/score per family)
  status                      show pids, latest checkpoint, server health, rollout count
  logs                        tail all logs
  down                        stop trainer, server, collector loop and sync daemons
  hf <hf_sync args>           run scripts/hf_sync.py for this run (bucket sync / publish)
  sync-trainer [--fg] [args]  background hf_sync trainer daemon (push policies, pull rollouts)
  sync-collector [--fg] [args]
                              background hf_sync collector daemon (pull policy, push rollouts)

Environment overrides (defaults):
  RUN=runs/run1 STORES=data/stores/scripted PORT=8765
  TRAIN_GPU=0 SERVE_GPU=1 BATCH_SIZE=4 LR=5e-5 TRAIN_STEPS=30000
  EPISODES=200 RESOLUTION=256 COLLECT_EPISODES=4 ROLLOUTS_PER_SEED=2
  NOISE=0.01 CHUNK_EXEC=5 EVAL_EPISODES=10 EVAL_SEED_BASE=2000000 CAMERAS="$CAMERAS"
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
  if [[ $FG -eq 1 ]]; then
    log_section "$LOG_DIR/train.log" "train (fg)"
    env PYTHONPATH="$ROOT/src" CUDA_VISIBLE_DEVICES="$TRAIN_GPU" "$TRAIN_PY" "$ROOT/scripts/train.py" \
      --run "$RUN" --scripted-stores "$STORES" --rollout-dir "$RUN/rollouts" \
      --steps "$TRAIN_STEPS" --batch-size "$BATCH_SIZE" --lr "$LR" --device cuda:0 \
      --save-every "$SAVE_EVERY" --log-every "$LOG_EVERY" --refresh-every "$REFRESH_EVERY" \
      --resume "$@" 2>&1 | tee -a "$LOG_DIR/train.log"
    return
  fi
  if is_running trainer; then echo "trainer already running (pid $(cat "$(pid_file trainer)"))"; return 0; fi
  log_section "$LOG_DIR/train.log" "train"
  nohup env PYTHONPATH="$ROOT/src" CUDA_VISIBLE_DEVICES="$TRAIN_GPU" "$TRAIN_PY" "$ROOT/scripts/train.py" \
    --run "$RUN" --scripted-stores "$STORES" --rollout-dir "$RUN/rollouts" \
    --steps "$TRAIN_STEPS" --batch-size "$BATCH_SIZE" --lr "$LR" --device cuda:0 \
    --save-every "$SAVE_EVERY" --log-every "$LOG_EVERY" --refresh-every "$REFRESH_EVERY" \
    --resume "$@" >> "$LOG_DIR/train.log" 2>&1 < /dev/null &
  echo $! > "$(pid_file trainer)"
  echo "started trainer pid $! -> $LOG_DIR/train.log"
}

do_serve() {
  if [[ $FG -eq 1 ]]; then
    log_section "$LOG_DIR/server.log" "serve (fg)"
    env PYTHONPATH="$ROOT/src" CUDA_VISIBLE_DEVICES="$SERVE_GPU" "$TRAIN_PY" "$ROOT/scripts/serve_policy.py" \
      --run "$RUN" --port "$PORT" --device cuda:0 "$@" 2>&1 | tee -a "$LOG_DIR/server.log"
    return
  fi
  if is_running server; then echo "server already running (pid $(cat "$(pid_file server)"))"; wait_health 30 || true; return 0; fi
  log_section "$LOG_DIR/server.log" "serve"
  nohup env PYTHONPATH="$ROOT/src" CUDA_VISIBLE_DEVICES="$SERVE_GPU" "$TRAIN_PY" "$ROOT/scripts/serve_policy.py" \
    --run "$RUN" --port "$PORT" --device cuda:0 "$@" >> "$LOG_DIR/server.log" 2>&1 < /dev/null &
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
    env PYTHONPATH="$ROOT/src" MUJOCO_GL=egl "$SIM_PY" "$ROOT/scripts/collect_rollouts.py"
    --server "$SERVER_URL" --out "$out"
    --families "${FAMILY_ARR[@]}"
    --episodes-per-family "$COLLECT_EPISODES" --rollouts-per-seed "$ROLLOUTS_PER_SEED"
    --seed-base "$seed_base" --noise "$NOISE"
    --cameras "${CAMERA_ARR[@]}" --resolution "$RESOLUTION" --chunk-exec "$CHUNK_EXEC"
  )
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

do_up() {
  local gen=0 rounds="$LOOP_ROUNDS"
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --generate) gen=1; shift ;;
      --rounds) rounds="$2"; shift 2 ;;
      *) echo "up: unknown option $1" >&2; return 2 ;;
    esac
  done
  if [[ $gen -eq 1 || ! -d "$STORES" ]] || ! compgen -G "$STORES/*/meta.json" >/dev/null; then
    do_generate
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
  local out="$RUN/eval/$tag"
  local cmd=(
    env PYTHONPATH="$ROOT/src" MUJOCO_GL=egl "$SIM_PY" "$ROOT/scripts/collect_rollouts.py"
    --server "$SERVER_URL" --out "$out"
    --families "${FAMILY_ARR[@]}"
    --episodes-per-family "$EVAL_EPISODES" --rollouts-per-seed 1
    --seed-base "$EVAL_SEED_BASE" --noise 0
    --cameras "${CAMERA_ARR[@]}" --resolution "$RESOLUTION" --chunk-exec "$CHUNK_EXEC"
    --overwrite
  )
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

do_status() {
  echo "RUN=$RUN"
  for svc in trainer server collector sync_trainer sync_collector; do
    if is_running "$svc"; then echo "$svc: running pid $(cat "$(pid_file "$svc")")";
    else echo "$svc: stopped"; fi
  done
  echo "latest checkpoint: $(cat "$RUN/policies/LATEST" 2>/dev/null || echo none)"
  if SERVER_URL="$SERVER_URL" "$TRAIN_PY" -c \
    "import os,urllib.request; print(urllib.request.urlopen(os.environ['SERVER_URL']+'/health', timeout=2).read().decode())" \
    2>/dev/null; then :; else echo "server health: unreachable at $SERVER_URL"; fi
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

case "$cmd" in
  help|-h|--help) usage ;;
  generate) do_generate "${ARGS[@]}" ;;
  train) do_train "${ARGS[@]}" ;;
  serve) do_serve "${ARGS[@]}" ;;
  collect) do_collect ;;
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
  status) do_status ;;
  logs) do_logs ;;
  down) do_down ;;
  hf) do_hf "${ARGS[@]}" ;;
  sync-trainer) do_sync_daemon trainer "${ARGS[@]}" ;;
  sync-collector) do_sync_daemon collector "${ARGS[@]}" ;;
  *) echo "unknown command: $cmd" >&2; usage >&2; exit 2 ;;
esac
