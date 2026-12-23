#!/usr/bin/env bash
# Generate one fresh scripted-data generation for the RL flywheel:
#   - plain-privileged scripted episodes on a reserved task seed block
#   - injected-hard-case episodes: one programmatic error, then scripted Retry
#     recovery from the error state (only complete/full-reward episodes stored).
# Stores land atomically under $STORES/<policy>_g<GGGG>_{plain,inject}; the
# trainer rescans --scripted-stores on refresh and picks them up automatically.
#
#   scripts/scripted_round.sh <run-dir> [--task LiftPot] [--plain N] [--inject M] [--gen G] [--overwrite]
# Env: STORES (default data/stores/tasks/<policy>), SIM_PY, TRAIN_PY, RUN.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ $# -lt 1 ]]; then
  echo "usage: scripts/scripted_round.sh <run-dir> [--task TASK] [--plain N] [--inject M] [--gen G]" >&2
  exit 2
fi
RUN="$1"; shift
TASK="LiftPot"; PLAIN=200; INJECT=100; GEN=""; OVERWRITE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --task) TASK="$2"; shift 2 ;;
    --task=*) TASK="${1#*=}"; shift ;;
    --plain) PLAIN="$2"; shift 2 ;;
    --plain=*) PLAIN="${1#*=}"; shift ;;
    --inject) INJECT="$2"; shift 2 ;;
    --inject=*) INJECT="${1#*=}"; shift ;;
    --gen) GEN="$2"; shift 2 ;;
    --gen=*) GEN="${1#*=}"; shift ;;
    --overwrite) OVERWRITE=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
case "$TASK" in
  LiftPot) POLICY=liftpot S0=73000000 FI=0 ;;
  LiftTray) POLICY=lifttray S0=74000000 FI=1 ;;
  StackTwoBlocks) POLICY=stack S0=71000000 FI=2 ;;
  StackSingleBookShelf) POLICY=shelfbook S0=77000000 FI=3 ;;
  CubeHandover) POLICY=cubehandover S0=75000000 FI=4 ;;
  PackBox) POLICY=packbox S0=70000000 FI=5 ;;
  PickSingleBookFromTable) POLICY=pickbook S0=76000000 FI=6 ;;
  RotateValve) POLICY=rotatevalve S0=72000000 FI=7 ;;
  *) echo "unknown task: $TASK" >&2; exit 2 ;;
esac
if [[ "$RUN" != /* ]]; then RUN="$ROOT/$RUN"; fi
STORES="${STORES:-$ROOT/data/stores/tasks/$POLICY}"
if [[ -z "${SIM_PY:-}" ]]; then
  if [[ -x "$ROOT/.venv-sim/bin/python" ]]; then SIM_PY="$ROOT/.venv-sim/bin/python"
  elif [[ -x "/home/user/unshared/robotics_root/RoboEval/.venv/bin/python" ]]; then
    SIM_PY="/home/user/unshared/robotics_root/RoboEval/.venv/bin/python"
  else
    echo "SIM_PY not found" >&2; exit 1
  fi
fi
mkdir -p "$RUN" "$STORES"
GENFILE="$RUN/scripted_generation"
if [[ -z "$GEN" ]]; then
  LAST=0
  [[ -f "$GENFILE" ]] && LAST="$(tr -dc '0-9' < "$GENFILE" || true)"
  GEN=$((10#${LAST:-0} + 1))
fi
TAG="$(printf 'g%04d' "$GEN")"
PLAIN_START=$((S0 + 200000 + GEN * 10000))
INJECT_START=$((120000000 + FI * 1000000 + GEN * 20000))
EXTRA=()
if [[ "$OVERWRITE" == "1" ]]; then EXTRA+=(--overwrite); fi
echo "$(date -Is) scripted round gen=$GEN task=$TASK policy=$POLICY plain=$PLAIN inject=$INJECT stores=$STORES"
if [[ "$PLAIN" -gt 0 ]]; then
  env PYTHONPATH="$ROOT/src" MUJOCO_GL=egl \
    "$SIM_PY" "$ROOT/scripts/generate_scripted_data.py" \
    --out "$STORES" --policies "$POLICY" --episodes "$PLAIN" \
    --seed0 "$PLAIN_START" --tag "${TAG}_plain" "${EXTRA[@]}"
fi
if [[ "$INJECT" -gt 0 ]]; then
  env PYTHONPATH="$ROOT/src" MUJOCO_GL=egl \
    "$SIM_PY" "$ROOT/scripts/generate_scripted_data.py" \
    --out "$STORES" --policies "$POLICY" --episodes "$INJECT" --inject \
    --seed0 "$INJECT_START" --tag "${TAG}_inject" "${EXTRA[@]}"
fi
echo "$GEN" > "$GENFILE"
echo "$(date -Is) scripted round gen=$GEN complete"
