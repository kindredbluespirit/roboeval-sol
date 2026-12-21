#!/usr/bin/env bash
# End-to-end workstation smoke test (disposable run name).
# Requires: .venv + .venv-sim, systemd --user, GPUs (see docs/RUNBOOK.md).
#
#   scripts/workstation_smoke.sh [RUN_NAME]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_NAME="${1:-smoke_$(date +%Y%m%d_%H%M%S)}"
RUN_DIR="$ROOT/runs/$RUN_NAME"

if [[ -e "$RUN_DIR" ]]; then
  echo "refusing: $RUN_DIR already exists" >&2
  exit 2
fi

export EPISODES=2
export TRAIN_STEPS=10
export BATCH_SIZE=1
export SAVE_EVERY=10
export LOG_EVERY=1
export REFRESH_EVERY=5
export COLLECT_EPISODES=1
export ROLLOUTS_PER_SEED=1
export COLLECT_WORKERS=2
export EVAL_EPISODES=1
export LOOP_ROUNDS=1
export LOOP_SLEEP=2

cleanup() {
  "$ROOT/scripts/run.sh" down --run "$RUN_NAME" --all >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "== install units =="
"$ROOT/scripts/run.sh" install

echo "== up (task=LiftPot) =="
"$ROOT/scripts/run.sh" up --task LiftPot --run "$RUN_NAME" --generate --rounds 1 --timeout 900

echo "== wait for a completed rollout round =="
for i in $(seq 1 600); do
  if compgen -G "$RUN_DIR/rollouts/round_*/DONE" >/dev/null; then break; fi
  sleep 1
  if [[ "$i" == 600 ]]; then echo "no completed rollout round" >&2; exit 1; fi
done

echo "== status =="
"$ROOT/scripts/run.sh" status --task LiftPot --run "$RUN_NAME"

echo "== eval =="
"$ROOT/scripts/run.sh" eval --task LiftPot --run "$RUN_NAME" smoke_eval

echo "== validate =="
"$ROOT/scripts/run.sh" validate --task LiftPot --run "$RUN_NAME"

echo "== MLflow runs =="
"$ROOT/.venv/bin/python" - "$ROOT/var/mlflow/mlflow.db" <<'PY'
import sys
from mlflow.tracking import MlflowClient
c = MlflowClient(tracking_uri="sqlite:///" + sys.argv[1])
runs = c.search_runs(experiment_ids=["0"], max_results=5)
print(f"found {len(runs)} MLflow run(s)")
for r in runs[:3]:
    print(" ", r.info.run_name, r.info.run_id, len(r.data.metrics), "metrics")
PY

echo "smoke OK (run=$RUN_NAME)"
