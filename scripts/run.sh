#!/usr/bin/env bash
# Compatibility wrapper around `python -m roboeval_sol.ops` (production CLI).
#
# Services are now supervised by systemd --user (see docs/RUNBOOK.md); the
# former nohup/pidfile implementation has been replaced. All previous verbs
# still work:
#
#   scripts/run.sh install                 # render/install systemd user units
#   scripts/run.sh up [--task LiftPot] [--rounds N] [--generate]
#   scripts/run.sh status | logs | down
#   scripts/run.sh train/serve/loop        # systemd start (or --fg foreground)
#   scripts/run.sh collect [ROUND]         # one foreground rollout round
#   scripts/run.sh generate | eval | gc | validate | init | hf ...
#
# Settings are resolved from configs/runs/<run>.toml, environment variables and
# CLI flags; see `python -m roboeval_sol.ops <cmd> --help` and docs/RUNBOOK.md.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -z "${TRAIN_PY:-}" ]]; then
  if [[ -x "$ROOT/.venv/bin/python" ]]; then
    TRAIN_PY="$ROOT/.venv/bin/python"
  elif [[ -x "$ROOT/../lam/.venv/bin/python" ]]; then
    TRAIN_PY="$ROOT/../lam/.venv/bin/python"
  else
    TRAIN_PY="$ROOT/.venv/bin/python"
  fi
fi

export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"

exec "$TRAIN_PY" -m roboeval_sol.ops "$@"
