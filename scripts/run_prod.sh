#!/usr/bin/env bash
# Production ops CLI wrapper (worktree / cutover staging).
#
# Mirrors the legacy scripts/run.sh verbs plus:
#   scripts/run_prod.sh install            # render/install systemd --user units
#   scripts/run_prod.sh init --run NAME    # write configs/runs/NAME.toml
#   scripts/run_prod.sh bc --run NAME      # BC trainer (systemd) + server
#   scripts/run_prod.sh gate --run NAME    # held-out eval on LATEST + BC gate
#   scripts/run_prod.sh up --run NAME      # RL trainer/server/collector (needs gate)
#   scripts/run_prod.sh status|logs|down --run NAME
#
# Settings resolve from configs/runs/<name>.toml, env vars, and CLI flags.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -z "${OPS_PY:-}" ]]; then
  for cand in "$ROOT/.venv-ops/bin/python" "$ROOT/.venv/bin/python" "$ROOT/../lam/.venv/bin/python"; do
    if [[ -x "$cand" ]]; then OPS_PY="$cand"; break; fi
  done
fi
if [[ -z "${OPS_PY:-}" || ! -x "$OPS_PY" ]]; then
  echo "no python found for ops CLI (create .venv-ops or set OPS_PY)" >&2
  exit 1
fi

export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
exec "$OPS_PY" -m roboeval_sol.ops "$@"
