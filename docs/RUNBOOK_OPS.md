# Ops runbook (prod-ops-v2, staging)

Single-workstation setup: `systemd --user` supervision, local MLflow tracking
(SQLite backend), typed TOML/env/CLI config, provenance manifests, opt-in
trainer tracking, and SIGTERM final checkpoint save.

This branch is being staged in the sibling worktree `../roboeval-sol-ops`; the
primary checkout and its legacy `scripts/run.sh` / active runs are untouched.
`scripts/run_prod.sh` is the new CLI entry point while the legacy wrapper
remains available for compatibility. Do not install units pointing at this
worktree and use them against the primary checkout's live runs.

## Environments

- Ops CLI/MLflow: `.venv-ops` (lightweight, currently `mlflow` + `pytest`).
- Training policy: `paths.train_py` (default `../lam/.venv/bin/python` or root
  `.venv`). For trainer MLflow logging the training interpreter needs `mlflow`
  installed too; otherwise tracking degrades with a warning and local jsonl
  metrics still work.
- Simulator: `paths.sim_py` (default RoboEval sim venv or root `.venv-sim`).

Override paths via `configs/runs/<name>.toml` or `TRAIN_PY`, `SIM_PY`,
`OPS_PY`, `RBE_RUNS_DIR`.

## One-time workstation bootstrap (when ready to cut over)

```bash
loginctl enable-linger "$USER"
scripts/run_prod.sh install
systemctl --user enable --now roboeval-mlflow.service   # optional UI/API
```

Unit templates live in `ops/systemd/`. They render the active repo root plus
`TRAIN_PY`/`SIM_PY`/`OPS_PY` paths at install time; re-run `install` if those
move. Test installs can use `--unit-dir /tmp/... --dry-run` without touching
live systemd state.

## Commands

```bash
# BC finetune (systemd trainer on GPU 0 + server on GPU 1; returns after server health)
RESUME_FROM=runs/liftpot_bc/policies/step_050000 LR=5e-6 BC_DECAY_STEPS=0 \
BC_STEPS=90000 TRAIN_STEPS=90000 SAVE_EVERY=1000 \
  scripts/run_prod.sh bc --task LiftPot --run runs/liftpot_bc_2k

scripts/run_prod.sh status --task LiftPot --run runs/liftpot_bc_2k
scripts/run_prod.sh logs --task LiftPot --run runs/liftpot_bc_2k
scripts/run_prod.sh gate --task LiftPot --run runs/liftpot_bc_2k
scripts/run_prod.sh eval --task LiftPot --run runs/liftpot_bc_2k [TAG]
scripts/run_prod.sh down --task LiftPot --run runs/liftpot_bc_2k

# Debug foreground modes (no systemd):
scripts/run_prod.sh bc --fg --run NAME
scripts/run_prod.sh train --fg --run NAME
scripts/run_prod.sh serve --fg --run NAME
```

Config values can be set in `configs/runs/<name>.toml` (`scripts/run_prod.sh
init --run NAME`), environment variables matching the historical
`scripts/run.sh` names, or CLI flags (`--steps`, `--dry-run`, etc.). Runtime
overrides are persisted under `<run>/ops/overrides.json` so systemd roles
resolve the same effective config.

## Run layout

```
runs/<name>/
  manifest.json             git sha/branch/dirty, packages, resolved config
  config.resolved.toml      effective config (also logged to MLflow params)
  mlflow_run_id             persisted MLflow run id (trainer + eval/gate share it)
  train_metrics.jsonl       local metrics mirror (now includes new_steps/steps_per_s)
  ops/{trainer,server,collector}.env, overrides.json, *.args
  policies/step_XXXXXX/ + LATEST
  rollouts/round_NNNN/
  eval/<tag>/summary.json
  bc_gate.json
```

## Notes / current limits

- Tracking is off unless `--mlflow-uri`/`MLFLOW_TRACKING_URI` or
  `RBE_TRACKING=1` is set (new CLI wires it from config, default on).
- `gc` cleans tmp dirs and old checkpoints/rollouts; store `validate` and
  parallel shard-collector support from `workstation-prod` are not ported yet.
- Trainer checkpoints still save policy + norm stats + step only; optimizer
  state/RNG checkpointing is a pending resume-fidelity item.
- Legacy `scripts/run.sh` stays in place until the new CLI passes a
  disposable GPU/systemd smoke run on the workstation.
