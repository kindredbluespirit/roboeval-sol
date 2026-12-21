# RoboEval production runbook (single workstation)

Target: one Linux workstation with two RTX A4500 GPUs (`CUDA_VISIBLE_DEVICES=0` trainer,
`1` server/render; avoid the 3090). Services are supervised by `systemd --user`;
metrics/artifacts go to a local MLflow server (SQLite backend); rollouts and
checkpoints move through the existing run directory + `DONE`/`LATEST` markers.

## Layout

```
configs/runs/<name>.toml         optional per-run config (CLI/env override it)
ops/systemd/*.service|.timer     template units rendered by `scripts/run.sh install`
src/roboeval_sol/ops/            config, provenance, tracking, systemd, CLI
runs/<name>/
  manifest.json                  git sha/branch/dirty, packages, resolved config
  config.resolved.toml           effective config (also MLflow params)
  mlflow_run_id                  persisted MLflow run id (trainer + eval share it)
  train_metrics.jsonl            local mirror of training metrics
  ops/{trainer,server,collector}.env + overrides.json + *.args
  policies/step_XXXXXX/ + LATEST atomic checkpoint pointer
  rollouts/round_NNNN/           start + DONE marker, summary.json, merged shard store
  eval/<tag>/                    held-out eval store + summary.json
  logs/                          created for compatibility (service logs are in journald)
var/mlflow/                      SQLite DB + artifact root (gitignored via var? keep local)
```

## One-time workstation bootstrap

```bash
# 1. Envs (keep sim venv free of torch/lerobot/mlflow)
uv sync --extra train --extra ops        # creates/updates .venv with torch/lerobot/mlflow
# create .venv-sim with Python 3.10, MuJoCo 3.3.3, numpy 1.26, editable worlds/RoboEval
# (same procedure as before; see AGENTS.md)

# 2. Let user services survive logout/reboot
loginctl enable-linger "$USER"

# 3. Install/refresh systemd --user units (renders repo root + venv python paths)
scripts/run.sh install
systemctl --user enable --now roboeval-mlflow.service   # optional UI/local server

# 4. Verify versions/tests
.venv/bin/ruff check src tests scripts
PYTHONPATH=$PWD/src .venv/bin/python -m pytest tests/test_ops_config.py tests/test_data_pipeline.py tests/test_rl.py tests/test_smolvla_roboeval.py -q
```

GPU pinning lives in `gpus.train`, `gpus.serve`, `gpus.collect` (default `0`/`1`/`1`).
The collector unit exports `MUJOCO_GL=egl` and, if `collect.egl_device` is set,
`MUJOCO_EGL_DEVICE_ID`. Verify on the workstation that rendering does not grab
GPU 0 or the 3090; adjust `collect.egl_device` or `gpus.collect`.

## Daily commands

```bash
# single-task run (isolated run/store defaults)
scripts/run.sh init --run liftpot                      # optional editable config
scripts/run.sh up --task LiftPot --rounds 100          # generate if needed, start all units
scripts/run.sh status --task LiftPot
scripts/run.sh logs --task LiftPot                     # journalctl --user -f (trainer/server/collector)
scripts/run.sh eval --task LiftPot [TAG]               # held-out eval on the running server
scripts/run.sh down --task LiftPot [--all]             # stop units (--all also stops mlflow)

# foreground debugging (no systemd)
scripts/run.sh train --run liftpot --fg --lr 1e-4
scripts/run.sh serve --run liftpot --fg
scripts/run.sh loop --run liftpot --fg --rounds 3 --sleep 5
scripts/run.sh collect --run liftpot 7
scripts/run.sh generate --run liftpot --force

# data hygiene
scripts/run.sh validate --run liftpot
scripts/run.sh gc --run liftpot --keep-checkpoints 5 --keep-rollouts 50 --dry-run
```

All old environment variables (e.g. `TRAIN_STEPS=..., EPISODES=..., COLLECT_EPISODES=...,
TRAIN_GPU=..., COLLECT_WORKERS=...`) still work and override config files; CLI flags
(`--rounds`, `--steps`, `--episodes`, `--no-mlflow`) override env. Runtime overrides are
persisted to `runs/<name>/ops/overrides.json` so systemd roles see the same config.

## Services and recovery

| unit | role | restart behaviour |
|---|---|---|
| `roboeval-trainer@<run>.service` | RECAP trainer on GPU 0, always `--resume`; logs MLflow; atomic checkpoints; SIGTERM saves final checkpoint | on-failure |
| `roboeval-server@<run>.service` | policy HTTP on `127.0.0.1:PORT`; reloads `LATEST`; `/health` JSON; SIGTERM graceful | on-failure |
| `roboeval-collector@<run>.service` | Python rollout-round loop; `--workers` parallel shard collection + atomic merge; `DONE` only after complete round | on-failure |
| `roboeval-mlflow.service` | MLflow UI/API `127.0.0.1:5000`, SQLite `var/mlflow/mlflow.db` | on-failure |
| `roboeval-eval@<run>.service` | one-shot held-out eval via `systemctl --user start roboeval-eval@<run>` | oneshot |
| `roboeval-hf-sync@<run>.timer` | optional 30-min `hf-backup` (push policy + rollouts to bucket) | timer |

Useful:

```bash
systemctl --user status 'roboeval-*@liftpot.service'
journalctl --user -u roboeval-trainer@liftpot.service -f
systemctl --user restart roboeval-collector@liftpot.service
```

MLflow UI from a laptop: `ssh -L 5000:127.0.0.1:5000 workstation` then open
`http://127.0.0.1:5000`. The MLflow server binds localhost only.

## Failure / operations notes

- **Trainer crashes / reboot**: systemd restarts the unit; `train.py --resume` loads
  `policies/LATEST`. A SIGTERM (systemctl stop/down) lets the trainer finish the current
  step, save+publish a checkpoint, then exit cleanly (180s stop timeout).
- **Bad checkpoint**: checkpoint directories are written to `step_XXXXXX.tmp` and renamed;
  `LATEST` is atomic; the server swaps policies only after a successful load.
- **Collector worker crash**: shard dirs live under `<round>.shards/`; a failed worker
  means no merged store and no `DONE`; the next run re-collects with `--overwrite`.
  `gc` removes stale `*.shards` / `*.merging` / `*.tmp` dirs.
- **Partial round**: rounds without `DONE` are ignored by the trainer; `scripts/run.sh
  collect <idx>` re-collects (passes `--overwrite`).
- **Disk pressure**: `scripts/run.sh status` prints run/rollouts size; `gc` prunes old
  checkpoints/rollouts. Keep the current `LATEST` checkpoint always (gc protects it).
- **HF bucket backup**: optional, not in the critical path. Configure `hf.*` /
  `RBE_BUCKET` and use `scripts/run.sh hf-backup` or enable the timer:
  `systemctl --user enable --now roboeval-hf-sync@<run>.timer`. Legacy daemons remain
  available in foreground via `hf-daemon --role trainer|collector`.

## Workstation acceptance checklist

Run these on the workstation (not the laptop) before a long run:

1. `scripts/run.sh install` succeeded; `systemctl --user daemon-reload` clean.
2. `scripts/run.sh up --task LiftPot --rounds 1 --generate` with small env overrides
   (`EPISODES=2 TRAIN_STEPS=10 SAVE_EVERY=10 LOG_EVERY=1 COLLECT_EPISODES=1
   ROLLOUTS_PER_SEED=1 COLLECT_WORKERS=2 EVAL_EPISODES=1`) completes.
3. `scripts/run.sh status --task LiftPot` shows all units active, server `/health` JSON,
   latest checkpoint, completed rollout round, and last metric line.
4. MLflow UI shows params/metrics/artifact for the run; eval metrics appear after
   `scripts/run.sh eval --task LiftPot`.
5. `nvidia-smi` / process check confirms trainer on GPU 0, server + render workers on
   GPU 1, 3090 untouched; benchmark `COLLECT_WORKERS=1,2,4` for render throughput.
6. `scripts/run.sh down --task LiftPot` stops run units cleanly; trainer logs final
   checkpoint save.
7. `scripts/workstation_smoke.sh` passes end-to-end on a disposable run name.
