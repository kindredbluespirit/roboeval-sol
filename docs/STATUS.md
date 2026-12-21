# Implementation status (`workstation-prod`)

Implemented phases 0–4 of the production single-workstation plan on the laptop
branch. Nothing has been run against real GPUs/systemd services here.

## Verified on the laptop

- `tests/test_ops_config.py` (17 tests): config defaults/precedence/env/CLI/task
  mapping/unknown-key validation, TOML serialization, manifest/resolved config,
  systemd unit + env rendering, controller wrapper, CLI dry-run/init, store
  merge/validation, collector task partitioning, MLflow SQLite tracking fallback.
- Existing CPU suites: `tests/test_data_pipeline.py`, `tests/test_rl.py`,
  `tests/test_smolvla_roboeval.py` (24 tests) still pass.
- `ruff check` clean on ops, modified scripts, data store/collate, new tests.
- `scripts/run.sh` compatibility shim routes to `python -m roboeval_sol.ops`.

## Not verified here (do on the workstation)

- Actual systemd --user unit execution/restart/linger behaviour.
- GPU pinning (GPU 0 trainer, GPU 1 server/render, 3090 untouched) and
  `MUJOCO_EGL_DEVICE_ID` behaviour for MuJoCo/EGL render workers.
- Real parallel collector execution (`--workers N`) with MuJoCo and policy server.
- End-to-end smoke run (`scripts/workstation_smoke.sh`), MLflow UI service,
  eval-service, hf-sync timer, retention/GC on real data sizes.

Follow `docs/RUNBOOK.md` "Workstation acceptance checklist".
