# AGENTS.md — roboeval-sol

## Working efficiently (minimize exploration tokens)

- **AGENTS.md is the shared state manager across sessions.** Start by reading LIVE
  STATUS/NEXT STEPS and checking any background pids/logs/commands it names. After every
  action/state change (launch/stop/finish of uploads/training, checkpoint, eval result,
  decision, next plan), update LIVE STATUS/NEXT STEPS here and commit+push. Never duplicate
  or kill another session's named job unless the user asks; record enough (path, pid file,
  log, command, status/outcome) that a different session can resume safely. Next sessions
  rely on this file, not re-exploration or conversation memory.
- Read this LIVE STATUS first; trust recorded findings. Do **not** re-explore the repo,
  old runs, or file layouts for simple tasks — only inspect what the current task needs.
- Use targeted commands (`rg -n`, `sed -n 'A,Bp'`, `head/tail`, small Python summaries)
  instead of dumping whole files, logs, or hundreds of metric lines.
- Batch independent read-only checks in one shell call; avoid broad `find`/`du` over
  `runs/` and never read old run logs unless debugging that run.
- Prefer the existing wrapper (`scripts/run.sh ...`) and the commands already recorded
  below over rediscovering the pipeline.
- Report the result/plan directly; keep intermediate tool output minimal.

## LIVE STATUS / NEXT STEPS — prod-ops-v2 worktree (2026-12-22)

**This branch (`prod-ops-v2`) is checked out in sibling worktree `../roboeval-sol-ops`.**
The primary checkout (`../roboeval-sol`, branch `data-training-pipeline`) is untouched
and hosts the active `runs/liftpot_bc_2k` BC finetune + policy server; do NOT edit or
switch branches in the primary checkout for ops work. This worktree has no `data/` or
`runs/` (gitignored); point config paths at the primary checkout or use disposable smoke
dirs.

- **Phase 1 DONE:** `src/roboeval_sol/ops/{config,provenance,tracking}.py` ported and
  adapted to current pipeline semantics (BC_STEPS/BC_ONLY/RESUME_FROM/BC_DECAY_STEPS/
  decay sentinels, gate thresholds, rollout window/decay). `scripts/train.py` gains
  opt-in tracking/provenance flags (`--mlflow-uri`, `--mlflow-artifact-root`,
  `--mlflow-experiment`, `--config-snapshot`, `--manifest`, `--no-tracking`), logs
  throughput (`train/steps_per_s`, `progress/new_steps`), and saves a final checkpoint
  on SIGTERM/SIGINT. All tracking is off by default so legacy runs are unchanged.
- Local ops venv: `.venv-ops` (gitignored; mlflow + pytest). Tests:
  `PYTHONPATH=$PWD/src .venv-ops/bin/python -m pytest tests/test_ops_config.py -q`
  -> 11 passed (includes real MLflow SQLite run resume).
- **Phase 2 DONE (CPU-only):** `roboeval_sol.ops.cli` + `systemd.py` +
  `ops/systemd/*` templates ported and adapted: new `bc` and `gate` commands,
  `up` refuses RL without passing `bc_gate.json` unless `REQUIRE_BC_GATE=0`,
  trainer argv includes current beta/warmup/decay/resume-from/BC flags, `ops_py`
  path added for MLflow/eval units, persisted effective config in
  `<run>/ops/overrides.json` auto-loaded by later CLI commands, docs in
  `docs/RUNBOOK_OPS.md`, wrapper `scripts/run_prod.sh` (legacy `scripts/run.sh`
  untouched). `gc`/`hf` remain; store `validate` + parallel collector not ported.
  Tests: ops 18 pass + existing 26 pass; dry-run CLI confirmed.
- **Next:** GPU/systemd smoke on disposable run (`ops_smoke`, tiny data/port,
  distinct run dir) once BC completes/GPUs free; then optimizer/RNG checkpoint
  fidelity + DataLoader throughput (`num_workers`) profiling; cutover by merging
  into `data-training-pipeline` without disturbing live runs.

## LIVE STATUS / NEXT STEPS — primary checkout `data-training-pipeline` (2026-12-21 22:05 EST)

**TWO background jobs RUNNING — do not start duplicate copies.**
- **Scripted data generation (THIS session, started 2026-12-21 23:02 EST)**:
  wrapper `/tmp/opencode/run_generate_seeds1000.sh` (pid in `/tmp/opencode/gen_seeds1000.pid`,
  `536147`), log `/tmp/opencode/gen_seeds1000.log`. Generates 1000 NEW LiftPot
  scripted eps seeds 1000–1999 into `data/stores/tasks/liftpot/_extra_tmp`, checks
  1000/1000 success, then moves store to
  `data/stores/tasks/liftpot/liftpot_seeds1000` (summary ->
  `data/stores/tasks/liftpot/summary_seeds1000.json`). Marker `GEN_SEEDS1000_DONE`
  in log. ETA ~23:30 EST (~28 min; first episodes ~1.7 s each). Does NOT touch old
  store, archive stage, or old run checkpoints.
- **Archive cleanup (OTHER session, still running)**: wrapper
  `/tmp/opencode/run_archive_cleanup.sh` (pid `/tmp/opencode/archive_cleanup.pid`),
  log `runs/archive_cleanup.log`; uploads **381 GB / 6,362 files** to
  `hf://buckets/kindredbluespirit/roboeval-sol-run/archive/...`; manifest
  `runs/_archive_stage/archive/_MANIFEST.json`; progress at 23:00: ~136 GB /
  3001 files; ETA hours. Do not delete/modify `runs/_archive_stage`.
- When sync finishes the script auto-verifies every remote path + size against the
  manifest, then deletes local originals + stage and prints `ARCHIVE_VERIFIED_AND_CLEANED`.
  Nothing is deleted before verification.
- Status check:
  ```bash
  tail -5 runs/archive_cleanup.log
  hf buckets info kindredbluespirit/roboeval-sol-run
  ps -p "$(cat /tmp/opencode/archive_cleanup.pid 2>/dev/null)"
  ```
- If upload dies before the marker: verify `runs/_archive_stage/archive` still exists,
  rerun `hf buckets sync runs/_archive_stage/archive hf://buckets/kindredbluespirit/roboeval-sol-run/archive --format quiet`
  then `python3 /tmp/opencode/verify_and_delete_archive.py` (never rerun
  `build_archive_stage.py` while stage is needed).
- Archiving/deleting: `runs/liftpot`, `runs/liftpot_v2`, `runs/run1`, `runs/packbox`,
  `runs/liftpot_bc/policies_degraded_lrjump`, `.../eval_degraded_lrjump`,
  `data/stores/scripted`, and all BC `policies/step_*` except `step_030000` & `step_050000`.
- **Keep locally**: `runs/liftpot_bc/policies/step_030000`, `step_050000` (LATEST),
  `runs/liftpot_bc/eval*`, metrics/logs, `data/stores/tasks/liftpot/liftpot` (1000 eps).

### Next tasks after archive cleaning is verified

1. **Generate 1000 NEW LiftPot scripted episodes** (seeds 1000–1999), keeping existing 1000:
   RUNNING via `/tmp/opencode/run_generate_seeds1000.sh` (see above; expected output
   `data/stores/tasks/liftpot/liftpot_seeds1000`; verify `GEN_SEEDS1000_DONE` and
   `summary_seeds1000.json` 1000/1000 success). `list_stores` on
   `data/stores/tasks/liftpot` discovers both sibling stores = 2000 episodes /
   ~155k frames.
2. **Fine-tune current policy on combined 2000 eps / ~155k frames**, new run dir, resuming
   from the learned checkpoint (never vanilla SmolVLM2). Verified in code: both sibling
   stores are auto-discovered by `list_stores`; on `--resume-from`, norm stats load
   from the old checkpoint (not recomputed), so resume is compatible. Launch:
   `RESUME_FROM=runs/liftpot_bc/policies/step_050000 LR=5e-6 BC_DECAY_STEPS=0
   BC_STEPS=90000 TRAIN_STEPS=90000 SAVE_EVERY=1000 scripts/run.sh bc --task LiftPot
   --run runs/liftpot_bc_2k` (absolute steps 50k->90k = 40k new steps ~1 epoch,
   ~2.5+ h; checkpoints ~1.9 GB each -> ~76 GB; 890 GB free). Old command generic form:
   ```bash
   RESUME_FROM=runs/liftpot_bc/policies/step_050000 \
   LR=5e-6 BC_DECAY_STEPS=0 BC_STEPS=90000 TRAIN_STEPS=90000 SAVE_EVERY=1000 \
     scripts/run.sh bc --task LiftPot --run runs/liftpot_bc_2k
   ```
   `BC_STEPS`/`--steps` are absolute optimizer steps: checkpoint STEP=50000 -> target 90000 =
   40k new steps (~1 epoch over 2000 eps, ~2.5+ h). Keep **constant low LR 5e-6**; a cosine
   restart jump to ~4e-5 previously collapsed success 40% -> 0%. Monitor 10k-window loss
   (needs ckpt >= ~70k in a fresh run) and held-out eval/GUI; extend if still improving.
3. Evaluate with `scripts/run.sh gate` / GUI script, then RL later from the new checkpoint.
   Current `runs/liftpot_bc/bc_gate.json` is FAILED for step_050000 (0.40 success / 0.675 tp
   vs 0.70/0.90), so `up` needs a new gate or `REQUIRE_BC_GATE=0`.
4. Code is auto-committed/pushed on branch `data-training-pipeline` (`f54cc23` latest).

## Hard constraints

- **Use only the two RTX A4500 GPUs** (host 0 & 1, 20 GB) for training/inference;
  avoid GPU 2 (RTX 3090). Always `CUDA_DEVICE_ORDER=PCI_BUS_ID`,
  `CUDA_VISIBLE_DEVICES=0` (train) / `1` (serve); wrapper exports order.
- **Do NOT switch to pi0.5 / pi05 / OpenPI / JAX.** Policy is SmolVLA-based
  `smolvla_roboeval`.
- **`main` is for manual coding**; work on feature branch. **Autocommit + auto-push**
  every edit on active branch (not `main`).

## Repo / branches / environments

- Active branch: `data-training-pipeline` (from `rl-roboeval` -> `smolvla-roboeval`
  -> `scripted-controllers`); `main` seed only.
- `src/roboeval_sol/sim/`: privileged scripted controllers (all 8, ~99.5%+ success).
- `src/roboeval_sol/policies/smolvla_roboeval/`: SmolVLM2-500M + reduced-width action
  expert, no text prompt, task + continuous advantage conditioning (AdaRMS), 5 cameras,
  30-D state, 14-D ee-delta / 30-step cumulative chunks, value/Q heads.
- `src/roboeval_sol/data/`: numpy stores (`rbe_store_v1`, JPEG blobs), cumulative/delta
  action repr, MEAN_STD stats, targets, dataset, GAE advantages.
- `src/roboeval_sol/rl/`: AWR/RECAP/PPO/GRPO + trainer; RECAP is main off-policy path.
- Sim env: `/home/user/unshared/robotics_root/RoboEval/.venv/bin/python` with
  `PYTHONPATH=$PWD/src MUJOCO_GL=egl` (headless). Training/GPU env:
  `../lam/.venv/bin/python` (torch/lerobot/cv2) with `PYTHONPATH=$PWD/src`.
  No root `.venv`/`.venv-sim` currently.
- Reference Ilia: `/home/user/unshared/roboeval_root/ilia/RoboEvalSolution`
  (π0.5/JAX, demos 3,060 eps / 411k frames across 30 variations, final 8x B300;
  do not adopt pi0.5). Our LiftPot scripted data generation: `generate_scripted_data.py`.

## LiftPot BC milestone (current best policy)

- `runs/liftpot_bc/policies/step_030000`: 40% success / tp 0.55 (10 eps); action loss ~0.42.
- `runs/liftpot_bc/policies/step_050000`: **12/20 GUI success (60%), tp 0.70, score 0.626**
  (`eval/gui_20eps_2000000-2000019/summary.json`); 10-ep gate eval 4/10, tp 0.675.
  Action loss plateau ~0.36–0.40; reached TP max ~1 epoch per 39k steps because 1000 eps
  = 77,628 frames, batch 4.
- Failure mode observed in GUI: reaches/grasps pot, **grasp hit-or-miss**; failures end
  at 200-step budget with tp 0.25–0.5.
- **All future LiftPot BC/RL runs must resume from step_050000 (or later), never vanilla.**
  Implemented `train.py --resume-from PATH` (overrides `--resume`) and `RESUME_FROM` env in
  `scripts/run.sh::do_train`.
- **LR gotcha**: resuming with different `--decay-steps` recomputes cosine at the absolute
  step; 30k->45k jumped LR 2.5e-6 -> 4.3e-5 and collapsed eval to 0%. Use constant low LR
  (`BC_DECAY_STEPS=0 LR=5e-6`) or continuous identical schedule.
- GUI eval script: `/tmp/opencode/run_policy_gui.py` (needs server `scripts/run.sh serve`,
  `env -u MUJOCO_GL DISPLAY=:1 PYTHONPATH=$PWD/src <sim-python> ...`).

## Pipeline implemented (commits `1db4fb7`, `f54cc23`)

- `scripts/run.sh` commands: `generate`, `bc` (scripted-only + server, no collector), `gate`
  (held-out eval on LATEST, thresholds `BC_GATE_SUCCESS=0.70`/`BC_GATE_TP=0.90`, writes
  `$RUN/bc_gate.json`), `up` (RL trainer + server + collector; refuses without passing gate
  for LATEST unless `REQUIRE_BC_GATE=0`), `eval`, `serve`, `collect`, `loop`, `status`,
  `logs`, `down`, `hf ...`.
- `scripts/train.py --bc-only`; `--rollout-window 6`, `--rollout-decay 0.8` per
  `--rollout-decay-steps 1000` (state `<run>/rollout_first_step.json`); `[data] ... mix:`
  log; per-source metrics `policy_action_loss_scripted` / `_rollout`; scripted source sets
  `force_advantage_active=True` -> `advantage_always_active` item -> policy skips neutral
  masking (advantage active frac 1.0 in BC); optimizer args `--beta1 0.9 --beta2 0.95
  --warmup-steps 1000 --decay-steps 30000 --min-lr 2.5e-6` (`decay-steps 0` = constant LR).
- `scripts/serve_policy.py` `/health` reloads LATEST; `eval` POSTs `/reload` first.
- Tests: `PYTHONPATH=$PWD/src ../lam/.venv/bin/python -m pytest tests/test_smolvla_roboeval.py tests/test_rl.py tests/test_data_pipeline.py -q` (26 pass);
  scripted: `PYTHONPATH=$PWD/src /tmp/opencode/roboeval-sol-venv/bin/python -m pytest tests/test_scripted_policies.py -q` (18 pass).
- Known gaps: scripted augmentation, offline validation script, automatic periodic eval
  during BC, recovery/DAgger, critic loss, public demos.

## Historical post-mortem (why old runs failed — do not repeat)

- `runs/liftpot`/`v2` ran RECAP from step 0 while collector served untrained `step_000000`;
  pooled 100 rounds / 157k frames of ~0%-success rollouts (3/800 success), source mass
  proportional to frames (~91% bad rollouts), no window/decay; rollout actions ~10x larger
  than scripted, huge normalized targets. Action loss ~30–45 flat; eval 0 success.
- Even scripted-only loss was weak before; old `runs/liftpot_bc` (0->30k) fixed data to
  1000 scripted eps (~77.6k frames) and loss fell 3.58 -> 0.42; eval 4/10 success.

## Useful commands

```bash
# single-task wrapper (preferred; env-overridable: BATCH_SIZE, LR, BC_STEPS, SAVE_EVERY,
# EVAL_EPISODES, EVAL_SEED_BASE, BC_GATE_*, REQUIRE_BC_GATE, RESUME_FROM, ...)
scripts/run.sh generate --task LiftPot --run runs/<run> --force
scripts/run.sh bc --task LiftPot --run runs/<run>          # BC-only trainer + server
scripts/run.sh gate --task LiftPot --run runs/<run> [TAG]  # eval LATEST + gate json
scripts/run.sh up --task LiftPot --run runs/<run> --rounds 100
scripts/run.sh status|logs|down --task LiftPot --run runs/<run>

# scripted generation (direct)
PYTHONPATH=$PWD/src MUJOCO_GL=egl /home/user/unshared/robotics_root/RoboEval/.venv/bin/python \
  scripts/generate_scripted_data.py --out data/stores/tasks/liftpot/liftpot \
  --policies liftpot --episodes 1000 --seed0 0 \
  --cameras head front external left_wrist right_wrist --resolution 256

# tests (see above); GPU training env: ../lam/.venv/bin/python
# env: HUGGING FACE bucket kindredbluespirit/roboeval-sol-run (empty before archive),
#      model repo kindredbluespirit/roboeval-sol-smolvla,
#      dataset repo kindredbluespirit/roboeval-sol-data
```
