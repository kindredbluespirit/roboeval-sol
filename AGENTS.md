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

## LIVE STATUS / NEXT STEPS (2026-12-21 22:05 EST)

**Background jobs / state (updated 2026-12-22 00:50 EST).**
- **Scripted generation DONE**: 1000/1000 success (29.2 min); store
  `data/stores/tasks/liftpot/liftpot_seeds1000` in place (summary
  `summary_seeds1000.json`); `liftpot_bc_2k` sees both sibling stores (~155k frames).
- **BC finetune DONE**: `runs/liftpot_bc_2k` trainer finished step **90,000**
  (~2.58 h, 9,277 s, ~4.3 steps/s); `LATEST=step_090000`. Server still running
  on GPU 1/port 8765 (pid 546573); GPU 0 free. Action-loss 10k means:
  50-60k 0.370, 60-70k 0.361, 70-80k 0.365, 80-90k 0.341.
  Eval on step_090000 (20 seeds 2000000-2000019, headless):
  success **14/20 = 0.700**, tp **0.775**, score **0.718**
  (`eval/step_090000_n20/summary.json`), better than 50k baseline 12/20, 0.70, 0.626.
  **Gate FAIL** (success 0.700 meets 0.70; tp 0.775 < 0.90) — `bc_gate.json` failed.
  6 failures all hit 200-step budget with tp 0/0.25/0.5 (grasp/pre-lift failures).
- **BC epoch-2 finetune DONE**: `runs/liftpot_bc_2k_e2` resumed from
  `runs/liftpot_bc_2k/policies/step_090000`, finished **step 130,000** (40k new
  steps, 9,141 s, 4.38 steps/s, 2.54 h, final action_loss ~0.185);
  `LATEST=step_130000`; server running on pid 594944 (port 8765).
  **Eval step_130000 (20 seeds 2000000-2000019, headless): success 17/20 = 0.850,
  tp 0.925, score 0.868 — BC gate PASS** (`eval/step_130000_n20/summary.json`,
  `bc_gate.json` passed). Only 3 failures (seeds 2000009/2000015/2000017),
  all tp=0.5 at 200-step budget; success mean steps 92.
  Loss 5k means 90-130k roughly flat/noisy ~0.32-0.35 (noisy). Gate unlocked for RL.
  **Holy-grail checkpoint saved to HF & verified** (local+remote 4 files/types:
  config.json, model.safetensors 1.955 GB, norm_stats.json, STEP):
  - bucket `hf://buckets/kindredbluespirit/roboeval-sol-run/policies/liftpot_bc_2k_e2/step_130000`
    + `.../LATEST`
  - model repo `kindredbluespirit/roboeval-sol-smolvla/checkpoints/step_130000`
    + `metrics/train_metrics.jsonl` + `evals/liftpot_bc_2k_e2/{bc_gate.json,step_130000_n20/summary.json}`.
  - `scripts/run.sh gui [N]` added (`scripts/eval_gui.py`; writes
    `$RUN/eval/gui_<N>eps_<seed0>-<last>/summary.json`, default DISPLAY=:1,
    `--no-gui` headless); verified 1-ep headless success; `hf_sync.py` fixed to
    use run basename for remote prefixes with absolute `--run` paths.
- **Production ops staging branch `prod-ops-v2`** is in sibling worktree
  `../roboeval-sol-ops` (do not switch main checkout): Phases 1+2 CPU-only DONE
  (config/provenance/MLflow tracking; opt-in train.py flags; ops CLI + systemd
  templates + `bc`/`gate` commands + `scripts/run_prod.sh`; docs
  `docs/RUNBOOK_OPS.md`; tests 18 ops + 26 existing pass). Next: disposable
  GPU/systemd smoke once BC ends; optimizer/RNG checkpoint fidelity + DataLoader
  `num_workers` profiling; then cutover merge.
- **Archive cleanup DONE (verified + deleted, 2026-12-22 ~02:45 EST)**:
  `hf://buckets/kindredbluespirit/roboeval-sol-run/archive/...` has **381 GB /
  6,363 files** matching `_MANIFEST.json` (6,362 entries + `_MANIFEST.json` itself,
  checked separately; zero missing/size mismatches). Local originals + hardlink stage
  deleted; `runs/liftpot`, `liftpot_v2`, `run1`, `packbox`, `data/stores/scripted`,
  degraded BC checkpoints/evals and all BC checkpoints except `step_030000` & `step_050000`
  are gone. Disk free ~**1.2 TB**. Log `runs/archive_cleanup.log` (the earlier MISMATCH
  line was only the manifest's self-entry; manually finalized and verified).
- Keep locally: `runs/liftpot_bc/policies/step_030000`, `step_050000` (LATEST),
  `runs/liftpot_bc/eval*`, metrics/logs, both LiftPot scripted stores.
- If old data is ever needed, pull from the bucket `archive/` prefix (e.g.
  `hf buckets sync hf://buckets/kindredbluespirit/roboeval-sol-run/archive/runs/liftpot <dest>`).

### Next tasks (archive cleanup is complete)

1. **Generate 1000 NEW LiftPot scripted episodes** — DONE (1000/1000 success,
   `data/stores/tasks/liftpot/liftpot_seeds1000`; both sibling stores =
   2000 episodes / ~155k frames).
2. **Fine-tune current policy on combined 2000 eps / ~155k frames** — RUNNING
   in `runs/liftpot_bc_2k` (see LIVE STATUS above), resuming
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
