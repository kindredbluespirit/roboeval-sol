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

## LIVE STATUS / NEXT STEPS (2026-12-22 ~11:35 EST)

**RL TRAINING RUNNING (~2026-12-22 19:01 EST →)** in `runs/liftpot_rl_130k`
(seeded from the 0.85 checkpoint; original `runs/liftpot_bc_2k_e2` frozen at
`step_130000`, old BC server pid 594944 stopped). Launched by user with:
`TRAIN_STEPS=160000 DECAY_STEPS=160000 LR=5e-5 ROLLOUT_WEIGHT=12 scripts/run.sh up --task LiftPot --run runs/liftpot_rl_130k --rounds 100`.
- trainer pid **673612** (GPU 0, `--steps 160000 --lr 5e-5 --decay-steps 160000
  --rollout-weight 12 --resume`, started at absolute step 130000, ~4.2 steps/s,
  log `runs/liftpot_rl_130k/logs/train.log`)
- server pid **673619** (GPU 1, port 8765, serving `runs/liftpot_rl_130k`; verified
  `/health` step_130000; auto-reloads LATEST)
- collector loop pid **678093** (relaunched 19:13:33 EST by user after bad-noise
  discovery; `NOISE=0.002`, 8 eps/round, log
  `runs/liftpot_rl_130k/logs/collector_loop.log` / `collect.log`; note
  `_collector_loop` dispatch bug: it ignores passed `--start/--rounds/--sleep` and
  runs defaults start=1/LOOP_ROUNDS/LOOP_SLEEP). Rounds restarted at `round_0001`.
  - Original rounds 1–4 collected at `NOISE=0.01` were **0/32 success** (all 200-step
    budget, tp 0–0.25; rollout action loss 8–12 vs 0.2–0.5 scripted); archived to
    `/tmp/opencode/rl_bad_rounds/` (not in training).
  - Diagnostic on pristine `step_130000` (seeds 7000–7003, 1 rollout each):
    noise 0 -> 3/4 success (tp .81); noise 0.0005 -> 2/4 (tp .69); noise 0.002 -> 2/4
    (tp .62); noise 0.01 -> 0/2 (tp .5). Noise 0.01 breaks the grasp; 0.002 keeps a
    success/failure mix (good RL signal).
  - New `round_0001` at noise 0.002 (collected by `step_133000`): 2/8 success,
    tp_avg 0.38, 1375 frames; `round_0002` 1476 frames; trainer refresh@134160 picked
    both up (mix: scripted 155199f, round_0001 x0.45, round_0002 x0.53) and rollout
    action loss dropped to ~0.05. Leftover partial `round_0005` dir (no DONE, ignored)
    will be overwritten when the loop reaches it.
- Monitor: `scripts/run.sh status --task LiftPot --run runs/liftpot_rl_130k`; trainer
  log shows `[data] refresh@<step>` mix lines. Remember to stop the collector loop
  when the trainer finishes (it keeps going to round 100).
- **RL EVAL REGRESSION (2026-12-22 ~19:50 EST): STOP THIS RUN.** Eval (20 seeds
  2000000-2000019, pinned server per checkpoint):
  - `step_130000` baseline: success **0.850**, tp 0.925, score 0.868
  - `step_135000` (`eval/rl_135000`): success **0.400**, tp 0.650, score 0.463
  - `step_140000` (`eval/rl_140000`): success **0.550**, tp 0.675, score 0.582
  Rollout success at noise 0.002 was only ~35% per round (vs ~75-85% at noise 0),
  and rollout action loss spiked 4.6 vs ~0.3 scripted; likely causes: ~30% rollout
  share (`ROLLOUT_WEIGHT=12`) of mostly-failing/noisy trajectories with neutral-token
  failure frames, random-init `pred_success/pred_stage` value baseline corrupting GAE
  advantages, and LR ~6e-6. Trainer was at step ~142.5k with 13+ rounds; recommend
  `scripts/run.sh down --task LiftPot --run runs/liftpot_rl_130k`, keep pristine
  `step_130000` (in BC run + hardlink + HF backup), and restart a clean run with
  lower rollout weight (e.g. 2-4), noise ~0.0005-0.001 or 0, and fixed baseline
  (zero/outcome-based advantage or train aux heads first).
- **RL seed run `runs/liftpot_rl_130k`**: clean run dir seeded from the 0.85
  checkpoint: `policies/step_130000` (hardlink copy of
  `runs/liftpot_bc_2k_e2/policies/step_130000`), `bc_gate.json` (passed, matches
  LATEST), `eval/step_130000_n20` reference summary.
- **RL launch gotchas (weights wired; aux-head baseline still open):** (1) `up` resumes at absolute step
  130000 but default `TRAIN_STEPS=30000` -> trainer exits "nothing to do"; set
  `TRAIN_STEPS` > 130000 and LR schedule explicitly (e.g. `DECAY_STEPS=0 LR=5e-6` or
  matching horizon); (2) rollout source mass is frames×weight, so default
  `ROLLOUT_WEIGHT=1` gives rollouts only ~3–4% of samples vs ~155k scripted frames
  (raise `ROLLOUT_WEIGHT` ~10–15 or lower `scripted_weight`); `run.sh` now
  wires `SCRIPTED_WEIGHT`/`ROLLOUT_WEIGHT` env into `train.py` (still no extra-arg
  passthrough through `up`); (3) `compute_advantages`
  value baseline uses `pred_success`/`pred_stage` heads that BC never trained
  (`episode_value_summary` returns None for scripted stores -> all aux losses 0.0);
  heads start training on rollout targets but round-1 advantages have random
  baselines; (4) RECAP in `train.py` is advantage-conditioned FM + exp(A)
  prioritized sampling (`use_awr_weighting=False`, `critic_loss_coef=0.0`), and `up`
  does not forward extra train args (`--awr-weighting` unreachable via `up`);
  (5) old server on port 8765 must be stopped (or different PORT) before starting
  the new run's server. New-run launch (once decided): `RESUME_FROM=runs/liftpot_bc_2k_e2/policies/step_130000
  TRAIN_STEPS=<end> DECAY_STEPS=<...> LR=<...> ROLLOUT_WEIGHT=<...>
  scripts/run.sh up --task LiftPot --run runs/liftpot_rl_130k --rounds N`
  (or omit RESUME_FROM and let `--resume` pick the seeded LATEST).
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

### Next tasks (2k BC milestone complete)

1. **Scripted 2k data** — DONE (1000 original + 1000 seeds 1000–1999 in sibling
   store `liftpot_seeds1000`; both auto-discovered = 2000 eps / ~155k frames).
2. **BC finetune** — DONE: `runs/liftpot_bc_2k` (50k→90k, 1 epoch on 2k) then
   `runs/liftpot_bc_2k_e2` (90k→130k, 2nd epoch); `step_130000` = 0.850 success /
   0.925 tp / 0.868 score, gate PASS, saved to HF (details above). Latest
   commit on `data-training-pipeline`: `13765c1` (then this AGENTS update).
3. **Immediate options**:
   - Optional GUI visual check: `scripts/run.sh gui --task LiftPot --run runs/liftpot_bc_2k_e2 20`
     (writes `runs/liftpot_bc_2k_e2/eval/gui_20eps_2000000-2000019/`).
   - Next model step: RL via `scripts/run.sh up --task LiftPot --run runs/liftpot_bc_2k_e2 --rounds N`
     (gate file already PASS; stop old server / new run considerations). Or one
     more BC epoch only if desired (loss flat; data diversity/augmentation may be
     better next lever).
4. **Production ops staging (`prod-ops-v2` worktree)**: GPU now free, so next is
   disposable GPU/systemd smoke (`ops_smoke` run/port), then optimizer/RNG
   checkpoint fidelity + DataLoader `num_workers` profiling, then cutover merge.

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

## LiftPot BC milestone (current best policy: `runs/liftpot_bc_2k_e2/policies/step_130000`)

- `runs/liftpot_bc/policies/step_030000`: 40% success / tp 0.55 (10 eps); action loss ~0.42.
- `runs/liftpot_bc/policies/step_050000`: **12/20 GUI success (60%), tp 0.70, score 0.626**
  (`eval/gui_20eps_2000000-2000019/summary.json`); 10-ep gate eval 4/10, tp 0.675.
- `runs/liftpot_bc_2k/policies/step_090000` (1 epoch on 2k eps): **14/20 = 0.700 success,
  tp 0.775, score 0.718** (20 seeds 2000000-2000019, headless); gate FAIL on tp; 6 failures
  at tp 0–0.5/budget.
- `runs/liftpot_bc_2k_e2/policies/step_130000` (2 epochs on 2k): **17/20 = 0.850 success,
  tp 0.925, score 0.868** — **BC gate PASS**; only 3 failures (seeds 2000009/2000015/2000017),
  all tp=0.5/budget; success mean 92 steps. Loss flat/noisy ~0.32–0.35 across 90–130k, so
  held-out eval was the real signal. User notes this matches Ilia's BC-only ~0.85 result.
  **Backed up to HF** (bucket + model repo paths above).
- Failure mode: reaches/grasps pot, **grasp hit-or-miss**; failures end at 200-step budget
  with tp 0.25–0.5 (later checkpoints fail only at tp 0.5).
- **All future LiftPot BC/RL runs must resume from step_130000 (or later), never vanilla.**
  Implemented `train.py --resume-from PATH` (overrides `--resume`) and `RESUME_FROM` env in
  `scripts/run.sh::do_train`.
- **LR gotcha**: resuming with different `--decay-steps` recomputes cosine at the absolute
  step; 30k->45k jumped LR 2.5e-6 -> 4.3e-5 and collapsed eval to 0%. Use constant low LR
  (`BC_DECAY_STEPS=0 LR=5e-6`) or continuous identical schedule.
- **GUI eval**: `scripts/run.sh gui --task LiftPot --run <run> [N]` (wraps
  `scripts/eval_gui.py`; needs running server; DISPLAY default `:1`; `--no-gui`/`--seed0`/
  `--tag` supported; writes `<run>/eval/gui_<N>eps_<seed0>-<last>/summary.json`).

## Pipeline implemented (commits `1db4fb7`, `f54cc23`)

- `scripts/run.sh` commands: `generate`, `bc` (scripted-only + server, no collector), `gate`
  (held-out eval on LATEST, thresholds `BC_GATE_SUCCESS=0.70`/`BC_GATE_TP=0.90`, writes
  `$RUN/bc_gate.json`), `up` (RL trainer + server + collector; refuses without passing gate
  for LATEST unless `REQUIRE_BC_GATE=0`), `eval`, `gui` (MuJoCo GUI eval on current server),
  `serve`, `collect`, `loop`, `status`, `logs`, `down`, `hf ...`.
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
scripts/run.sh gui --task LiftPot --run runs/<run> [N]    # GUI eval on current server
scripts/run.sh eval --task LiftPot --run runs/<run> [TAG] # headless held-out eval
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
