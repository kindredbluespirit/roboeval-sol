# AGENTS.md — roboeval-sol

This repository is the end-to-end RoboEval solution repo: simulator-side scripted
controllers, rollout/data tooling, and the RoboEval-specific policy/training code.
`../lam` is a separate, generic LeRobot extension repo and must not contain
RoboEval-specific model/data/controller code.

## Hard constraints

- **Hardware: use only the two RTX A4500 GPUs for training/inference.**
  - Host GPU 0: NVIDIA RTX A4500 (20 GB)
  - Host GPU 1: NVIDIA RTX A4500 (20 GB)
  - Host GPU 2: NVIDIA GeForce RTX 3090 (24 GB) — **avoid for training/inference**.
  - Use `CUDA_VISIBLE_DEVICES=0,1` for training/inference jobs **with
    `CUDA_DEVICE_ORDER=PCI_BUS_ID`** (CUDA's default fastest-first ordering makes
    device 0 the RTX 3090 and device 1 the first A4500; the wrapper exports
    PCI_BUS_ID and train.py/serve_policy.py set it as a default).
- **Do not switch to pi0.5 / pi05 / OpenPI / JAX training.** The selected
  architecture is the SmolVLA-based `smolvla_roboeval` policy because it fits the
  dual A4500 hardware constraint. If an agent is tempted to propose pi0.5 because
  Ilia's reference solution used it, do not; we are adapting his recipe to
  SmolVLA.
- **`main` is reserved for manual coding by the user.** Work on a feature branch
  and leave `main` untouched unless the user explicitly asks.
- **Autocommit and auto-push changes** on the active feature branch after every
  edit (user override, 2026-12-21). Do not push `main` unless explicitly asked.

## Current branches / state (`roboeval-sol`)

- `scripted-controllers`: ported privileged scripted controllers + tests.
- `smolvla-roboeval`: branched from `scripted-controllers`; contains the moved
  `smolvla_roboeval` policy/test and `train` optional dependency extra.
- `rl-roboeval`: branched from `smolvla-roboeval`; ports the RL algorithms
  (AWR/RECAP/PPO/GRPO, losses, batch utils, trainer) into `roboeval_sol.rl` and
  aligns them with the RoboEval continuous-`advantage` policy contract.
- `data-training-pipeline`: branched from `rl-roboeval`; adds the rbe-store
  data layer, scripted generation, simple value targets/GAE advantages,
  normalisation, RECAP training CLI and parallel policy-server/collector scripts.
- `main`: untouched seed commit only.

## Repositories and environments

- `roboeval-sol` (this repo):
  - `src/roboeval_sol/sim/`: privileged scripted controllers ported from Ilia's
    `RoboEvalSolution` (`scripted_*.py`, registry `scripted.py`, `Retry` wrapper).
  - `src/roboeval_sol/policies/smolvla_roboeval/`: RoboEval-adapted SmolVLA policy.
  - `src/roboeval_sol/data/`: numpy-only data layer: `store.py` (rbe_store_v1
    episodes + JPEG blobs), `action_repr.py` (30-D state, delta<->cumulative
    actions, numpy rotations), `normalize.py` (MEAN_STD stats), `targets.py`
    (value-head targets/masks), `dataset.py` (weighted store dataset),
    `advantages.py` (GAE-λ from recorded predictions), `tasks.py`.
  - `src/roboeval_sol/training/`: `collate.py` (batch stacking, policy
    config/checkpoint helpers; torch/lerobot, training venv only).
  - `scripts/`: `generate_scripted_data.py`, `compute_norm_stats.py`,
    `compute_advantages.py` (sim/numpy); `train.py`, `serve_policy.py`
    (training venv); `collect_rollouts.py` (simulator venv, HTTP client);
    `run.sh` (wrapper CLI for generate/train/serve/collect/loop/up/status/logs/down);
    `hf_sync.py` (optional HF Storage Bucket sync + repo publishing).
  - `src/roboeval_sol/rl/`: RoboEval RL algorithms and utils ported from `lam`
    (`AWRAlgorithm`, `RECAPAlgorithm`, `PPOAlgorithm`, `GRPOAlgorithm`,
    `OnPolicyTrainer`, `batch`, `losses`, `advantages`). Self-contained: no
    runtime dependency on the `lam` repo. Algorithms consume the continuous
    normalised `advantage` key directly; RECAP does not inject binary
    `advantage_conditioned` and AWR weighting is opt-in
    (`use_awr_weighting=False` by default).
  - `tests/`: scripted-policy tests (18), SmolVLA-RoboEval tests (8), RL tests
    (10), data-pipeline tests (6).
- `../lam`: generic LeRobot extension repo. The RoboEval policy was removed from
  it on branch `roboeval`. Generic `smolvla_lam` and its own RL scaffolds remain;
  `roboeval-sol` does not import or depend on it.
- Intended two-venv layout for `roboeval-sol` (not yet created):
  - root `.venv`: training/model env (Python >=3.12/3.13, `lerobot[smolvla,dataset]`,
    torch/transformers). Install `.[train]`.
  - root `.venv-sim`: simulation env (Python 3.10, MuJoCo 3.3.3, NumPy 1.26,
    RoboEval installed editable from `worlds/RoboEval`). Do not put torch/lerobot
    in `.venv-sim`.
- Currently used temporary/known-good envs in this workspace:
  - sim: `/home/user/unshared/robotics_root/RoboEval/.venv` with
    `PYTHONPATH=/home/user/unshared/roboeval_root/roboeval-sol/src MUJOCO_GL=egl`
  - training tests: `../lam/.venv/bin/python` with
    `PYTHONPATH=/home/user/unshared/roboeval_root/roboeval-sol/src`
  - `worlds/RoboEval/thirdparty/mujoco_menagerie` is not initialized in this
    checkout; the external `robotics_root/RoboEval` clone was used for sim runs.

## Policy architecture (chosen design)

`smolvla_roboeval` is a LeRobot `PreTrainedPolicy` (`name = "smolvla_roboeval"`,
registered via `import roboeval_sol.policies`). It is adapted from Ilia
Larchenko's `RoboEvalSolution` / `PiModified` JAX model onto SmolVLA:

- SmolVLM2-500M vision/LLM prefix + reduced-width action expert.
- AdaRMS scale/shift conditioning on the action expert's RMSNorms: timestep +
  task embedding + advantage vector.
- No text prompt. Prefix tokens: cameras -> learned value-query token -> task
  token -> state group (2 continuous tokens + 30 per-dim bin/sincos tokens) ->
  advantage token.
- State/action constants: 30-D state, 14-D ee-delta actions, 30-step chunks at
  20 Hz, 8 task families, 5 stages, 11-D togo.
- Advantage conditioning: continuous normalized advantage in `[-2, 2]`; during
  training negative advantage is neutral, non-negative is neutral with probability
  ramping `neutral_prob_at_zero` -> `neutral_prob_at_max` by
  `max_adv_for_neutral`; neutral token is masked out and its AdaRMS term is off.
  Inference is always conditioned; CFG prefills the prefix once and reuses KV cache.
- Value heads on `value_query_token`: success (BCE), completion (MSE), stage
  (masked BCE), togo (masked MSE), with late `episode_step` fusion via
  `AuxTimeFusion`.
- WM-flow Q-residual + future-completion head on a suffix-tail query token;
  target is 17-D residual to detached prefix-head predictions, only for
  `t <= wm_flow_t_max` and weighted by `(1 - t)`.
- `sample_actions(..., return_preds=True)` returns prefix head predictions and
  `wm_flow_resid` for best-of-N ranking; `predict_heads(batch)` returns prefix
  head predictions without action sampling.
- `action_log_prob()` raises `NotImplementedError` (continuous flow matching);
  there is no `value()` hook yet.

## Scripted controllers

- All eight controllers ported and verified: `packbox`, `stack`, `rotatevalve`,
  `liftpot`, `lifttray`, `cubehandover`, `pickbook`, `shelfbook`.
- They are **privileged oracle controllers** using simulator internals
  (`env._mojo.physics`, `env.robot`, task prop poses, gripper state, holding
  checks). They are for scripted data generation, not challenge submission.
- Verified 10/10 success per task (80/80 total, seeds 0-9,
  `PositionAndOrientation`, `tp = 1.0`) in headless simulator runs; PackBox GUI
  also verified 10/10.
- `Retry` in `scripted.py` handles takeover (open hands, rise, settle, fresh
  attempt). Full Ilia recovery stack (`recovery.py`, `deviation.py`, `inject.py`,
  `stall.py`, store recording) is **not** ported yet.

## Training plan / decisions already made

1. **Start with scripted-data BC, skipping public demos initially.**
   - Public demos are incomplete (e.g. PackBox demos skip both flap grasps) and
     large (~96 GB). Scripted controllers reach full reward + all stages and we
     can generate data on demand.
   - Scripted data is treated as BC-only for now (no aux value targets); scripted
     advantage is fixed positive (e.g. `+1.0`). Value/aux heads become meaningful
     from actual policy rollouts.
   - Compute normalization stats from scripted data; normalize state/actions
     (`MEAN_STD`) before training. Current policy consumes raw tensors and assumes
     normalized state in its bin/sincos tokenizer; preprocessor/normalizer still
     needs to be built.
2. **Then iterative off-policy RL (AWR/RECAP-style), not on-policy yet.**
   - Target recipe matches Ilia's proven approach: advantage-conditioned
     flow-matching with continuous normalized advantages, RoboEval score-based
     rewards, value baseline, GAE-λ advantages, and prioritized sampling
     `~ exp(clip(advantage))` for rollout data.
   - Use `AWR` loss weighting `exp(A/beta)` only as an optional ablation; the main
     path is advantage conditioning + prioritized sampling.
   - Off-policy iteration loop: scripted BC -> roll out current policy -> record
     observations/actions/metrics/predictions -> compute rewards/values/advantages
     -> update with advantage-conditioned flow-matching + aux losses -> repeat.
   - On-policy PPO/GRPO is **deferred** (requires flow-policy log-prob interface
     and value hooks). Do not propose switching to on-policy without user request.
   - Oracle-gated DAgger / Ilia-style recovery branching can be added later if
     failures show a clear bottleneck. Ilia's recovery filters to only full-reward
     continuations and does not assume universal oracle recovery.
3. **Implemented simple Ilia-like pipeline (parallel training + inference):**
   - Scripted data -> rbe stores (`generate_scripted_data.py`), MEAN_STD norm
     stats, store dataset with action chunking (cumulative model representation),
     task balancing and prioritized sampling `exp(clip(advantage))`.
   - Scripted frames are BC-only (masked aux targets, fixed advantage +1.0);
     rollout stores get value targets (success/completion/stage/togo/wm-vector)
     and GAE-λ advantages from recorded head predictions
     (`compute_advantages.py`/`data/advantages.py`; simple outcome reward
     `r_t = Δ(0.7*success + 0.3*tp)`).
   - `scripts/train.py` trains RECAP continuously, recomputes advantages and
     refreshes the loader when new `rollouts/*/DONE` stores appear; saves
     `policies/step_XXXXXX` + `policies/LATEST`.
   - `scripts/serve_policy.py` (training venv, GPU) watches `LATEST` and serves
     `/act` over local HTTP; `scripts/collect_rollouts.py` (sim venv) rolls out
     the policy into a rollout store and writes `DONE`. Trainer and collector
     run concurrently (GPU 0 trainer, GPU 1 server); no torch/lerobot in sim env.
   - Policy backbone now casts the loaded VLM/expert to float32 so the pretrained
     SmolVLM2 weights match the new fp32 heads/AdaRMS modules.
4. **Still gaps / later improvements:**
   - Public-demo conversion, Ilia-style score-linearised reward with score-weight
     bootstrap/α baseline, policy `value()`/`value_loss()` hook (RECAP critic
     loss currently disabled), `is_weight` aux-loss unbiasing, static-frame
     reweighting, recovery/DAgger branching, dev-seed evaluation CLI.
   - `success_future_target` is collected in `_targets()` but unused by the loss.

## LiftPot RL post-mortem + BC-first plan (2026-12-21)

### Diagnosis of `runs/liftpot` and `runs/liftpot_v2`

- **The liftpot runs did NOT do scripted-only BC first.** `scripts/run.sh up`
  starts trainer + server + collector together. Rollout round 1 was collected
  from untrained `step_000000`; `scripts/train.py` refreshes every 20 steps as
  `rollouts/*/DONE` appears, so rollouts entered within minutes.
- **Dataset was swamped (~91%) by old failed rollouts.** Source sampling mass in
  `scripts/train.py::_build_dataset` + `RoboEvalDataset._compute_weights` is
  proportional to frame count (`weight_scale = n_frames * weight`). LiftPot
  scripted = 200 success episodes / 15,506 frames; 100 rollout rounds = 800
  episodes / 157,196 frames with only **3 successes (0.4%)**. The pool grows
  forever: no window, age decay, or success filter. Old step-0 rollouts stay
  in training for the entire run.
- **Rollout actions have a different scale.** Scripted env deltas ~0.011 mean
  abs; early-policy rollouts ~0.10–0.15 (about 10x) and noisier. After
  cumulative-chunk conversion + scripted MEAN_STD stats, they create huge
  regression targets and dominate the loss.
- **Even pure scripted fitting was weak.** Fixed scripted batch teacher-forced
  action loss (loaded from checkpoints with `../lam/.venv/bin/python`,
  CUDA_VISIBLE_DEVICES=0): 22.3 at step 0 -> 6.5 at step 10k -> 9.2 at step
  30k after rollout contamination. `train_metrics.jsonl` training-average
  action loss stayed ~30–45 for all 30k steps (first 3k avg 30.2, last 3k avg
  42.7); grad norm ~120–160; `runs/liftpot/eval/step_030000`: 0/5 success,
  mean tp 0.05; `runs/liftpot_v2/eval/step_030000`: 0/10 success, mean tp 0.25.
  Average over all 100 rollout rounds: 3/800 success (v1), 10/800 (v2).
- **Optimizer ignores the policy's configured schedule.** `RECAPAlgorithm` /
  `RoboEvalRLAlgorithm` uses bare `AdamW(params, lr=args.lr, weight_decay=...)`
  with default betas (0.9, 0.999) and constant lr 5e-5. The policy config's
  `optimizer_betas=(0.9,0.95)`, warmup/cosine scheduler presets are unused.
- Detailed inspection scripts are ephemeral (e.g. `/tmp/opencode/diag_liftpot.py`).
  Training env: `../lam/.venv/bin/python` with `PYTHONPATH=$PWD/src`; GPUs 0/1
  are idle A4500s; system `python3` lacks cv2.

### What Ilia actually did (`/home/user/unshared/roboeval_root/ilia/RoboEvalSolution`)

- Started from **π0.5 base weights** and did a large supervised **BC phase on the
  96 GB public demos** (`configs/trainer.yaml`: final run 100k total steps,
  batch 2816 on 8×B300, peak lr 1.36e-4; base `pi05_roboeval` config: batch 96,
  peak lr 2.5e-5, betas 0.95/0.99, cosine + EMA, 100k steps). Then the flywheel
  trims to 58k steps and mixes:
  - demos as low-advantage behaviour (`demo_advantage=-1`, `demo_weight=0.5`);
  - scripted full-reward successes only (advantage +1, actions only), newest
    `scripted_window=8` generations, replenished every collector cycle;
  - rollouts: only newest `pool_window=6` collects, prioritized advantage,
    age decay 0.8 per 1000 steps; recovery runs newest 6.
- Source mass is frames × sample_share (decay), so his huge demo corpus keeps a
  real share. He did **not** feed step-0 rollouts in as a large share.
- Our choice to drop incomplete 96 GB public demos and use full-reward scripted
  data for BC is reasonable, but we have far less data (~15.5k frames/task) and
  a randomly initialized SmolVLA action expert (only VLM weights loaded), so BC
  needs a real budget and held-out quality gate.

### Agreed direction: explicit BC stage then gated RL

1. **Add a BC-only mode + gate.** Trainer option (`--bc-only` / rollout weight 0)
   that never refreshes rollout stores during BC; `run.sh bc` or `up` waits for
   a BC eval gate before starting the collector. Periodic held-out eval in the
   BC loop; track best BC checkpoint by held-out success/tp (do not just serve
   `LATEST`).
2. **Diagnostic-first BC.**
   - Smoke/overfit test on 16–32 scripted episodes for a few hundred steps
     should drive action loss very low; validate model/loss/normalization
     before long runs.
   - Generate more scripted episodes (e.g. 500–1000 varied seeds; LiftPot 200
     took ~338 s) and consider scripted augmentations like Ilia's state/velocity
     dropout (`scripted_state_dropout_prob=0.45`,
     `scripted_velocity_dropout_prob=0.8`).
   - For scripted-only BC, fixed advantage +1 with random neutral masking
     (`neutral_prob_at_zero=0.5`, `..._at_max=0.1`, so ~30% neutral at A=1) is
     pure noise; keep advantage active/predictable or disable conditioning
     during BC and enable for RL.
   - Wire/choose optimizer schedule + betas deliberately (currently ignored);
     consider batch size/accumulation that fit the two A4500s.
3. **BC gate for LiftPot.** Look at held-out offline chunk error in
   *unnormalized delta action units* per dim/arm/gripper plus closed-loop
   held-out success/score/tp. Candidate gate: high closed-loop success (~70–80%+
   with tp near 1.0); tune after seeing the BC learning curve.
4. **Then RL, sanely.**
   - Start collector from best BC checkpoint, not step 0.
   - Keep scripted data as BC anchor in the mix; keep only a window of recent
     rollouts with age decay and/or success bias initially.
   - Log action loss separately per source (scripted vs rollout); recompute or
     check normalization when rollouts enter; eval every round and keep best
     checkpoint if RL degrades.
   - Prefer adding threshold/rollback in `scripts/run.sh`/train pipeline so
     `up` cannot regress the BC baseline.

### Implemented (commit `1db4fb7`)

- `scripts/train.py`:
  - `--bc-only`: scripted stores only; never loads/refreshes rollout rounds.
  - scripted source sets `force_advantage_active=True`; dataset item carries
    `advantage_always_active`; policy skips neutral masking for those samples.
  - rollout rounds kept individually with `--rollout-window` (default 6) and
    age decay (`--rollout-decay 0.8` per `--rollout-decay-steps 1000`), tracked
    in `<run>/rollout_first_step.json`; logs `[data] ... mix:` per refresh.
  - optimizer args: `--beta1/--beta2` (default 0.9/0.95), `--warmup-steps`
    (1000), `--decay-steps` (default 30000), `--min-lr` (2.5e-6).
  - per-source metrics `policy_action_loss_scripted` / `_rollout` emitted when
    batch contains `is_scripted`.
- `src/roboeval_sol/rl/algorithms/base.py` + `configs.py`: AdamW betas/eps from
  config and cosine-with-linear-warmup LR schedule over absolute optimizer
  steps (`decay_steps=0` disables).
- `scripts/run.sh`:
  - `bc`: BC-only trainer + server (no collector). Uses `BC_STEPS` (defaults to
    `TRAIN_STEPS`) and passes `--steps "$BC_STEPS" --decay-steps "$BC_STEPS"`.
  - `gate [TAG]`: reload server, run held-out eval on LATEST, check per-family
    `BC_GATE_SUCCESS` (0.70) and `BC_GATE_TP` (0.90), write `$RUN/bc_gate.json`,
    exit non-zero on fail.
  - `up`: requires passed `bc_gate.json` for current LATEST (unless
    `REQUIRE_BC_GATE=0`) and refuses if BC trainer still running.
  - `eval` POSTs `/reload` first; `/health` in `serve_policy.py` reloads LATEST.
  - New envs: `BC_STEPS`, `BC_GATE_SUCCESS`, `BC_GATE_TP`, `REQUIRE_BC_GATE`,
    `ROLLOUT_WINDOW`, `ROLLOUT_DECAY`, `ROLLOUT_DECAY_STEPS`, `BETA1`, `BETA2`,
    `WARMUP_STEPS`, `DECAY_STEPS`, `MIN_LR`.
- Tests: policy+RL+data 26 passed, scripted 18 passed; 2-step BC smoke run
  verified (`--bc-only`, scripted-only metrics, active advantage frac 1.0).
- Not yet implemented from plan: scripted augmentation (state/velocity dropout),
  offline validation script, automatic background eval during BC (use `gate` or
  `eval` manually on LATEST).

### Run sequence (LiftPot)

```bash
# optional: more scripted episodes (overwrite task store; ~1.7s/episode for LiftPot)
EPISODES=600 scripts/run.sh generate --task LiftPot --run runs/liftpot_bc --force

# BC-only train (scripted, no rollouts) + policy server on GPU 1; choose budget:
BC_STEPS=30000 TRAIN_STEPS=30000 SAVE_EVERY=1000 \
  scripts/run.sh bc --task LiftPot --run runs/liftpot_bc
scripts/run.sh status --task LiftPot --run runs/liftpot_bc

# after BC trainer finishes (or to evaluate latest): held-out gate; tune thresholds via env
BC_GATE_SUCCESS=0.70 BC_GATE_TP=0.90 \
  scripts/run.sh gate --task LiftPot --run runs/liftpot_bc

# only after gate passes: RL trainer resumes from BC checkpoint + collector loop
TRAIN_STEPS=45000 scripts/run.sh up --task LiftPot --run runs/liftpot_bc --rounds 100
```

Note: `train.py --steps` is absolute total optimizer steps; RL resumes from the
BC checkpoint, so set `TRAIN_STEPS` above the BC step count.

### LiftPot BC milestone (2026-12-21)

- Current best LiftPot BC checkpoint: `runs/liftpot_bc/policies/step_050000`
  (1000 scripted episodes, BC-only, batch 4; action loss converged ~0.40 after
  step 30k; continue with constant low LR, not a restarted cosine peak — an LR
  jump to ~4e-5 at 30k collapsed eval success from 40% to 0%).
- Held-out eval 10 episodes: 4/10 success, tp 0.675, score 0.477.
- GUI rollout 20 episodes (seeds 2000000–2000019, GUI human render,
  `/tmp/opencode/run_policy_gui.py`): **12/20 success (60%)**, tp 0.70,
  score 0.626; summary at
  `runs/liftpot_bc/eval/gui_20eps_2000000-2000019/summary.json`.
- Observed failure mode: reaches for the pot, but grasping is hit-or-miss
  (failures stall at tp 0.25–0.5).
- **Decision: all future LiftPot BC/RL runs must resume from this policy
  (`step_050000` or later), never the vanilla SmolVLM2 init.** Same-run
  `run.sh bc`/`up` already resume from `<run>/policies/LATEST`; for a new run
  dir pass `RESUME_FROM=runs/liftpot_bc/policies/step_050000` (implemented as
  `train.py --resume-from`, which overrides `--resume`).
- Note: `step_050000` currently has a *failed* `runs/liftpot_bc/bc_gate.json`
  against the 0.70/0.90 thresholds, so `run.sh up` requires either a new gate
  run with appropriate thresholds or `REQUIRE_BC_GATE=0` until that changes.

### Key files for this work

- `scripts/train.py`: `_build_dataset` sources (`scripted_weight`,
  `rollout_weight`), `_completed_rounds`, `refresh`, training loop.
- `src/roboeval_sol/data/dataset.py`: `_compute_weights`,
  `RoboEvalDataset.__getitem__`, `StoreSource`.
- `src/roboeval_sol/rl/algorithms/recap/recap.py` + `algorithms/base.py`:
  optimizer creation and loss (no scheduler).
- `scripts/run.sh`: `do_up`, `do_train`, `do_loop`, `do_eval`; no BC gate yet.
- `scripts/collect_rollouts.py` / `scripts/serve_policy.py`: rollout store
  recording (env ee-delta actions) and serving.
- `src/roboeval_sol/policies/smolvla_roboeval/configuration_smolvla_roboeval.py`:
  advantage/neutral schedule, loss weights, optimizer/scheduler presets.
- `src/roboeval_sol/data/action_repr.py` / `normalize.py`: cumulative chunk
  conversion and MEAN_STD stats.

## Useful commands

```bash
# scripted tests (sim env has numpy/scipy/pytest)
PYTHONPATH=$PWD/src /tmp/opencode/roboeval-sol-venv/bin/python -m pytest tests/test_scripted_policies.py -q

# policy + RL + data tests (training env has torch/lerobot; no lam import needed)
PYTHONPATH=$PWD/src ../lam/.venv/bin/python -m pytest tests/test_smolvla_roboeval.py tests/test_rl.py tests/test_data_pipeline.py -q

# scripted data generation (simulator env)
PYTHONPATH=$PWD/src MUJOCO_GL=egl /home/user/unshared/robotics_root/RoboEval/.venv/bin/python \
  scripts/generate_scripted_data.py --out data/stores/scripted --policies liftpot --episodes 4 \
  --cameras head front external left_wrist right_wrist --resolution 256

# Wrapper flow (preferred): all settings are env-overridable, logs under runs/<name>/logs/
# Defaults: 200 scripted episodes per policy/task, batch 4, lr 5e-5, save every 1000 steps,
# EVAL_EPISODES=10, 4 seeds x 2 rollouts = 8 episodes/round (single task).
scripts/run.sh generate --run runs/run1        # scripted stores -> data/stores/scripted
scripts/run.sh up --run runs/run1 --rounds 100 # generate if needed + trainer + server + collector loop
scripts/run.sh status --run runs/run1
scripts/run.sh logs --run runs/run1
scripts/run.sh down --run runs/run1
# or individual pieces: scripts/run.sh train/serve/collect/loop --run runs/run1

# Single-task runs (isolated stores/run by default: RUN=runs/<policy>,
# STORES=data/stores/tasks/<policy>, FAMILIES=<Family>, POLICIES=<scripted policy>)
scripts/run.sh down --run runs/run1
scripts/run.sh up --task LiftPot --rounds 100
scripts/run.sh eval --task LiftPot --run runs/liftpot   # held-out success/tp/score
scripts/run.sh status --task LiftPot

# Optional Hugging Face Storage Bucket (live bus) + repo publish:
# recommended: public bucket kindredbluespirit/roboeval-sol-run (override RBE_BUCKET),
# model repo kindredbluespirit/roboeval-sol-smolvla, dataset repo kindredbluespirit/roboeval-sol-data
scripts/run.sh hf create-bucket --run runs/run1
scripts/run.sh sync-trainer --run runs/run1   # pushes policies, pulls rollouts
scripts/run.sh hf publish-model --run runs/run1
scripts/run.sh hf publish-data --run runs/run1 --all-rollouts

# headless scripted episode smoke run (uses RoboEval env + our controllers)
PYTHONPATH=$PWD/src MUJOCO_GL=egl /home/user/unshared/robotics_root/RoboEval/.venv/bin/python \
  /tmp/opencode/run_scripted_test.py liftpot --episodes 10 --seed0 0
```
