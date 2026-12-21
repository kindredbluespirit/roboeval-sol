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
