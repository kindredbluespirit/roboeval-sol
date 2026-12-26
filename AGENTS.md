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

## LIVE STATUS / NEXT STEPS (2026-12-25 ~23:05 EST; branch `ray-mlflow-pipeline`)

**Ray+MLflow migration Phase A in progress on new branch `ray-mlflow-pipeline` (off `data-training-pipeline` @ 96099fd).** Plan: Phase A = MLflow tracking + move serving/eval/EGL to the 3090 (VRAM cap + cgroup slice) + parallel sharded collector; Phase B = DDP trainer on both A4500s + batch/LR retune validated on 70/140-seed evals; Phase C = Ray core actor/task driver (single-node first, portable to multi-node) + optional Ray Train. `v7 160k` stays frozen; do not change recipe + infra at once.
- **A1 MLflow DONE (commit on this branch):** `src/roboeval_sol/ops/{tracking,provenance}.py`; MLflow server runs as systemd user unit `roboeval-mlflow.service` (SQLite + `--serve-artifacts`, artifacts `var/mlflow/artifacts`, UI/API http://127.0.0.1:5000, start/refresh via `scripts/run.sh mlflow`); `.venv-ops` has full `mlflow` 3.19, train env (`../lam/.venv`) and sim env (RoboEval `.venv`) have `mlflow-skinny` 3.19 (clean dry-run, no downgrades). Tracking: trainer creates `<run>/mlflow_run_id` + `<run>/mlflow_experiment`, logs params/manifest artifact/step metrics (`policy_*`, `grad_norm`, `lr`, `steps_per_s`)/dataset refresh metrics (`data/*` + `dataset_mix.jsonl`)/checkpoint metadata artifacts (`checkpoints/step_NNNNNN/{config,norm_stats,STEP}`); SIGTERM saves checkpoint and exits gracefully. Collector logs `rollout/*` or `eval/*` metrics (step = policy step) + summary.json artifact when `--run-dir` is passed (run.sh passes it for collect/eval/gui); eval_gui logs `eval/*` + `eval/<tag>/summary.json`; `gate` logs `gate/*` + gate artifact. Client `Tracker` attaches by `<run>/mlflow_run_id`; tracking no-ops gracefully if server/MLflow unavailable (`RBE_TRACKING=0` or `--no-tracking` disables); trainer writes `<run>/manifest.json` (via `scripts/write_manifest.py` / `roboeval_sol.ops.provenance`). Smoke-verified trainer-env + sim-env logging to same run via HTTP server. Tests `tests/test_ops_tracking.py` (6 pass). Not yet smoke-run through a real `train.py` loop / collector / eval_gui (next).
- **A2 3090 role split DONE (this branch):** policy server/eval now default to GPU 2 (RTX 3090): run.sh `SERVE_GPU=2`, `SERVE_VRAM_FRACTION=0.45` (serve_policy `--vram-fraction` → `torch.cuda.set_per_process_memory_fraction` ~11 GB cap), train remains `TRAIN_GPU=0` (DDP will use 0+1). Verified EGL device index 2 = `NVIDIA GeForce RTX 3090/PCIe/SSE2` (`MUJOCO_EGL_DEVICE_ID=2`, requires DISPLAY/WAYLAND unset); run.sh exports `MUJOCO_EGL_DEVICE_ID=2` and collector/eval/headless-show run with `env -u DISPLAY -u WAYLAND_DISPLAY MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$MUJOCO_EGL_DEVICE_ID` inside a systemd user scope `AllowedCPUs=20-39` (`ROLLOUT_CPUS`), `MemoryMax=32G` (`ROLLOUT_MEM_MAX`), `nice -n 10` (`ROLLOUT_NICE`) — all env-overridable. Smoke-verified on 3090: server VRAM 2.2 GB (`capped ... 0.45`), 1-seed headless show success + `eval/*` logged to MLflow, 1-ep collect round logged `rollout/*` + artifact. Experiments `roboeval-smoke*` cleaned. Hard constraint updated below.
- **A3 parallel sharded collector DONE (this branch):** `collect_rollouts.py --workers N` (run.sh `COLLECT_WORKERS`, default 4) partitions episodes deterministically into contiguous shards, spawns worker processes (`<out>.shards/worker_XX`, each own MuJoCo/EGL context, seeds/noise derived only from (seed, rollout, call_idx) so worker count does not change seeds), merges shards with `merge_stores` (`src/roboeval_sol/data/store.py`, atomic temp-dir rename, schema checks), validates (`validate_store`) then computes advantages and writes summary.json + DONE (DONE only after merge). Smoke-verified workers=2 and workers=1 on LiftPot: 2 eps/152f merged, 1 ep/77f, validate clean, no leftover shards; `tests/test_data_pipeline.py` merge/validate test added (17 pass w/ ops tests). MLflow rollout logging from merged summary fixed (summaries read before shard cleanup).
- **B DDP trainer DONE (this branch):** `train.py` supports torchrun multi-GPU data parallel (`WORLD_SIZE>1` env; single-process path unchanged): `_DDPPolicy(DistributedDataParallel)` wrapper delegating policy attrs (`get_optim_params`/`save_pretrained`/`config`/`update_value_target`) to `.module`, per-rank device/seed, independent weighted sampler per rank (`_make_iterator` rank/world_size; rank seed `seed+1000003*rank`, num_samples=len//world), rank0-only compute_advantages/norm-stats/checkpoints/MLflow (sources broadcast via `broadcast_object_list`, refresh decision broadcast flag), loss/grad_norm allreduced for logging, barrier around checkpoint saves, rank0-only tracker (params include `world_size`, `batch_size_effective`), graceful SIGTERM save. `run.sh`: `TRAIN_NPROC` default 2 → `torchrun --standalone --nproc_per_node=$TRAIN_NPROC` on `CUDA_VISIBLE_DEVICES=TRAIN_GPU..+N-1` (batch_size is per GPU); `TRAIN_NPROC=1` gives old single-GPU run. Smoke-verified from v7 160k: 2-rank 2-step run trained/logged/saved valid `step_160002` (model+optimizer_state+LATEST) into MLflow; 1-rank run trained/saved fine; 38 tests pass. Throughput from v7 160k, batch_size=4/GPU: single A4500 20 steps in 5.1s (~0.26 s/step), 2×A4500 DDP 20 steps in 5.7s (~0.29 s/step, effective batch 8) ≈1.8× samples/s. NOT yet run: batch/LR retune for effective batch 8 on 70/140-seed evals (next real training run must do this; v7 160k frozen). Smoke experiments deleted; temp run dirs /tmp/opencode/{ddp_smoke2,single_smoke,bench_*} can be removed.
- **C Ray driver DONE (this branch):** `ray==2.61.0` (ray[default]) installed in train env (`../lam/.venv`; sim env only mlflow-skinny, `.venv-ops` only MLflow server). `scripts/ray_pipeline.py` + `scripts/run.sh ray [--rounds N] [--concurrency K] [--no-trainer] [--no-eval] [--start-round S] [--eval-initial]`: driver starts local Ray cluster with custom resources `a4500=2, rtx3090=1, egl_render=32` (or `RAY_ADDRESS`/`--ray-address` for a multi-node cluster started with matching `--resources`; requires shared FS for run dir); `TrainerActor(resources={"a4500":2})` runs `run.sh train --fg` (DDP torchrun), `ServerActor(resources={"rtx3090":1})` runs `run.sh serve --fg`, rollout rounds run as Ray tasks `(num_cpus=RAY_ROLLOUT_TASK_CPUS=4, egl_render=1)` → `run.sh collect <round>`, evals as tasks → `run.sh eval ray_<ckpt>` on each new LATEST checkpoint (up to 2 in flight), all inheriting MLflow logging; driver stops trainer via SIGTERM (graceful checkpoint save), stops owned server, writes `<run>/ray_pipeline_summary.json` and logs `ray/{rounds_completed,rounds_failed,evals_done,wall_seconds}`. Whole Ray cluster launched by run.sh `ray` runs inside a systemd user scope `AllowedCPUs=20-39` (`RAY_CPUS`), `MemoryMax=48G` (`RAY_MEM_MAX`), `nice 5`; rollout/eval tasks clear `ROLLOUT_*` so they do not nest scopes. Smoke-verified end-to-end on LiftPot from v7 160k (2 A4500 DDP + 3090 server, 2 rollout rounds in ~9s each, 2 evals, trainer rc=0, MLflow run has train/eval/rollout/ray metrics + artifacts, clean shutdown, GPUs freed); temp dirs/smoke experiments cleaned. `tests/test_ray_pipeline.py` adds helper tests.
- **NEXT (runtime work, not code):** batch/LR retune for effective batch 8 (DDP 2×4) on the 70/140-seed evals from v7 160k (or another checkpoint) — decide LR/schedule before any long DDP run; v7 160k remains frozen. Then optional: Ray Tune sweeps, multi-node validation with shared storage.

## LIVE STATUS / NEXT STEPS (2026-12-24 ~11:45 EST)

**Q-head best-of-K rerank prototype DONE — no reliable gain; Q head learns state-level risk, not action-chunk ranking.** Trained only the WM-flow Q head (prefix value heads + VLM/action expert frozen; `wm_flow_vector_head`, `wm_flow_completion_head`, `aux_time_wm_flow`) from v7 160k on all completed v7 rollout rounds (424 eps incl. failures; 3000 steps, ~15 min on GPU1, script `scripts/train_value_head.py`, run `runs/liftpot_v7_qhead`, checkpoint `policies/step_003000`, log `logs/qhead_train.log`). Validation (last 6 rounds held out, frames t<=100): q_success AUC 0.53→0.81 (prefix success_pred frozen/saturated at 0.527; WM residual supplies the signal). Best-of-K inference implemented in `serve_policy.py` (`rerank_samples`, `rerank_score` = success|resid|stage|togo|mix|random, `rerank_margin`, `rerank_threshold`; batched K flow draws) and `eval_gui.py` (`--rerank-samples/--rerank-score/--rerank-margin/--rerank-threshold`). Eval (edge49 T=0.35, chunk_exec=5, seed-noise; results `runs/liftpot_v7_qhead/qhead_eval_results.json`): baseline 39/49; K4 mix margin0.1 41/49, K4 success threshold0.45 41/49, K8 success margin0.1 40/49, K8 success threshold0.45 38/49, K4 success 40/49 — all within ±2 GPU jitter. On the 10 baseline-fail seeds: K8 success 5-6/10 vs K8 random-candidate control 4/10 (selection advantage ~1 seed; K4 2-3/10) → head barely beats random chunk selection. Root cause: offline labels are episode-outcome (state risk), not counterfactual action quality; batched-K numerically flips ~2 seeds too. Next from this track: (a) action-sensitive Q data — same-state success/fail chunk pairs via sim branch/replay or scripted expert chunks as positives + failure policy chunks as negatives, or short-horizon grasp-success labels; (b) use the state-risk head for risk-gated intervention/recovery (SERL/DAgger with scripted Retry) instead of pure rerank; (c) dense grasp reward RL with conservative KL anchor (see analysis). Do NOT run more plain best-of-K rerank on this head.
**Edge-grasp diagnosis (2026-12-24 ~13:45, `/tmp/opencode/diag_edge_grasp.py`):** it is NOT a reach failure. Comparing v7 160k vs scripted LiftPot on failed edge seeds (T=0.35, seed-noise, chunk_exec=5), pads are measured in the pot frame and distance to the handle-bar center (inferred from scripted's holding pads): scripted lands 0.2–1.3 mm from the bar and holds both hands at t≈38–44; v7 min distance is 73–124 mm on 2000456/2000317. Per-axis: y and z are nearly right (within ~5 mm–4 cm) but x (pot front-back) is off by ~7–14 cm, with the two hands staggered in opposite x directions (2000456 at close: L pad x=+0.07 holds, R pad x=−0.09 closes empty; 2000317 never closes, hovers at L x=+0.13/R x=−0.11 until budget). On successful interior seeds 2000000/2000003 the policy lands within 2–21 mm of the bar (pad x≈0). So at extreme lateral pot offsets the policy's approach/version is biased along pot x (misplaced/wrist-turn error, likely visual/lateral generalization), then: closes with one hand off the bar and lifts anyway (tilt/drop), or hovers open forever; no learned re-approach/regrasp because success-only demos/rollouts never show one. Handle bars are thin loops (~mm tolerance, tilted approach) so a few cm x error lands on rim/air.
**Recovery flywheel work IN PROGRESS (2026-12-24 ~16:15 EST):** ported Ilia's deviation/track detector `src/roboeval_sol/sim/deviation.py`; scripts: `recover_track_from_rollouts.py` (offline track mining), `generate_edge_recovery.py` (live policy failures → track + Retry reset cascade `default/rise15/rise20/rise25`, full-reward successes only), `expand_recovery_dagger.py` (replay r1/r2 recovery episodes to intermediate frames 10/20/30/40 and run Retry cascade from those live states), `collect_recovery_dagger_live.py` (roll recovery specialist from branch states, run Retry cascade from drifted frames s=5/15/25/35). Datasets: `liftpot_edge_r3` 14 eps/1,458f (from 75 fresh edge seeds 100000-100500 T=1.0; 13 retry + 1 track; track succeeds on eval 2000317 at t_b=32/65 steps, retry cascade on 456/229); `liftpot_dagger_mid_r4` 452 eps/42,394f; `liftpot_dagger_live_r5` 114 eps/10,862f. Specialist training from v7 160k (base v7 checkpoint untouched): `runs/liftpot_recovery_flywheel1` (6k steps, old recipe lr5e-6 full-chunk → loss plateau ~1.2, abandoned; now superseded), `flywheel2` (6k steps, --train-horizon 5, fresh optimizer, lr2e-5, recovery stores r1+r2+inject+edge_r3, 23,632f → loss median ~0.21, step166000; branch test 8 r1 states: 0/8 closed-loop at 162k, 2/8 at166k T1.0 ce5), `flywheel3` (step166→172k, +mid_r4 66,026f, lr1e-5 horizon5 → loss median .15-.2; 172k branch test 2/8 T1.0 ce5 / 1/8 T0.3), `flywheel4` (DONE 178k, +live_r5 ×3 upweight 98,612f, lr1e-5 horizon5, loss median ~.12; branch test at 178k = **0/8** at T1/T0.3 ce5, worse than fw3 172k 2/8 despite lower training loss → upweighting early-drift live data hurt; keep `flywheel3/policies/step_172000` as best recovery-specialist checkpoint). Closed-loop diagnosis: specialist teacher-forcing loss matches expert actions closely (act_mae ~0.001-0.005) but tiny compounding drift makes it close late/one-hand miss/hold without lift; at 172k on 10 eval-fail seeds with gate `--stall-no-close-latest 60` + stall events + recovery T1.0, combined got 2/10 (1 rescued 2000384 + 2000425 natural) vs 0/10 replay baseline — recovery works partially, not solved. Gating facts: StallDetector empty/motion false-triggers only 3/332 successful v7 rollouts (~0.9%); successful v7 rollouts always command first close by step 48 (max 48), so `--stall-no-close-latest 60` is a safe hover-failure trigger. Added eval_gui flags `--stall-handover-latest`, `--stall-no-close-latest`, `--recovery-chunk-exec`. Next: continue flywheel4 / add DAgger states near close phase (s=45-65) with budget-extended recording if needed; reduce action error; evaluate edge49 + full 140; consider gated specialist only where safe (stall/no-close), never modify base v7 weights unless recovery flywheel beats v7 on full 140.**
**Server/GPU state (updated):** base v7 160k server on GPU0 :8765 (pid 417053, `/tmp/opencode/v7_srv2.pid`); GPU1 training `runs/liftpot_recovery_flywheel4` (pid 475971, log `runs/liftpot_recovery_flywheel4/logs/train_train.log`); no 8766 specialist server running (eval_spec starts/kills one as needed; manual debug pids cleaned).
**GUI demo note (2026-12-24 ~13:20 EST, corrected 13:25):** live MuJoCo GUI works on `DISPLAY=:1` (Xwayland) when `WAYLAND_DISPLAY` is unset so GLFW uses X11/GLX hardware OpenGL on the **RTX 3090** (the display GPU; `glxinfo -B` on :1 reports NVIDIA RTX 3090). Working invocation: `env -u WAYLAND_DISPLAY -u MUJOCO_GL DISPLAY=:1 PYTHONPATH=$PWD/src <sim_py> scripts/eval_gui.py --server http://127.0.0.1:8765 --seeds ... --family LiftPot --resolution 256 --chunk-exec 5 --seed-noise --noise-temperature 0.35 --sleep 2` (no `--no-gui`; window title 'LiftPot learned policy ep N/20 seed ...'; ~10 s/episode at 20 Hz). Leaving `WAYLAND_DISPLAY` set makes GLFW try Wayland and fail with `OpenGL error 0x502`; `LIBGL_ALWAYS_SOFTWARE=1` is NOT needed (software llvmpipe also works but slow). Policy inference itself stays on GPU0/A4500 server; rendering uses the 3090. Added headless-friendly `eval_gui.py --record-video PATH` (`--record-fps`, `{seed}` placeholder; 2x2 external/head/front/right_wrist annotated mp4 with seed/step/gripper opening). Recorded edge examples (`MUJOCO_GL=egl`, T=0.35, seed-noise, chunk_exec=5): `/tmp/opencode/edge_demo_seed2000456.mp4` (|y|=0.135 fail, 200 steps, tp .25), `/tmp/opencode/edge_demo_seed2000317.mp4` (|y|=0.149 fail, tp 0), `/tmp/opencode/edge_demo_seed2000000.mp4` (|y|=0.042 interior success, 77 steps); summary `/tmp/opencode/qhead_eval/demo_edge/summary.json`. Live GUI run log/summary: `/tmp/opencode/qhead_eval/gui_edge_live_3090/`.
**New `scripts/run.sh show` command (alias of `gui`, 2026-12-24 ~13:35):** evaluates the policy on the current server with `eval_gui.py`, auto-starting a server from `$RUN/LATEST` if none is healthy, and prints success/tp/score + failing seeds + summary path. Options: `[N]` positional episodes, `--seed0 S`, `--seeds S...`, `--headless true|false` (also `HEADLESS=1/0`; `--no-gui` shorthand; default false = GUI), `--tag TAG`, plus passthrough `--noise-temperature`, `--seed-noise`, `--record-video`, `--rerank-*`, `--max-steps`, `--out`. Headless uses `MUJOCO_GL=egl`; GUI unsets `WAYLAND_DISPLAY` and renders on DISPLAY `:1` via the RTX 3090. Tested both modes (`/tmp/opencode/show_test/{headless,gui}`); `eval` (collect_rollouts) unchanged. Example: `scripts/run.sh show --task LiftPot --run runs/liftpot_rl_v7_fixed 2 --seeds 2000456 2000317 --noise-temperature 0.35 --seed-noise --headless true`.

**HONEST VALIDATION OF BEST POLICY: v7 160k + `noise_temperature=0.35` + chunk_exec=5.**
New untouched seeds 2000500-2000699 (200): **T=0.35 195/200 = 0.975** (5 fails, all edge
grasp: 2000564,663,680,681,684); T=0.45 192/200=0.960. Fresh 200 (2000300-499) 191/200=.955;
dev 140 139/140=.993 (lucky tail). Combined 540 seeds: 525/540 = 97.2% true success.
All failures remain extreme lateral pot offset |y|>=0.13 (interior |y|<0.13 = 100%).
**GPU/CPU state:** GPU1 free; GPU0 has policy server running v7 160k :8765
(`/tmp/opencode/v7_srv2.pid`, updated serve_policy with --num-samples). No training running.
**Inference tricks tried (v7 160k, no retraining):**
- **MC action averaging** (`serve_policy` `num_samples` K, `eval_gui --num-samples`):
  K=4 T=1.0 on edge49 = 41/49 (same 8 fails as T=0.45: 229,317,386,394,397,420,456,482;
  vs T=0.35 39/49) — only +2 edge seeds; K=4 very slow (4x model calls, server lock),
  K=4 T=0.6 / K=2 T=0.5 tests aborted for speed. Not a big enough win.
- chunk_exec=8 on 68-seed hard+random set looked 64/68 vs 58/68 (fixed 7 hard edge fails)
  BUT full 340-seed eval: **ce8 323/340=0.95 (worse); ce8 breaks 8 interior seeds**
  (|y|<0.13 ce8 283/291 vs ce5 291/291). ce15/30 no better. Keep chunk_exec=5.
- edge49 grid: T0.35 39/49, T0.25 39/49, T0.45 **41/49**, T0.55 37/49; ce8/ce15 ~36-39/49.
**Training fixes tried and FAILED to beat v7 160k:**
- Edge2 BC from v7 160k on clean_base + edge_existing + new 1000 edge2 demos (43% edge
  frames), 5e-6 LR: 165k 25/32 hard+random (vs 22 base), 168k 19/32 -> drifts.
- `--train-horizon 5` from v7 160k on mixed data: 22/32 (fixed 229/456/499 but broke 4 random).
- Edge-only specialist from v7 160k, 5k steps LR 1e-5 (full chunk and h=5 versions):
  edge49 24/49 (T1) and **32/49 (T0.35, vs base 39/49)** — BC continuation from v7 destroys
  edge behavior; interior std20 dropped too (14/20). Do NOT BC-finetune v7 on narrow data.
  All continuation recipes (RL v8/v9, BC edge/edge2/h5/edge-only) degrade v7 160k.
  v7 160k is a sharp local optimum — need fundamentally different lever, not more
  fine-tuning of it on subsets.
**Data assets:** new edge2 scripted demos 1000 eps/77,499f in
`data/stores/tasks/liftpot_edge/liftpot_edge2_s0..s7` (edge seeds |y|>=0.11, seeds
40000-52000); existing edge subset 506 eps/39,560f `data/stores/tasks/liftpot_edge_existing`;
official clean_base 151,349f. Store mix dirs: v8_recovery_base, v10_edge_base,
v11_edge2_base, v12_edge_only.
**KEY FAILURE ANALYSIS (v7 160k, T=0.35): ALL remaining failures are at extreme
lateral pot offset |y|>=0.13.** On dev 140 + fresh 200 (T=0.35): |y|<0.13 = 291/291
(100% success), |y| 0.13-0.15 = 39/49 (79.6%); every failure has |y|>=0.132
(dev fail 2000229 y=-0.132; fresh 9 fails y=±0.132-0.150). Demo seed y-distribution
(~13% |y|>0.13, mean .073, max .149) matches eval. Scripted controller succeeds 10/10
on failed seeds (~72-92 steps). Failure traces: 2000317 never closes grippers (hovers
open to budget, tp 0), 2000456/2000482/others grasp one hand empty / no lift (tp 0-0.5).
Alt-noise rescue at T=0.35 on 9 fresh fails: 17/36 = 47% rescued (4/4 for 2000379,2000499;
0/4 systematic for 2000317,2000456,2000482).
**Noise-temperature sweep (v7 160k, full 140 dev seeds, deterministic seed-noise):**
T=0.0 132/140=0.943; T=0.15 134/140=0.957; T=0.25 136/140=0.971; **T=0.35 139/140=0.993**
(only fail 2000229) — but **fresh 200 seeds (2000300-2000499) at T=0.35 = 191/200=0.955**
(9 fails, all |y|>=0.132), so dev 139 was a lucky tail; true T=0.35 ≈0.96-0.97 (dev+fresh
330/340=0.971). Saved under `runs/liftpot_rl_v7_fixed/eval/` (`v7_fixed_160000_T{0.0,
0.15,0.25,0.35}_det`, `val_fresh200_T0.35_det`). Recommend operating T=0.35 (better
than T=1: 128/140 dev).
**RUNNING/IDLE GPU:** GPU0 free; edge2 gen on CPU (cells ~small CPU quota — do NOT run
training/eval concurrently with 8 sim procs, it slows training 4x).
Recovery-specialist BC (`runs/liftpot_recovery_bc2`, stopped at step_176000/10k-steps
from v7 160k, loss still ~0.8-1.0, recovered only 2/8 stored handover states) NOT good
enough yet — paused/killed to free GPU0; checkpoints exist step_160000..176000.
Recovery stores used: r1 (78 eps/7,372f) + r2 (v8/v9-mined 60 eps/5,655f) + inject
(100 eps/9,147f). Not promising until trained much longer.
**Edge-upweight BC (`runs/liftpot_bc_edge`, DONE) FAILED slightly:** trained from v7
160k on clean_base + existing 506 edge demos (`liftpot_edge_existing`, 39,560f) symlinked
3x to 42% weight, BC-only 5k steps LR2.5e-6. On 32-seed hard+random set at T0.35:
23/32 vs base 22/32 (fixed 4 hard fails 2000379/384/425/433, broke 3 random
2000330/331/337; still failed 2000229/317/397/456/482/499). Saved
`runs/liftpot_bc_edge/eval_hardset_T0.35`. Repeating identical episodes does not help
enough -> generating NEW diverse edge demos (edge2 gen above) then BC from v7 160k.
**v7 160k + `noise_temperature=0.25`: 136/140=0.9714** dev full 140 (was 128/140 at
T=1; paired +9/-1). T=0.0=132. T=0.15=134. Saved evals as above.
**Recovery-RL failures (do not repeat):** v8 RL cont with recovery active labels
101/140=0.721; v9 neutral-branch recovery (A=-1, 13% weight) active 105/140, stall-
neutral 108/140; RL continuation from 160k without recovery also degrades (v7 cont
step_165000 = 116/140=0.829). Adding recovery frames to shared weights hurts. New code:
train.py `--recovery-stores`, `--recovery-weight`, `--recovery-advantage`;
run.sh `RECOVERY_STORES/RECOVERY_WEIGHT/RECOVERY_ADVANTAGE`;
generate_scripted_data `--seeds`; eval_gui `--stall-recovery`, `--recovery-server`,
`--recovery-noise-temperature`, `--seeds`.
**Goal: near-perfect LiftPot success (~99%+); main remaining task is extreme-|y|
edge grasp robustness.**
**DAgger recovery mining DONE:** scripts `scripts/generate_recovery_data.py` (live policy
rollout → StallDetector `empty`/`motion` handover → scripted LiftPot `Retry`; dry-run on
10 v7 failed eval seeds: 7/10 recovered; remaining 2 (2000107/2000108) hit 200-step budget
in scripted retry). `scripts/recover_from_rollouts.py` mines existing rollout stores:
replay stored actions exactly (state diff 0.0e+00) to the first stall trigger (all 100
v7 failed rollout episodes have an `empty` event at t=44–81), scripted Retry from live
state; **78 stored full-reward recoveries / 100 failed episodes** under
`data/stores/recovery/liftpot_dagger_r1/w0..w5` (17 recovery failures hit budget, 5 not
full reward). Replayed v7 failure states are training seeds 7000-57000 (no eval overlap).
**Quick noise-temperature probe on the 12 v7 failed eval seeds** (server pinned v7 160k,
`/tmp/opencode/liftpot_autopsy.py --noise-temperature`): T=0.0, 0.25, 0.5 all gave
**8/12 success** on seeds that failed at T=1.0 default noise (but GPU jitter is large:
same-seed replays of these failures already vary 2/12→10/12 success). Full 140-seed
temperature sweep not run yet (killed to avoid server conflict; pilot on hard seeds only).
**Earlier same day: v7 160k failure autopsy DONE** (`/tmp/opencode/liftpot_autopsy.py`,
outputs `/tmp/opencode/autopsy*/`, `runs/liftpot_rl_v7_fixed/autopsy_160k_results.json`):
2/12 failures actually succeed on replay (GPU jitter ~±2/140); 10 reproduced failures all
**grasp misses + no learned recovery** (one/both grippers close empty 0.0-0.2, policy lifts
with one hand / tilts pot 40-95° / releases, never re-grasps; stuck tp 0.5 to budget);
alternate flow-noise seeds rescue 32/48 = 67% of failed seeds. Scripted LiftPot already has
per-hand regrasp logic. Goal is near-perfect success (order ~99%).
**Goal clarified by user: near-perfect LiftPot success (order ~99%, matching scripted
controller), not merely 0.95.**
**v7 160k failure autopsy DONE** (`/tmp/opencode/liftpot_autopsy.py`, server pinned
`--checkpoint runs/liftpot_rl_v7_fixed/policies/step_160000`, outputs
`/tmp/opencode/autopsy*/`, compact results
`runs/liftpot_rl_v7_fixed/autopsy_160k_results.json`). 12 eval failures replayed with
deterministic seed-noise (`variant 0`): **2/12 (seeds 2000239, 2000242) actually
SUCCEEDED on replay** (GPU jitter: 99/147 steps) — 140-seed eval has ~±2-seed jitter.
The 10 reproduced failures are **all grasp failures + no learned recovery**:
- ~6/10 one hand closes empty (opening 0.0–0.2 vs 0.2–0.3 holding), other hand holds,
  policy lifts anyway → pot tilts 40–95°; at t≈95–115 it opens/releases and never
  re-grasps; stuck at tp 0.5, budget.
- ~3/10 fail both grasps (tp 0 / 0.25 / 0.5 late at t=131), one retry around t=61 then
  abort; 1/10 (2000108) both closed empty, tp 0.5, never lifts.
**Key finding: alternative flow-noise seeds rescue most failures**: rerunning the 12
failed seeds with 4 different noise seeds (`noise_seed = seed*1000003 + call_idx +
variant*1000000007`) gives **7/12, 9/12, 8/12, 8/12 successes** (32/48 = 67%);
per-seed: 2000112, 2000200, 2000227 = 4/4 rescued; 2000032, 2000107 = 3/4; 2000013,
2000214, 2000256 = 2/4; 2000108, 2000229 = 1/4. Implies failure is sampling-sensitive
fragile grasp + no recovery; random-noise average success ≈0.95, fixed-seed 0.914 was
a bit unlucky. `pred_success` saturates 1.0 (useless); `pred_completion` ~0.5–0.6 on
failures vs ~0.8 on successes (weak but usable).
**Next (planned, not started):** (1) build DAgger recovery flywheel — replay policy
rollouts, detect missed grasp/stall (empty gripper opening while lift starts / stall
detector), hand over to scripted LiftPot controller (has per-hand regrasp logic,
or `sim/scripted.Retry`) from the LIVE state, keep only successful recoveries,
label with outcome-based advantage (NOT fixed +1 force-active as in harmful v5b
inject), finetune from v7 160k at low LR with clean scripted + rollout successes +
recovery store; iterate. (2) In parallel test inference robustness on v7 160k:
noise_temperature 0.25/0.5/0.0, best-of-N/head-guided chunk sampling, resample-on-
stall; evaluate on 140 seeds then fresh held-out seeds. (3) Validate >99% claim on
fresh 300–500 seed held-out set (never tune on it).**
**v5b data ablation DONE — inject-store data is the likely culprit (directional,
not significant at 70 seeds); plain-only is neutral.** Both runs seeded from clean_v3
`step_150000`, same v5b recipe (150k→160k, `NOISE=0 ROLLOUT_SUCCESS_ONLY=1
SCRIPTED_FORCE_ACTIVE=1 COLLECT_CHUNK_EXEC=0 ROLLOUT_WEIGHT=3 LR=2.5e-6 BATCH_SIZE=4
SCRIPTED_DECAY=1.0 SCRIPTED_ROUND_EVERY=0`, 60 rounds), driven by
`/tmp/opencode/run_v5b_ablation.sh` (log `/tmp/opencode/v5b_ablation.log`), store
sets symlinked under `data/stores/ablations/`; results in
`runs/v5b_ablation_results.json`:
| condition | 70-seed success | tp | score | vs v3_160k |
|---|---|---|---|---|
| plain-only (`runs/liftpot_abl_v5b_plain`, 166,985f) | 61/70 = 0.871 | 0.914 | 0.883 | 6W/7L p=1.00 |
| inject-only (`runs/liftpot_abl_v5b_inject`, 160,496f) | 57/70 = 0.814 | 0.871 | 0.830 | 5W/10L p=0.30 |
| v5b plain+inject (`runs/liftpot_rl_v5b_scripted`) | 56/70 = 0.800 | 0.836 | 0.809 | 4W/10L p=0.18 |
| base control clean_v3 160k | 62/70 = 0.886 | 0.925 | 0.897 | — |
| clean_v3 150k | 62/70 = 0.886 | 0.939 | 0.900 | — |
Plain-only subsets: std20 16/20, extra30 26/30, fresh20 19/20. Inject-only subsets:
std20 15/20, extra30 24/30, fresh20 18/20. Inject-only vs v5b: 12W/11L p=1.00.
Takeaway: both conditions containing inject fall to tp 0.83-0.87 (base/plain tp
0.91-0.93), despite the inject store being smaller (9.1k vs 15.6k frames) — points
to the fixed-advantage +1 / force-active recovery labels/action trajectories
rather than pure dilution. Evidence is directional only (p~0.3 at n=70).
Next options: (a) don't use inject recovery frames as labelled — label recovery
branch with neutral/outcome-based advantage or drop inject from the flywheel;
(b) test low inject weight (e.g. 0.25x, needs per-store scripted weight arg);
(c) BC-only sanity on new data; (d) return to plain fresh rounds at low weight /
more diverse data. Best checkpoints still clean_v3 `step_150000`/`step_160000`.
**Roadmap decision (user, 2026-12-23):** stay on LiftPot-only to debug the training
recipe until we reach the architecture's ceiling; then move to one checkpoint per
task, then one combined checkpoint for all tasks. Ilia comparisons at this stage are
recipe guidance only (his π0.5/8×B300/multi-task scale is out of scope): relevant
LiftPot-portable levers are (1) inference-time tuning (chunk/replan, noise/steps,
CFG, Q-head best-of-N), (2) value/success/stage/togo head training + value baseline
with failures included, (3) neutral branch + CFG trained properly (A<0 → neutral),
(4) recovery branches from own failures (not just synthetic inject), (5) sliding
window of fresh scripted generations with replacement, (6) optional public LiftPot
demos. Evaluate each on the 70-seed set, one change at a time.
**No jobs running; GPUs/port 8765 free.**
**RL v7 continuation 160k→170k DONE — degraded: 160k is the peak.** 170k 140-seed
eval (`runs/liftpot_rl_v7_fixed/eval/v7_fixed_170000_*`, driver
`/tmp/opencode/run_v7_cont_170k.sh`, log `/tmp/opencode/v7_cont_170k.log`):
**123/140 = 0.879 success, tp 0.921, score 0.889** (std 19/20, extra 25/30,
fresh 17/20, confirm 62/70) vs 160k **128/140 = 0.914, tp 0.954, score 0.925**
(paired 8W/13L p=0.38 — worse directionally, not significant). Keep
`runs/liftpot_rl_v7_fixed/policies/step_160000` as best policy; 160k→170k
continuation with same recipe did not help (plateau/dip).
**RL v7 (fixed-signal success-only) DONE — NEW BEST: 128/140 = 0.914 success,
tp 0.954, score 0.925** (`runs/liftpot_rl_v7_fixed`, 150k→160k, 2,490 s, 35 rounds,
219/280=78.2% rollout success; same clean_v3 recipe but success-only + fixed
collector/targets + `ADV_SCORE_EXACT=1`, no failures/completion shaping; driver
`/tmp/opencode/run_rl_v7_fixed.sh`, log `/tmp/opencode/rl_v7_fixed.log`).
Evaluated on 70-seed det protocol (std20/extra30/fresh20) + new confirm70 set
2000200-2000269, and v3_150k baseline on confirm70:
| eval | v7 | v3_150k baseline |
|---|---|---|
| 70-seed det | **65/70=0.929** tp .954 score .935 | 62/70=0.886 tp .925 score .897 |
| confirm70 | **63/70=0.900** tp .954 score .915 | 59/70=0.843 tp .893 score .857 |
| 140 combined | **128/140=0.914** tp .954 score .925 | 121/140=0.864 tp .909 score .877 |
Paired: det 4W/1L p=.38, confirm 5W/1L p=.22, combined 9W/2L p≈0.065 (~one-sided .033).
Score components v7: outcome 0.936/0.916, safety .996/.993, efficiency .990/.985,
coordination .989/.987. Heads trained cleanly on successes: stage loss .065→.007,
completion .0012→.0010, togo .002; last-round pred_completion calibrated (0.72-0.89
success, 0.57 failure), pred_success saturated 1.0. Fixed-signal success-only recipe
is now the reference; next candidates: continue v7 160k→170k/180k to see if still
climbing, add completion shaping/neutral-CFG, or DAgger-style recovery from own
failures (not yet implemented; synthetic inject was not DAgger and was evaluated
with old broken/noisy protocol).
**RL v6 (score-exact + failures, fixed collector) DONE — no gain (directional dip,
p~0.3); rollout fixes verified and heads now train.** `runs/liftpot_rl_v6_score`
150k→160k (2,460 s, 35 rounds, 211/272=77.6% rollout success). 70-seed deterministic
eval (`v6_score_160000_*`): **57/70 = 0.814 success, tp 0.904, score 0.839**; score
components: outcome 0.841, safety 0.983, efficiency 0.987, coordination 0.981 → behavior
is already near reference, **outcome/success is the bottleneck**. Paired vs v3_160k:
5W/10L p=0.30; vs deterministic v3_150k (chunk5 62/70): 4W/9L p=0.27. Failures 13/70
mostly tp 0.25-0.75 at budget. Positive signs: aux head losses now real and decreasing
(success 0.075→0.023, stage 0.092→0.039); last-round heads calibrated (pred_success
~0.8 for success, pred_completion 0.8 success vs 0.35 failure), so value baseline /
completion shaping is now possible. Peaks: scripted action loss ~0.31 (unchanged),
rollout action loss 0.98→0.44 (functions included). Recipe was same clean_v3 except
`ROLLOUT_SUCCESS_ONLY=0`, `ADV_SCORE_EXACT=1`, `ADV_USE_PRED_VALUE=0`,
`ADV_COMPLETION_WEIGHT=0`, stores `clean_base` (151,349f), driver
`/tmp/opencode/run_rl_v6_score.sh` (log `/tmp/opencode/rl_v6_score.log`).
Note: all 10k-step continuations from 150k with tweaks land 56-62/70 — 70-seed eval
cannot resolve <5% differences; bigger eval sets needed for final decisions.
**CRITICAL BUG FIXED (commit just pushed): collector recorded stale reset `info` for
`outcome`/`stage_flags`/`metrics_run`** — in `collect_rollouts.py` the loop used `info`
from `env.reset` (never updated; `info_final` was updated instead), so every rollout
store to date has constant/leaked running metrics, zero stage flags, zero outcomes
(advantages were terminal-only and head targets stage/togo were garbage; explains
aux losses ~0 and `pred_success` ~0.9999 on failed episodes). Fixed collector: post-step
records aligned with actions, added Ilia's `MetricRecorder` (`rb_counts` [T,3],
`ev_acc` [T,8]), `m_run` [T,13] running metrics; `targets.py` now builds exact togo
targets from `score_reward` increments; new `data/score_reward.py` (hard-coded human
medians) + `sim/metric_recorder.py`; `advantages.py` supports `score_exact=True`
(linearised official RDS reward + completion shaping + optional damped predicted
baseline); `train.py`/`run.sh` flags `ADV_SCORE_EXACT`/`ADV_USE_PRED_VALUE`/
`ADV_LAMBDA`/`ADV_COMPLETION_WEIGHT`; verified on smoke episode: `step_increments`
reconciles exactly to official metrics (maxdiff 0) and stage targets are correct.
31 tests pass. Eval_gui now records score components (outcome/safety/efficiency/
coordination).
**Inference tuning on clean_v3 `step_150000` EXHAUSTED — no knob beats defaults.**
Deterministic-noise (`--seed-noise`, commit `aec300a`: server `/act` accepts
`noise_seed` with CPU torch.Generator noise) 70-seed sweep
(`runs/liftpot_inference_det_150k/`, driver `/tmp/opencode/det_chunk_sweep_150k.sh`,
log `/tmp/opencode/det_chunk_sweep_150k.log`):
| config | 70-seed success | tp | score |
|---|---|---|---|
| chunk_exec=5 | 62/70 = 0.886 | 0.925 | 0.897 |
| chunk_exec=8 | 62/70 = 0.886 | 0.914 | 0.893 |
| chunk_exec=30/full chunk | 60/70 = 0.857 | 0.918 | 0.874 |
Paired: chunk8 vs 5 5W/5L p=1.00; chunk30 vs 5 6W/8L p=0.79; chunk30 vs 8 7W/9L
p=0.80. 1-ep reproduction with same noise_seed still differed steps 81 vs 78 (both
success) — GPU numeric jitter remains, so 70-seed paired evals are needed (20-seed
screens unreliable). Earlier unseeded screen conclusions (chunk8 1.000, CFG, hide cams,
steps/temp) were noise: CFG does not help because clean_v3 force-active never trained a
proper neutral branch; hide cameras is catastrophic (no camera dropout training);
num_steps/temp neutral. Keep CHUNK_EXEC=5 (eval) and COLLECT_CHUNK_EXEC=0; next levers
are training-recipe changes (value/Q heads + failure rollouts + score-exact advantages,
neutral branch+CFG training, recovery branches, sliding fresh scripted gens).
**chunk_exec=8 did NOT confirm** on unseeded 70-seed eval (`runs/liftpot_inference_confirm_150k`):
**chunk8 59/70=0.843 tp 0.918 score 0.864** vs **chunk5 63/70=0.900 tp 0.932 score 0.909**
(paired 7W/11L p=0.48); chunk5 std20 scored 1.000 this run vs 0.800 old and 0.950 screen —
**unseeded flow noise causes huge eval variance; 20-seed screens are unreliable until
`--seed-noise` is used.** chunk_exec=8 screen 1.000 was luck.
**Inference 20-seed screen on clean_v3 `step_150000` DONE** (driver
`/tmp/opencode/inference_sweep_150k.sh`, results `runs/liftpot_inference_sweep_150k/`,
seeds 2000000-2019; note eval flow noise is unseeded so run-to-run variance is large:
chunk5 re-run got 0.950 vs old rl_v3_150000_std20 0.800 on same seeds):
| config | success | tp | score |
|---|---|---|---|
| chunk_exec=8 | **1.000** | 0.975 | 0.992 |
| chunk_exec=5 (re-run) | 0.950 | 0.975 | 0.957 |
| chunk_exec=6 | 0.950 | 0.975 | 0.957 |
| chunk_exec=4 | 0.850 | 0.925 | 0.871 |
| cfg weight 5 | 0.950 | 0.950 | 0.950 |
| cfg weight 2 | 0.750 | 0.838 | 0.775 |
| cfg weight 9 | 0.900 | 0.912 | 0.902 |
| hide front+external | **0.200** | 0.412 | 0.261 |
| num_steps=5 / 20 | 0.900 / 0.900 | 0.925 / 0.938 | 0.904 / 0.910 |
| noise_temp 0.1 / 0.3 | 0.950 / 0.950 | 0.975 / 0.975 | 0.957 / 0.957 |
Conclusions (directional): chunk_exec=8 best candidate; CFG (any weight) does not beat
no-CFG (model force-active, neutral branch not properly trained — expected); hiding
front+external destroys performance (no camera-dropout training); num_steps 5/20 and
noise_temp 0.1/0.3 neutral vs default. New server/eval flags added in commit `516bde8`
(+test, 29 tests pass).
**RL v5b DONE — no gain; fresh plain+inject data as currently weighted did not beat
clean_v3.** `runs/liftpot_rl_v5b_scripted` 150k→160k (2,462 s, 35 rounds /
211/280=75.4% rollout success, decay fixed x1.00 for all 4 scripted stores /
182,027f dataset). 70-seed eval: **56/70 = 0.800 success, 0.836 tp, 0.809 score**
(std20 0.75, extra30 0.867, fresh20 0.75) vs clean_v3 160k 62/70=0.886/0.925/0.897
and 150k 62/70=0.886/0.939/0.900. Paired vs v3_160: 4 wins / 10 losses (p~0.18);
vs v3_150: 5/11 (p~0.21) — worse directionally, not significant at 70 seeds.
Still better than broken v5 (0.700). Clean store root now 176,132f across 4 stores
(`liftpot`, `liftpot_seeds1000_clean` [950 eps, official pruned], g0001_plain,
g0001_inject), zero official overlap. Best checkpoints remain clean_v3
`step_150000` (score/tp) and `step_160000` (equal success).
Possible reasons new data hurt: inject recovery frames were labelled fixed
advantage +1 with force-active like normal scripted demos (recovery open/rise
trajectories might distort action policy), and/or plain/inject stores diluted the
clean base distribution; needs ablation (plain-only vs inject-only vs lower inject
weight; BC-only sanity on new data) before trusting this flywheel. Eval files
`runs/liftpot_rl_v5b_scripted/eval/v5b_scripted_160000_*`.
**RL v5 FAILED due to scripted-decay bug**: `runs/liftpot_rl_v5_scripted` 160k
70-seed eval: **49/70 = 0.700 success, 0.821 tp, 0.734 score** (std20 0.65,
extra30 0.767, fresh20 0.65) vs clean_v3 160k 0.886/0.925/0.897. Logs show
`scripted x0.11` at end: new `--scripted-decay 0.8` decayed ALL scripted stores
(including base) per 1000 steps, so scripted share fell from ~94% to ~40% and the
policy drifted (rollout success 74.6%). Also v5 had only 102k scripted frames
because contaminated 1000-seed store was dropped without replacement; v5b adds
pruned 950-episode clean replacement (176,132f total).

**RL pipeline change commit `fb17bf5` (pushed):**
- `generate_scripted_data.py`: excludes official seeds 1000-1049 by default
  (`--include-official` to allow), full-reward/no-self-collision/no-slip filter by
  default, atomic store write, `--tag`, `--inject` hard-case mode (error injection
  + scripted `Retry` recovery; only successful continuations stored), metadata
  origin/inject/branch_t/t0.
- Ported `sim/stall.py`, `sim/recovery.py` (event_frame/RETRY_LEFT),
  `sim/inject.py`; `scripted_round.sh` generates one plain+inject generation on
  Ilia-style task seed blocks; `run.sh scripted` command and
  `SCRIPTED_ROUND_EVERY=N` auto-generation hook in collector loop.
- `train.py`: rescans `--scripted-stores` on refresh (new stores picked up live),
  each store is its own scripted source with age decay (`--scripted-decay 0.8`,
  `--scripted-decay-steps 1000`, state `<run>/scripted_first_step.json`), signature
  includes scripted store meta mtimes. Tests 31 pass (+3 new in
  `tests/test_scripted_generation.py`).

**No other jobs running; GPUs/port 8765 free.**
**RL v4 "learn from failures" DONE — no gain over clean_v3 (plateau confirmed).**
`runs/liftpot_rl_v4_fail` 150k→160k, 4,092 s / 68 min (batch8), 58 rounds /
378/464=81.5% rollout success, 46.9k frames; recipe `ROLLOUT_SUCCESS_ONLY=0`
(failures included), `ROLLOUT_WEIGHT=5`, `BATCH_SIZE=8`, `LR=1.5e-6`, `NOISE=0`,
force-active, full-chunk collection, seeded clean_v3 150k. **70-seed eval: 61/70 =
0.871 success, 0.929 tp, 0.888 score** (std20 0.85, extra30 0.867, fresh20 0.90)
vs clean_v3 150k 62/70=0.886/0.939/0.900 and 160k 62/70=0.886/0.925/0.897.
Paired vs v3_150: 7 wins / 8 losses (p~1.0); vs v3_160: 6/7 (p~1.0); vs BC130
15/7 (p~0.13). Failures + bigger batch + higher rollout share + lower LR did not
break the plateau; best remains clean_v3 `step_150000` (score/tp) / `step_160000`
(equal success). Eval files `runs/liftpot_rl_v4_fail/eval/v4_fail_160000_*`.
**Clean RL v3 plateaued at 150k/160k — 150k is nominal best (62/70 success,
0.939 tp, 0.900 score).** Continued 150k→160k (2,350 s, 59 completed rollout
rounds total / ~80% rollout success, no collapse). 160k eval on same 70 seeds:
**62/70 = 0.886 success, 0.925 tp, 0.897 score** (std20 0.95, extra30 0.867,
fresh20 0.85). Same 62/70 success as 150k, slightly lower tp/score → plateau.
McNemar exact paired: 160k vs BC130 p~0.049, vs BC135 p~0.077; 150k vs BC130
p~0.064, vs BC135 p~0.134 (borderline but consistent ~+9 to +11% success over BC).
**Conclusion: clean RL v3 works directionally and plateaus by 150k.** Eval files
under `runs/liftpot_rl_clean_v3/eval/`; `policies/step_150000` and `step_160000` both
good, keep explicit dirs (LATEST=step_160000). `runs/liftpot_bc_ctrl/LATEST` is the
worse 140000 BC checkpoint (0.80 std20) — serve explicit dirs. **Never decide on 20
seeds alone; use the 70-seed sets.**

**70-seed comparison (std 2000000-2019 + extra 2000020-2049 + fresh 2000100-2019):**
| checkpoint | success | tp | score |
|---|---|---|---|
| `runs/liftpot_bc_2k_e2/policies/step_130000` (BC) | 53/70 = 0.757 | 0.857 | 0.785 |
| `runs/liftpot_bc_ctrl/policies/step_135000` (BC+5k) | 54/70 = 0.771 | 0.864 | 0.798 |
| `runs/liftpot_rl_clean_v3/policies/step_140000` (RL) | 57/70 = 0.814 | 0.886 | 0.835 |
| `runs/liftpot_rl_clean_v3/policies/step_145000` (RL) | 57/70 = 0.814 | 0.886 | 0.833 |
| `runs/liftpot_rl_clean_v3/policies/step_150000` (RL) | 62/70 = **0.886** | **0.939** | **0.900** |
| `runs/liftpot_rl_clean_v3/policies/step_160000` (RL) | 62/70 = **0.886** | 0.925 | 0.897 |

**Completed experiments / findings (2025-12-22 night):**
- **Neutral-BC + CFG (negative)**: `runs/liftpot_bc_neutral` (130k→135k, LR 5e-6,
  neutral dropout ON) 20-seed standard: nocfg 0.750, cfg1.5 0.700, cfg3 0.650,
  cfg5 0.750 (tp 0.81-0.84, score 0.70-0.78); CFG doesn't help this model and
  neutral dropout hurt. Don't retrain neutral/CFG without new evidence.
- **BC continuation 130k→135k (force-active, LR 2.5e-6)**: improved standard 20-seed
  to 0.950 (eval `ctrl_135k_nocfg`) but 70-seed result ties 130k (above). 135k→140k
  (`runs/liftpot_bc_ctrl` 140000) degraded to 0.80 on standard 20 → stop at 135k;
  `runs/liftpot_bc_ctrl` LATEST is 140000 (worse) — serve/eval the explicit
  `policies/step_135000` directory if using best; `bc_gate.json` is for 135000.
- **Clean RL v3**: `runs/liftpot_rl_clean_v3` 135k→140k, 1,224 s,
  `NOISE=0 ROLLOUT_SUCCESS_ONLY=1 SCRIPTED_FORCE_ACTIVE=1 COLLECT_CHUNK_EXEC=0
  ROLLOUT_WEIGHT=3 LR=2.5e-6`; 18 rounds / 115/144=80% rollout success; rollout
  action loss ~0.065 vs 0.024 scripted (no collapse, unlike v2's 7.0). 70-seed:
  57/70 = 0.814/0.886/0.835 (see table above; best point estimate but weak evidence
  vs BC 135k). Eval files `runs/liftpot_rl_clean_v3/eval/{clean_v3_140k_nocfg,
  rl_v3_140k_extra30,rl_v3_140k_fresh20}`.
- **Inference CHUNK_EXEC sweep on 135k (20 standard seeds)**: 5=0.950 (best),
  10=0.900, 3=0.600, 0=0.900; keep CHUNK_EXEC=5.
- Code commits now on `data-training-pipeline`: `7c16ce7` clean-recipe features
  (success-only rollouts, clean labels, optimizer/RNG state resume, pinned reload,
  CFG flags), `36d3ffd` SCRIPTED_FORCE_ACTIVE in run.sh, `73d3e52` wrapper default
  force-active ON; tests 28 pass.

**Next candidates (none launched):** (a) larger/more diverse scripted data (new
seeds/variations) + low-LR BC, (b) real recovery/DAgger branch data keeping only
complete successes (Ilia-style), (c) more clean RL with larger eval sets and
5-10k steps from 130k/135k, (d) inference tuning beyond chunk_exec (flow noise/steps/Q
head not ported). Avoid further 20-seed-only decisions.

**Prior neutral-BC + CFG experiment DONE (negative; best now ctrl 135k 0.950).**
**Neutral-BC + CFG experiment DONE (negative result; best checkpoint remains
`step_130000` in `runs/liftpot_bc_2k_e2` at 0.850).** Ran `runs/liftpot_bc_neutral`:
BC-only continuation 130k→135k (5k steps, 1,178 s, scripted only, neutral dropout ON,
constant LR 5e-6; `runs/liftpot_bc_neutral/logs/train.log`; trainer 9183/server 10408
both stopped). 20-seed eval (2000000-2019, pinned server, log
`runs/liftpot_bc_neutral/eval_sweep.log`):
  - `neutral_135k_nocfg`: success **0.750**, tp 0.812, score 0.768
  - `neutral_135k_cfg1.5`: success **0.700**, tp 0.838, score 0.740
  - `neutral_135k_cfg3`: success **0.650**, tp 0.812, score 0.697
  - `neutral_135k_cfg5`: success **0.750**, tp 0.838, score 0.775
  vs baseline `step_130000`: success **0.850**, tp 0.925, score 0.868. **Neutral
  continuation and CFG both failed to improve; don't continue from 135k.** Confound:
  step_130000 had no `optimizer_state.pt` (fresh AdamW at 5e-6) and 20-ep variance is
  ~±0.08; but CFG did not help at any weight. Next: decide between (a) clean small RL
  from 130k with NOISE=0 + success-only rollouts + full-chunk collect + Ilia-style
  fixes while keeping active-conditioning BC (don't retrain neutral), or (b) more
  scripted/recovery data. Do not rebuild neutral/CFG path without new evidence.
- Code commit `7c16ce7` adds clean-recipe support: scripted neutral dropout by default
  (`--scripted-force-active` legacy opt-in), `--rollout-success-only`, clean action
  labels in collector (noise only on executed action), `optimizer_state.pt` save/load
  + RNG restore on resume (`--resume-optimizer`, default on), pinned server reload
  (act no longer hot-reloads; only `/health` and `/reload`), `--use-cfg/--cfg-weight`
  in eval_gui/collector/run.sh (`USE_CFG`, `CFG_WEIGHT`), run.sh defaults `NOISE=0`,
  collector `COLLECT_CHUNK_EXEC=0` (whole chunk; eval `CHUNK_EXEC=5` unchanged for
  baseline comparability). Tests: 28 pass (`test_data_pipeline`/`test_rl`/
  `test_smolvla_roboeval`).
- NEXT: neutral/CFG branch rejected (see results above). Candidate next experiment:
  small clean RL from `step_130000` (not 135k) with `NOISE=0 ROLLOUT_SUCCESS_ONLY=1
  ROLLOUT_WEIGHT~1-3 COLLECT_CHUNK_EXEC=0 TRAIN_STEPS=140000 DECAY_STEPS=0 LR=5e-6`,
  keeping scripted force-active if neutral hurts; or more/diverse scripted data.
  Evaluate small (20 seeds) every 5k; stop if it cannot beat 0.850.
- **Stick to Ilia's recipe, not AWR/PPO.** Key differences found vs Ilia: his neutral
  branch is trained via stochastic dropout from BC start and demo_advantage=-1 makes
  demos neutral, and he uses CFG (`cfg_scale` 4-9) at inference; he never injects
  per-step Gaussian action noise into collection labels (his noise_temperature is
  flow-sampling noise), he continuously adds clean scripted successes + recovery runs
  keeping only complete successes, uses trained value-head baseline + exact score
  advantages, and inference-time Q-head best-of-N/tuning.

**Prior state (RL v2 stopped).** No training/RL jobs running before this launch. RL v2 stopped via `run.sh down` at ~21:00 EST
(trainer 698010, server 698017, collector 698314 all stopped); GPUs 0/1 free, port
8765 free. `runs/liftpot_rl_130k_v2` stopped at `step_143000` (`LATEST`), pristine
`step_130000` (0.850) still preserved in `runs/liftpot_bc_2k_e2` + hardlinks + HF.
- RL v2 history (`runs/liftpot_rl_130k_v2`, launched 20:11 EST with `NOISE=0
  ROLLOUT_WEIGHT=3 TRAIN_STEPS=160000 DECAY_STEPS=0 LR=5e-6`, zero-baseline patch
  active). Processes were trainer 698010 (GPU 0), server 698017 (GPU 1 :8765),
  collector 698314. Original BC run `runs/liftpot_bc_2k_e2` frozen at `step_130000`
  (0.850; HF backup intact).
- v2 rollout rounds 1–21 at NOISE=0: mostly 5–8/8 success early, but rounds
  17–21 (collected by ckpts 137k–139k) dropped to 3/8, 0/8, 2/8, 3/8, 5/8;
  rollout action loss 7.0 vs 0.37 scripted, grad norm ~39 at step 140k.
- **v2 eval (20 seeds 2000000–2000019, pinned server): `step_135000` success
  0.800 / tp 0.887 / score 0.824 (near baseline 0.850); `step_140000` success
  **0.700** / tp 0.812 / score 0.729 — degrading again after 135k.** Stored in
  `runs/liftpot_rl_130k_v2/eval/rl_135000` and `rl_140000`. Stopped at 143k
  (no eval beyond 140k); next is a recipe rethink. Root cause of RL regression
  not yet fixed (RECAP rollout frames + neutral-token failures + high rollout
  action loss/grad noise and coverage of pred heads still suspect; reducing
  weight/noise/zero-baseline only slowed it).
- **RL v1 FAILED — EVAL REGRESSION (keep for history):** `runs/liftpot_rl_130k`
  launched from `step_130000` with `TRAIN_STEPS=160000 DECAY_STEPS=160000 LR=5e-5
  ROLLOUT_WEIGHT=12` (first rounds at `NOISE=0.01` were 0/32 success = all-fail,
  archived `/tmp/opencode/rl_bad_rounds/`; restarted collector at `NOISE=0.002`,
  ~35% rollout success). 20-seed eval (2000000-2000019, pinned server):
  - `step_130000` baseline: success **0.850**, tp 0.925, score 0.868
  - `step_135000` (`eval/rl_135000`): success **0.400**, tp 0.650, score 0.463
  - `step_140000` (`eval/rl_140000`): success **0.550**, tp 0.675, score 0.582
  Rollout action loss spiked up to 4.6 vs ~0.3 scripted. Run was stopped mid-way
  (~step 142.5k); its `policies/` checkpoints are still on disk (can delete later).
- **Advantage baseline PATCHED (2026-12-22 ~20:00 EST):** `compute_advantages`
  (src/roboeval_sol/data/advantages.py) now defaults to a **zero value baseline**
  (outcome-delta GAE); old behavior via `use_pred_value=True` / CLI
  `--use-pred-value`. Reason: pred_success/pred_stage heads were untrained through
  BC (scripted stores have no value targets; aux losses 0.0) and using them as GAE
  baseline reversed/corrupted advantages. Regression test added in
  `tests/test_data_pipeline.py` (19 tests pass with test_rl). Note `run.sh` still
  has `_collector_loop` dispatch bug ignoring `--start/--rounds/--sleep`.
- **Clean restart run `runs/liftpot_rl_130k_v2`** — seeded same way as v1 (launched 20:11 EST)
  (hardlink `policies/step_130000` from BC checkpoint, `LATEST=step_130000`, passed
  `bc_gate.json`, `eval/step_130000_n20` ref, empty `rollouts/`+`logs/`).
  Recommended launch (lower rollout share, gentle noise, constant low LR):
  `NOISE=0.0005 ROLLOUT_WEIGHT=3 TRAIN_STEPS=160000 DECAY_STEPS=0 LR=5e-6
  scripts/run.sh up --task LiftPot --run runs/liftpot_rl_130k_v2 --rounds 60`
  (no server running now, port 8765 free; `up` passes gate check against seeded
  LATEST). Eval at 135k/140k with `EVAL_EPISODES=20` (pinned server or accept
  auto-reload caveat).
- **RL launch gotchas:** (1) `up` resumes at absolute step 130000; `TRAIN_STEPS`
  must be >130000 and LR schedule explicit (`DECAY_STEPS=0 LR=5e-6` recommended);
  (2) rollout source mass = frames×weight so `ROLLOUT_WEIGHT` controls share
  (default 1 ≈ 3–4% of samples; 3 ≈ ~10%; 12 ≈ ~30%); `run.sh` wires
  `SCRIPTED_WEIGHT`/`ROLLOUT_WEIGHT`; (3) RECAP in `train.py` is
  advantage-conditioned FM + exp(A) prioritized sampling (`use_awr_weighting=False`,
  `critic_loss_coef=0.0`), and `up` doesn't forward extra train args
  (`--awr-weighting` unreachable via `up`); (4) old server must be stopped before
  new server binds :8765 (currently already free); (5) collector loop keeps running
  after trainer ends — stop it with `run.sh down`.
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

- **GPU roles on this workstation (updated 2026-12-25 on `ray-mlflow-pipeline`):**
  A4500 #0 + #1 (20 GB) are for training (DDP); RTX 3090 (GPU 2, 24 GB) is the
  display GPU and runs the policy server + EGL rollout/eval rendering under a
  VRAM cap (`SERVE_VRAM_FRACTION=0.45`) and CPU/mem scope (`ROLLOUT_CPUS=20-39`,
  `ROLLOUT_MEM_MAX=32G`). Do not run training on the 3090. (Old rule: avoid GPU 2.)
  Always `CUDA_DEVICE_ORDER=PCI_BUS_ID`,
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
