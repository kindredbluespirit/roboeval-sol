"""Run learned policy episodes in the MuJoCo GUI (or headless with --no-gui)."""
from __future__ import annotations

import argparse
import base64
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from roboeval_sol.data.store import encode_jpeg
from roboeval_sol.data.tasks import TASK_TO_ID


def _compose_demo_frame(obs: dict, seed: int, t: int, opening, status: str = ''):
    import cv2
    tiles = []
    for label, key in (('external', 'external'), ('head', 'head'), ('front', 'front'), ('right_wrist', 'right_wrist')):
        img = obs.get(f'rgb_{key}')
        if img is None:
            tile = np.zeros((256, 256, 3), np.uint8)
        else:
            arr = np.asarray(img)
            if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
                arr = np.transpose(arr, (1, 2, 0))
            tile = cv2.resize(arr, (256, 256), interpolation=cv2.INTER_AREA)
            tile = cv2.cvtColor(tile, cv2.COLOR_RGB2BGR)
        cv2.putText(tile, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    top = np.hstack([tiles[0], tiles[1]])
    bot = np.hstack([tiles[2], tiles[3]])
    frame = np.vstack([top, bot])
    g = np.asarray(opening, np.float64).ravel()[:2]
    txt = f'seed {seed}  step {t}  grippers {g[0]:.2f}/{g[1]:.2f}  {status}'
    cv2.rectangle(frame, (0, 512 - 24), (512, 512), (0, 0, 0), -1)
    cv2.putText(frame, txt, (6, 512 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def _step_metrics(info: dict, family: str):
    try:
        from roboeval.challenge import results as res, scoring
        raw = res.to_jsonable(info)
        m = res.episode_metrics(raw, 0, 20)
        ts = scoring.task_scores(family, m)
        comps = {k: float(ts.get(k, 0.0)) for k in ("outcome", "safety", "efficiency", "coordination")}
        return float(raw.get('subtask_progress', 0.0)), float(ts['score']), comps
    except Exception:
        return float(info.get('subtask_progress', 0.0)), 0.0, {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--server', default='http://127.0.0.1:8765')
    ap.add_argument('--family', default='LiftPot')
    ap.add_argument('--episodes', type=int, default=20)
    ap.add_argument('--seed0', type=int, default=2000000)
    ap.add_argument('--seeds', type=int, nargs='*', default=None,
                    help='explicit episode seeds (overrides --episodes/--seed0)')
    ap.add_argument('--variation', default=None)
    ap.add_argument('--resolution', type=int, default=256)
    ap.add_argument('--chunk-exec', type=int, default=5)
    ap.add_argument('--use-cfg', action='store_true')
    ap.add_argument('--cfg-weight', type=float, default=None)
    ap.add_argument('--num-steps', type=int, default=None,
                    help='flow denoising steps (default: checkpoint config num_steps)')
    ap.add_argument('--noise-temperature', type=float, default=None,
                    help='scale of the initial flow noise (default 1.0)')
    ap.add_argument('--num-samples', type=int, default=1,
                    help='average action chunks over this many flow-noise draws per call')
    ap.add_argument('--rerank-samples', type=int, default=1,
                    help='sample this many flow-noise action chunks per call and execute the one '
                         'with the best value/Q score (best-of-K rerank)')
    ap.add_argument('--rerank-score', default='success',
                    help='best-of-K score: success | resid | stage | togo | mix')
    ap.add_argument('--rerank-margin', type=float, default=0.0,
                    help='keep candidate 0 (baseline noise) unless the best candidate beats it by > margin')
    ap.add_argument('--rerank-threshold', type=float, default=None,
                    help='keep candidate 0 whenever its score is >= this threshold (only rerank risky states)')
    ap.add_argument('--hide-cameras', nargs='*', default=[],
                    help='camera names to omit from the observation (send an empty padding mask)')
    ap.add_argument('--seed-noise', action='store_true',
                    help='derive the flow noise seed from (episode seed, policy call index) for reproducible evals')
    ap.add_argument('--stall-recovery', action='store_true',
                    help='detect a missed grasp/hover stall from observation and switch to the '
                         'neutral (unconditional) branch for the rest of the episode')
    ap.add_argument('--stall-handover-latest', type=int, default=0,
                    help='with --stall-recovery: also hand over if still not successful after this many steps (0=off)')
    ap.add_argument('--recovery-chunk-exec', type=int, default=0,
                    help='with --stall-recovery --recovery-server: execute this many actions per action chunk '
                         'from the recovery policy (0 = same as --chunk-exec)')
    ap.add_argument('--stall-no-close-latest', type=int, default=0,
                    help='with --stall-recovery: if the policy has not commanded a gripper close at all by this '
                         'step, hand over (0=off; successful v7 episodes always close by step 48)')
    ap.add_argument('--recovery-server', default=None,
                    help='with --stall-recovery: URL of a separate recovery-specialist policy server '
                         'to hand the rest of the episode to (instead of the neutral branch)')
    ap.add_argument('--recovery-noise-temperature', type=float, default=None,
                    help='flow noise temperature for the recovery server (default: its own default 1.0)')
    ap.add_argument('--max-steps', type=int, default=0)
    ap.add_argument('--record-video', type=Path, default=None,
                    help='write an annotated 2x2 camera-view mp4 of the episode (use {seed} in the name '
                         'with multiple seeds; headless-friendly)')
    ap.add_argument('--record-fps', type=float, default=20.0,
                    help='fps of the recorded mp4 (one frame per env step)')
    ap.add_argument('--out', type=Path, default=None,
                    help='output directory for summary.json (default: runs/<family>/eval/gui_...)')
    ap.add_argument('--tag', default=None, help='optional output tag when --out is omitted')
    ap.add_argument('--run-dir', type=Path, default=None,
                    help='run directory to log this eval to in MLflow (shared run id)')
    ap.add_argument('--no-gui', action='store_true')
    ap.add_argument('--sleep', type=float, default=0.5)
    args = ap.parse_args()

    from roboeval.challenge import spec
    from roboeval.challenge.submission import CameraSpec, Interface, make_env

    family = args.family
    variation = args.variation or spec.VARIATIONS[0]
    cameras = ['head', 'front', 'external', 'left_wrist', 'right_wrist']
    iface = Interface(
        absolute=False,
        ee=True,
        control_frequency=spec.CONTROL_FREQUENCY,
        proprioception=True,
        cameras=tuple(
            CameraSpec(name=c, resolution=(args.resolution, args.resolution), rgb=True, depth=False)
            for c in cameras
        ),
    )
    max_steps = spec.max_steps(family, spec.CONTROL_FREQUENCY)
    if args.max_steps > 0:
        max_steps = min(max_steps, args.max_steps)
    env = make_env(family, variation, iface)
    if not args.no_gui:
        env.render_mode = 'human'
    hidden = set(args.hide_cameras or [])
    server = args.server.rstrip('/')
    meta = json.loads(urllib.request.urlopen(server + '/health', timeout=30).read())
    print(f"policy server checkpoint: {meta}", flush=True)

    def act(payload, url=None):
        req = urllib.request.Request(
            (url or server) + '/act', data=json.dumps(payload).encode(), method='POST',
            headers={'Content-Type': 'application/json'},
        )
        with urllib.request.urlopen(req, timeout=300) as r:
            resp = json.loads(r.read())
        if 'error' in resp:
            raise RuntimeError(resp['error'])
        return resp

    detector_cls = None
    if args.stall_recovery:
        from roboeval_sol.sim.stall import StallDetector
        detector_cls = StallDetector
    seeds = list(args.seeds) if args.seeds else [args.seed0 + i for i in range(args.episodes)]
    n_success = 0
    records = []
    for i, seed in enumerate(seeds):
        obs, info = env.reset(seed=seed)
        vw = None
        if args.record_video is not None:
            import cv2
            vpath = Path(str(args.record_video).replace('{seed}', str(seed)))
            if len(seeds) > 1 and '{seed}' not in str(args.record_video):
                vpath = vpath.with_name(f'{vpath.stem}_seed{seed}{vpath.suffix}')
            vpath.parent.mkdir(parents=True, exist_ok=True)
            vw = cv2.VideoWriter(str(vpath), cv2.VideoWriter_fourcc(*'mp4v'), float(args.record_fps), (512, 512))
            vw.write(_compose_demo_frame(obs, seed, 0, obs['proprioception_grippers']))
        if not args.no_gui:
            env.render()
            try:
                import glfw
                viewer = getattr(getattr(env, 'mujoco_renderer', None), 'viewer', None)
                if viewer is not None and getattr(viewer, 'window', None):
                    glfw.set_window_title(viewer.window, f'{family} learned policy ep {i+1}/{args.episodes} seed {seed}')
            except Exception:
                pass
        pending = []
        call_idx = 0
        termination = 'budget'
        t = 0
        info_final = info
        detector = detector_cls(family) if detector_cls is not None else None
        neutral_mode = False
        stall_t = None
        rec_t = 0
        ever_closed = False
        next_tick = time.perf_counter()
        while t < max_steps:
            if not pending:
                images = {}
                for c in cameras:
                    if c in hidden:
                        continue
                    img = np.asarray(obs[f'rgb_{c}'])
                    images[c] = base64.b64encode(encode_jpeg(img, 95)).decode()
                payload = {
                    'proprio': np.asarray(obs['proprioception'], np.float32).tolist(),
                    'grippers': np.asarray(obs['proprioception_grippers'], np.float32).tolist(),
                    'images': images,
                    'task_id': TASK_TO_ID[family],
                    'episode_seed': int(seed),
                    'episode_step': int(rec_t if (neutral_mode and args.recovery_server) else t),
                }
                req_url = None
                if neutral_mode:
                    if args.recovery_server:
                        req_url = args.recovery_server.rstrip('/')
                        if args.use_cfg:
                            payload['use_cfg'] = True
                        if args.cfg_weight is not None:
                            payload['cfg_weight'] = float(args.cfg_weight)
                    else:
                        payload['use_cfg'] = True
                        payload['cfg_weight'] = 0.0
                else:
                    if args.use_cfg:
                        payload['use_cfg'] = True
                    if args.cfg_weight is not None:
                        payload['cfg_weight'] = float(args.cfg_weight)
                if args.num_steps is not None:
                    payload['num_steps'] = int(args.num_steps)
                if req_url is not None:
                    if args.recovery_noise_temperature is not None:
                        payload['noise_temperature'] = float(args.recovery_noise_temperature)
                elif args.noise_temperature is not None:
                    payload['noise_temperature'] = float(args.noise_temperature)
                if args.num_samples and args.num_samples > 1:
                    payload['num_samples'] = int(args.num_samples)
                if args.rerank_samples and args.rerank_samples > 1:
                    payload['rerank_samples'] = int(args.rerank_samples)
                    payload['rerank_score'] = str(args.rerank_score)
                    if args.rerank_margin:
                        payload['rerank_margin'] = float(args.rerank_margin)
                    if args.rerank_threshold is not None:
                        payload['rerank_threshold'] = float(args.rerank_threshold)
                if args.seed_noise:
                    payload['noise_seed'] = int((seed * 1000003 + call_idx) & 0x7FFFFFFF)
                    call_idx += 1
                resp = act(payload, req_url)
                chunk = np.asarray(resp['actions_env'], np.float32)
                ce = args.chunk_exec
                if neutral_mode and args.recovery_server and args.recovery_chunk_exec > 0:
                    ce = args.recovery_chunk_exec
                n_exec = ce if ce > 0 else len(chunk)
                pending = [chunk[k] for k in range(min(n_exec, len(chunk)))]
            action = np.asarray(pending.pop(0), np.float32).copy()
            action = np.clip(action, env.action_space.low, env.action_space.high)
            if action[12] > 0.5 or action[13] > 0.5:
                ever_closed = True
            obs, _, terminated, truncated, info_final = env.step(action)
            t += 1
            if vw is not None:
                vw.write(_compose_demo_frame(obs, seed, t, obs['proprioception_grippers']))
            if neutral_mode and args.recovery_server:
                rec_t += 1
            if detector is not None and not neutral_mode:
                opening = np.asarray(obs['proprioception_grippers'], np.float64).ravel()[:2]
                events = detector.on_step(action, opening, t)
                if any(e in ('empty', 'motion') for e in events):
                    neutral_mode = True
                    stall_t = t
                    rec_t = 0
                    pending = []  # drop remaining active-branch chunk actions
                elif (args.stall_handover_latest > 0 and t >= args.stall_handover_latest
                      and not env.success and not neutral_mode):
                    neutral_mode = True
                    stall_t = t
                    rec_t = 0
                    pending = []
            if (detector is not None and not neutral_mode and args.stall_no_close_latest > 0
                    and not ever_closed and t >= args.stall_no_close_latest and not env.success):
                neutral_mode = True
                stall_t = t
                rec_t = 0
                pending = []
            if not args.no_gui:
                env.render()
            next_tick += 1.0 / spec.CONTROL_FREQUENCY
            delay = next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            if env.success:
                termination = 'success'
                break
            if terminated:
                termination = 'fail'
                break
            if truncated:
                termination = 'unhealthy'
                break
        success = termination == 'success' or bool(env.success)
        if vw is not None:
            status = 'SUCCESS' if success else termination.upper()
            ff = _compose_demo_frame(obs, seed, t, obs['proprioception_grippers'], status)
            for _ in range(int(max(args.record_fps, 1) * 1.0)):
                vw.write(ff)
            vw.release()
        n_success += int(success)
        tp, score, components = _step_metrics(info_final, family)
        rec = {
            'family': family, 'seed': seed, 'variation': variation,
            'termination': termination, 'steps': t, 'success': bool(success),
            'tp': tp, 'score': score, 'score_components': components,
            'checkpoint': meta.get('checkpoint'),
            'stall_recovery_t': stall_t,
        }
        records.append(rec)
        print(f"ep {i+1:2d}/{args.episodes} seed={seed} {termination:8s} steps={t:3d}/{max_steps} tp={tp:.2f} score={score:.3f}", flush=True)
        if args.sleep > 0:
            time.sleep(args.sleep)
    summary = {
        'episodes': records,
        'num_episodes': len(records),
        'success': n_success / max(len(records), 1),
        'tp': sum(r['tp'] for r in records) / max(len(records), 1),
        'score': sum(r['score'] for r in records) / max(len(records), 1),
        'score_components': {
            k: sum(float(r.get('score_components', {}).get(k, 0.0)) for r in records) / max(len(records), 1)
            for k in ('outcome', 'safety', 'efficiency', 'coordination')
        },
        'num_episodes_requested': len(seeds),
        'checkpoint': meta.get('checkpoint'),
        'eval_config': {
            'chunk_exec': args.chunk_exec,
            'use_cfg': bool(args.use_cfg),
            'cfg_weight': args.cfg_weight,
            'num_steps': args.num_steps,
            'noise_temperature': args.noise_temperature,
            'hide_cameras': sorted(hidden),
            'seed_noise': bool(args.seed_noise),
            'rerank_samples': int(args.rerank_samples),
            'rerank_score': str(args.rerank_score),
            'record_video': str(args.record_video) if args.record_video is not None else None,
            'stall_recovery': bool(args.stall_recovery),
            'stall_handover_latest': int(args.stall_handover_latest),
            'recovery_chunk_exec': int(args.recovery_chunk_exec),
            'stall_no_close_latest': int(args.stall_no_close_latest),
            'recovery_server': args.recovery_server,
            'recovery_noise_temperature': args.recovery_noise_temperature,
        },
    }
    print('SUMMARY', json.dumps({k: v for k, v in summary.items() if k != 'episodes'}), flush=True)
    if args.out is not None:
        out = args.out
    else:
        tag = args.tag or f"gui_{args.episodes}eps_{args.seed0}-{args.seed0 + args.episodes - 1}"
        out = ROOT / 'runs' / family.lower() / 'eval' / tag
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(f"wrote {out / 'summary.json'}", flush=True)
    if args.run_dir is not None:
        try:
            from roboeval_sol.ops.tracking import (
                log_summary_to_tracker,
                parse_step_from_checkpoint,
                tracker_for_run_dir,
            )
            t = tracker_for_run_dir(args.run_dir, require_run_id=True, tags={'last_phase': 'show'})
            if t is not None:
                step = parse_step_from_checkpoint(summary.get('checkpoint'))
                log_summary_to_tracker(
                    t,
                    summary,
                    out / 'summary.json',
                    prefix='eval',
                    step=step,
                    artifact_subdir=f'eval/{out.name}',
                    extra_tags={
                        'last_checkpoint': str(summary.get('checkpoint')),
                        'last_policy_step': step,
                        'last_eval_tag': out.name,
                    },
                )
                for k, v in (summary.get('eval_config') or {}).items():
                    if isinstance(v, (str, int, float, bool)) or v is None:
                        t.set_tags({f'show_{k}': v})
                t.end()
        except Exception as exc:  # noqa: BLE001 - tracking must never fail an eval
            print(f"mlflow tracking skipped: {exc}", flush=True)
    if not args.no_gui:
        time.sleep(1.0)
    env.close()


if __name__ == '__main__':
    main()
