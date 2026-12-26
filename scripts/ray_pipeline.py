#!/usr/bin/env python3
"""Ray driver for a RoboEval training run (single-node now, cluster-portable).

Roles are placed with Ray resource labels instead of hard-coded local processes:

- trainer actor:  resources={"a4500": 2}  -> `scripts/run.sh train --fg` (DDP on both A4500s)
- policy server:  resources={"rtx3090": 1}-> `scripts/run.sh serve --fg` (VRAM-capped on the 3090)
- rollout rounds: num_cpus + resources={"egl_render": 1} -> `scripts/run.sh collect <round>`
- evals:          num_cpus + resources={"egl_render": 1} -> `scripts/run.sh eval <tag>`

Each rollout/eval subprocess reuses the existing run.sh / collect_rollouts.py
path (sharded workers, MLflow logging, EGL pinning). The driver starts a local
Ray cluster by default (with custom resources a4500=2, rtx3090=1, egl_render=32);
set RAY_ADDRESS (or --ray-address) to attach to an existing multi-node cluster
started with matching `--resources` labels instead.

Normally launched through `scripts/run.sh ray [--run DIR] [--rounds N] [...]`
which runs it inside the rollout CPU/memory systemd scope.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _health(url: str, timeout: float = 2.0) -> dict | None:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=timeout) as r:
            return json.loads(r.read())
    except Exception:  # noqa: BLE001
        return None


def _spawn(cmd: list[str], env: dict, cwd: Path, log_path: Path) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    f = open(log_path, "a")
    return subprocess.Popen(
        cmd, cwd=str(cwd), env=env, stdout=f, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, start_new_session=True,
    )


def _terminate_group(proc: subprocess.Popen, sig: int = signal.SIGTERM, timeout: float = 120.0) -> int | None:
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), sig)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
    return proc.poll()


def _latest_checkpoint(run: Path) -> tuple[str | None, int | None]:
    latest = run / "policies" / "LATEST"
    if not latest.exists():
        return None, None
    name = latest.read_text().strip()
    ckpt = run / "policies" / name
    if not ckpt.is_dir():
        return None, None
    step_file = ckpt / "STEP"
    step = None
    if step_file.exists():
        try:
            step = int(step_file.read_text().strip())
        except ValueError:
            step = None
    if step is None:
        try:
            step = int(name.split("_")[-1])
        except ValueError:
            step = None
    return name, step


def _next_round_index(run: Path) -> int:
    last = 0
    rdir = run / "rollouts"
    if rdir.is_dir():
        for p in rdir.glob("round_*"):
            if p.is_dir():
                try:
                    last = max(last, int(p.name.split("_")[-1]))
                except ValueError:
                    continue
    return last + 1


def _pid_alive(run: Path, name: str) -> bool:
    pf = run / f"{name}.pid"
    if not pf.exists():
        return False
    try:
        pid = int(pf.read_text().strip())
        os.kill(pid, 0)
        return True
    except (ValueError, ProcessLookupError, PermissionError, OSError):
        return False


def _make_ray():
    import ray

    address = os.environ.get("RAY_ADDRESS", "") or None
    if address:
        ray.init(address=address, ignore_reinit_error=True)
    else:
        # Local single-node cluster with explicit role labels. Resources with
        # zero usage for a while are kept as-is; tasks request these labels.
        ray.init(
            ignore_reinit_error=True,
            resources={
                "a4500": int(os.environ.get("RAY_A4500", "2")),
                "rtx3090": int(os.environ.get("RAY_RTX3090", "1")),
                "egl_render": int(os.environ.get("RAY_EGL_SLOTS", "32")),
            },
            include_dashboard=False,
        )
    return ray


# --- Ray actors/tasks ------------------------------------------------------ #
def _define_ray_workers(ray):
    @ray.remote(num_cpus=1, resources={"rtx3090": 1})
    class ServerActor:
        def __init__(self, root: str, run: str, url: str, env: dict, log_path: str):
            self.url = url
            env = dict(env)
            self.proc = _spawn(
                ["bash", str(Path(root) / "scripts/run.sh"), "serve", "--fg", "--run", run],
                env, Path(root), Path(log_path),
            )
            deadline = time.time() + 300
            while time.time() < deadline:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"policy server exited early rc={self.proc.returncode}")
                if _health(self.url) is not None:
                    break
                time.sleep(1)
            else:
                raise RuntimeError(f"policy server not healthy at {self.url}")

        def health(self):
            return _health(self.url)

        def stop(self):
            return _terminate_group(self.proc)

    @ray.remote(num_cpus=1, resources={"a4500": 2})
    class TrainerActor:
        def __init__(self, root: str, run: str, env: dict, log_path: str):
            self.proc = _spawn(
                ["bash", str(Path(root) / "scripts/run.sh"), "train", "--fg", "--run", run],
                dict(env), Path(root), Path(log_path),
            )

        def status(self):
            return self.proc.poll()

        def stop(self, timeout: float = 180.0):
            return _terminate_group(self.proc, signal.SIGTERM, timeout=timeout)

    @ray.remote(num_cpus=int(os.environ.get("RAY_ROLLOUT_TASK_CPUS", "4")), resources={"egl_render": 1})
    def run_rollout(root: str, run: str, round_idx: int, env: dict):
        env = dict(env)
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env["ROLLOUT_CPUS"] = ""
        env["ROLLOUT_MEM_MAX"] = ""
        env["ROLLOUT_NICE"] = ""
        t0 = time.time()
        p = subprocess.run(
            ["bash", str(Path(root) / "scripts/run.sh"), "collect", str(round_idx), "--run", run],
            cwd=root, env=env, capture_output=True, text=True,
        )
        out_dir = Path(run) / "rollouts" / f"round_{round_idx:04d}"
        ok = p.returncode == 0 and (out_dir / "DONE").exists()
        return {
            "round": round_idx, "rc": p.returncode, "ok": bool(ok),
            "seconds": round(time.time() - t0, 1),
            "tail": (p.stdout or "")[-1500:] + (p.stderr or "")[-500:],
        }

    @ray.remote(num_cpus=2, resources={"egl_render": 1})
    def run_eval(root: str, run: str, tag: str, env: dict):
        env = dict(env)
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env["ROLLOUT_CPUS"] = ""
        env["ROLLOUT_MEM_MAX"] = ""
        env["ROLLOUT_NICE"] = ""
        t0 = time.time()
        p = subprocess.run(
            ["bash", str(Path(root) / "scripts/run.sh"), "eval", tag, "--run", run],
            cwd=root, env=env, capture_output=True, text=True,
        )
        out = Path(run) / "eval" / tag / "summary.json"
        metrics = {}
        if out.exists():
            try:
                d = json.loads(out.read_text())
                eps = d.get("episodes", [])
                n = len(eps)
                metrics = {
                    "n": n,
                    "success": sum(bool(e.get("success")) for e in eps) / max(n, 1),
                    "tp": sum(float(e.get("tp", 0.0) or 0.0) for e in eps) / max(n, 1),
                    "score": sum(float(e.get("score", 0.0) or 0.0) for e in eps) / max(n, 1),
                }
            except Exception:  # noqa: BLE001
                pass
        return {
            "tag": tag, "rc": p.returncode, "ok": out.exists(),
            "seconds": round(time.time() - t0, 1), "metrics": metrics,
            "tail": (p.stdout or "")[-800:] + (p.stderr or "")[-400:],
        }

    return ServerActor, TrainerActor, run_rollout, run_eval


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=int(os.environ.get("LOOP_ROUNDS", "100")),
                   help="max rollout rounds to collect (0 = unlimited until trainer exits)")
    p.add_argument("--start-round", type=int, default=None)
    p.add_argument("--concurrency", type=int, default=int(os.environ.get("RAY_CONCURRENCY", "2")),
                   help="max in-flight rollout rounds")
    p.add_argument("--no-trainer", action="store_true",
                   help="do not start/monitor the trainer (orchestrate rollouts/evals only)")
    p.add_argument("--no-eval", action="store_true", help="do not schedule evals on new checkpoints")
    p.add_argument("--eval-initial", action="store_true",
                   help="also evaluate the checkpoint present when the driver starts")
    p.add_argument("--wait-checkpoint", type=float, default=600.0,
                   help="seconds to wait for <run>/policies/LATEST")
    p.add_argument("--ray-address", default=os.environ.get("RAY_ADDRESS", ""),
                   help="existing Ray cluster address (default: start a local one)")
    p.add_argument("--summary", type=Path, default=None)
    a = p.parse_args()

    if a.ray_address:
        os.environ["RAY_ADDRESS"] = a.ray_address
    run = a.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    port = os.environ.get("PORT", "8765")
    url = os.environ.get("SERVER_URL", f"http://127.0.0.1:{port}")
    base_env = os.environ.copy()
    base_env["RUN"] = str(run)
    base_env.setdefault("PYTHONPATH", str(ROOT / "src"))

    ray = _make_ray()
    ServerActor, TrainerActor, run_rollout, run_eval = _define_ray_workers(ray)

    stop_requested = {"flag": False}

    def _sig(signum, frame):  # noqa: ARG001
        stop_requested["flag"] = True

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    trainer_actor = None
    trainer_owned = False
    trainer_external_pid = False
    server_actor = None
    server_owned = False
    pending_rollouts: dict = {}
    pending_evals: dict = {}
    results = {"rollouts": [], "evals": [], "started_at": time.time()}
    t_start = time.time()
    rounds_completed = rounds_failed = evals_done = 0
    consecutive_failures = 0
    trainer_done = False
    trainer_rc = None
    last_eval_step = None
    next_round = a.start_round if a.start_round is not None else _next_round_index(run)
    rounds_launched = 0
    total_rounds = a.rounds

    print(f"[ray] run={run} url={url} start_round={next_round} rounds={total_rounds} "
          f"concurrency={a.concurrency} resources={ray.cluster_resources()}", flush=True)

    try:
        # 1) trainer
        if not a.no_trainer:
            if _pid_alive(run, "trainer"):
                trainer_external_pid = True
                print("[ray] attaching to existing trainer pid", flush=True)
            else:
                trainer_actor = TrainerActor.remote(
                    str(ROOT), str(run), base_env, str(run / "logs" / "ray_trainer_actor.log"))
                trainer_owned = True
                print("[ray] trainer actor started on a4500 x2", flush=True)

        # 2) wait for a checkpoint to serve/evaluate
        deadline = time.time() + a.wait_checkpoint
        ckpt_name, ckpt_step = _latest_checkpoint(run)
        while ckpt_name is None and time.time() < deadline and not stop_requested["flag"]:
            if trainer_owned and trainer_actor is not None:
                rc = ray.get(trainer_actor.status.remote())
                if rc is not None:
                    raise RuntimeError(f"trainer exited before creating a checkpoint (rc={rc})")
            if a.no_trainer and not trainer_external_pid:
                break
            time.sleep(1.0)
            ckpt_name, ckpt_step = _latest_checkpoint(run)
        if ckpt_name is None and not a.no_trainer:
            raise RuntimeError(f"no checkpoint at {run}/policies/LATEST after {a.wait_checkpoint}s")

        # 3) policy server (reuse an already healthy one, else start an actor)
        if _health(url) is None:
            server_actor = ServerActor.remote(
                str(ROOT), str(run), url, base_env, str(run / "logs" / "ray_server_actor.log"))
            server_owned = True
            ray.get(server_actor.health.remote())
            print("[ray] policy-server actor healthy (rtx3090)", flush=True)
        else:
            print(f"[ray] reusing healthy policy server at {url}", flush=True)

        if last_eval_step is None and ckpt_step is not None and not a.eval_initial:
            last_eval_step = ckpt_step

        # 4) orchestration loop
        while True:
            if stop_requested["flag"]:
                print("[ray] stop requested", flush=True)
                break

            if trainer_actor is not None:
                rc = ray.get(trainer_actor.status.remote())
                if rc is not None and not trainer_done:
                    trainer_done, trainer_rc = True, int(rc)
                    print(f"[ray] trainer finished rc={trainer_rc}", flush=True)
            elif trainer_external_pid and not trainer_done:
                if not _pid_alive(run, "trainer"):
                    trainer_done = True
                    print("[ray] trainer pid exited", flush=True)

            # schedule rollout rounds
            while (
                not trainer_done
                and len(pending_rollouts) < a.concurrency
                and (total_rounds <= 0 or rounds_launched < total_rounds)
            ):
                ref = run_rollout.remote(str(ROOT), str(run), next_round, base_env)
                pending_rollouts[ref] = next_round
                print(f"[ray] scheduled rollout round {next_round}", flush=True)
                next_round += 1
                rounds_launched += 1

            # schedule eval for a new checkpoint
            if not a.no_eval:
                name, step = _latest_checkpoint(run)
                if name is not None and step is not None and step != last_eval_step and len(pending_evals) < 2:
                    tag = f"ray_{name}"
                    ref = run_eval.remote(str(ROOT), str(run), tag, base_env)
                    pending_evals[ref] = (tag, step)
                    last_eval_step = step
                    print(f"[ray] scheduled eval {tag} (step {step})", flush=True)

            done_rounds_goal = total_rounds > 0 and (rounds_completed + rounds_failed) >= total_rounds
            if trainer_done and not pending_rollouts and not pending_evals:
                break
            if a.no_trainer and not trainer_external_pid and done_rounds_goal and not pending_rollouts and not pending_evals:
                break

            waitables = list(pending_rollouts) + list(pending_evals)
            if waitables:
                ready, _ = ray.wait(waitables, num_returns=1, timeout=2.0)
            else:
                ready = []
                time.sleep(2.0)
            for ref in ready:
                if ref in pending_rollouts:
                    rnd = pending_rollouts.pop(ref)
                    res = ray.get(ref)
                    results["rollouts"].append(res)
                    if res["ok"]:
                        rounds_completed += 1
                        consecutive_failures = 0
                        print(f"[ray] rollout round {rnd} done in {res['seconds']}s", flush=True)
                    else:
                        rounds_failed += 1
                        consecutive_failures += 1
                        print(f"[ray] rollout round {rnd} FAILED rc={res['rc']} tail={res['tail']!r}", flush=True)
                        if consecutive_failures >= 3:
                            print("[ray] 3 consecutive rollout failures; stopping", flush=True)
                            stop_requested["flag"] = True
                elif ref in pending_evals:
                    tag, step = pending_evals.pop(ref)
                    res = ray.get(ref)
                    results["evals"].append(res)
                    evals_done += 1
                    m = res.get("metrics") or {}
                    print(f"[ray] eval {tag} done rc={res['rc']} {m}", flush=True)

        # 5) graceful shutdown of owned roles
        if trainer_owned and trainer_actor is not None and not trainer_done:
            print("[ray] stopping trainer (SIGTERM, saves checkpoint) ...", flush=True)
            trainer_rc = ray.get(trainer_actor.stop.remote())
        if server_owned and server_actor is not None:
            ray.get(server_actor.stop.remote())
            print("[ray] policy-server actor stopped", flush=True)
    finally:
        results.update({
            "trainer_rc": trainer_rc,
            "rounds_completed": rounds_completed,
            "rounds_failed": rounds_failed,
            "evals_done": evals_done,
            "next_round": next_round,
            "wall_seconds": round(time.time() - t_start, 1),
        })
        summary_path = a.summary or (run / "ray_pipeline_summary.json")
        try:
            summary_path.write_text(json.dumps(results, indent=1))
            print(f"[ray] summary -> {summary_path}", flush=True)
        except OSError as exc:
            print(f"[ray] failed to write summary: {exc}", flush=True)
        # MLflow: attach to the run created by the trainer and log driver metrics.
        try:
            from roboeval_sol.ops.tracking import tracker_for_run_dir

            t = tracker_for_run_dir(run, require_run_id=True, tags={"last_phase": "ray"})
            if t is not None:
                t.log_metrics({
                    "ray/rounds_completed": rounds_completed,
                    "ray/rounds_failed": rounds_failed,
                    "ray/evals_done": evals_done,
                    "ray/wall_seconds": results["wall_seconds"],
                })
                t.end()
        except Exception as exc:  # noqa: BLE001
            print(f"[ray] mlflow logging skipped: {exc}", flush=True)
        try:
            ray.shutdown()
        except Exception:  # noqa: BLE001
            pass
    ok = trainer_rc in (None, 0) and rounds_failed == 0 and not stop_requested["flag"]
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
