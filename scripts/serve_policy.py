#!/usr/bin/env python3
"""Local HTTP policy server for `smolvla_roboeval` (training venv, one GPU).

    CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/serve_policy.py \
        --run runs/my_run --port 8765 --device cuda:0

If ``--run`` is given the server watches ``<run>/policies/LATEST`` and reloads
the newest checkpoint when it changes. The rollout collector (simulator venv)
posts raw env observations to ``/act`` and receives an action chunk in env
ee-delta representation plus the value-head predictions, so no torch/lerobot
import is needed in the simulator environment.

POST /act JSON:
    {"proprio": [36], "grippers": [2], "images": {"head": "<base64 jpg>", ...},
     "task_id": int, "episode_step": int, "use_cfg": bool (optional)}
Response JSON:
    {"actions_env": [[14] * 30], "pred_success": float, "pred_completion": float,
     "pred_stage": [5], "pred_togo": [11], "checkpoint": "...", "step": int}
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import signal
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roboeval_sol.data.action_repr import cumulative_to_delta, make_state  # noqa: E402
from roboeval_sol.data.dataset import DEFAULT_CAMERA_MAP  # noqa: E402
from roboeval_sol.data.normalize import NormStats  # noqa: E402
from roboeval_sol.policies.smolvla_roboeval import SmolVLARoboEvalPolicy  # noqa: E402
from roboeval_sol.training.collate import latest_checkpoint  # noqa: E402

log = logging.getLogger("serve_policy")

# model key -> env camera name
MODEL_TO_ENV = {mk: cam for mk, cam in DEFAULT_CAMERA_MAP}


def _decode_image(b64: str) -> np.ndarray:
    buf = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("cannot decode image")
    rgb = bgr[..., ::-1]
    return np.ascontiguousarray(np.transpose(rgb, (2, 0, 1)))  # CHW uint8


class PolicyServer:
    def __init__(self, checkpoint: Path, norm_stats: NormStats | None, device: str, run: Path | None):
        self.device = torch.device(device)
        self.run = run
        self.lock = threading.Lock()
        self.checkpoint = checkpoint
        self.norm_stats = norm_stats
        self.policy = self._load(checkpoint)

    def _load(self, ckpt: Path) -> SmolVLARoboEvalPolicy:
        log.info("loading policy from %s", ckpt)
        policy = SmolVLARoboEvalPolicy.from_pretrained(ckpt)
        policy = policy.to(self.device)
        policy.eval()
        return policy

    def _stats_for(self, ckpt: Path) -> NormStats | None:
        for p in (ckpt / "norm_stats.json", (self.run / "norm_stats.json") if self.run else None):
            if p is not None and Path(p).exists():
                return NormStats.load(p)
        return self.norm_stats

    def reload_if_new(self) -> None:
        if self.run is None:
            return
        latest = latest_checkpoint(self.run)
        if latest is None or latest == self.checkpoint:
            return
        with self.lock:
            latest = latest_checkpoint(self.run)
            if latest is None or latest == self.checkpoint:
                return
            # Load the new checkpoint before swapping so a transient/broken
            # checkpoint never leaves the server without a policy.
            new_policy = self._load(latest)
            new_stats = self._stats_for(latest)
            old = self.policy
            self.policy = new_policy
            self.norm_stats = new_stats
            self.checkpoint = latest
            del old
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            log.info("reloaded checkpoint %s (step %d)", latest.name, self._step_of(latest))

    def _step_of(self, ckpt: Path) -> int:
        f = ckpt / "STEP"
        if f.exists():
            return int(f.read_text().strip())
        try:
            return int(ckpt.name.split("_")[-1])
        except ValueError:
            return 0

    def act(self, req: dict) -> dict:
        self.reload_if_new()
        with self.lock:
            policy = self.policy
            stats = self.norm_stats
            ckpt = self.checkpoint
            cfg = policy.config
            device = self.device
            batch: dict[str, torch.Tensor] = {}
            if "state" in req:
                state = np.asarray(req["state"], dtype=np.float32)
            else:
                state = make_state(np.asarray(req["proprio"], np.float32),
                                   np.asarray(req["grippers"], np.float32))
            if stats is not None:
                state = stats.normalize_state(state)
            batch["observation.state"] = torch.from_numpy(state)[None].to(device)
            batch["task_id"] = torch.tensor([int(req.get("task_id", 0))], dtype=torch.long, device=device)
            batch["episode_step"] = torch.tensor([float(req.get("episode_step", 0))], dtype=torch.float32, device=device)
            images = req.get("images") or {}
            for mk in cfg.image_keys:
                cam = MODEL_TO_ENV.get(mk, mk)
                data = images.get(cam, images.get(mk))
                if data is None:
                    continue
                arr = _decode_image(data)
                batch[f"observation.images.{mk}"] = torch.from_numpy(arr)[None].to(device)
            use_cfg = req.get("use_cfg")
            with torch.inference_mode():
                actions, preds = policy.predict_action_chunk_with_preds(
                    batch,
                    **({"use_cfg": bool(use_cfg)} if use_cfg is not None else {}),
                )
            actions = actions[0].detach().float().cpu().numpy()  # [H,14] normalised cumulative model actions
            if stats is not None:
                actions = stats.unnormalize_action(actions)
            actions_env = cumulative_to_delta(actions).astype(np.float32)

            def _pred(name: str, n: int) -> list[float]:
                if name not in preds:
                    return [0.0] * n
                v = preds[name].detach().float().cpu().numpy().reshape(-1)
                return [float(x) for x in v[:n]]

            return {
                "actions_env": actions_env.tolist(),
                "pred_success": _pred("success_pred", 1)[0],
                "pred_completion": _pred("completion_pred", 1)[0],
                "pred_stage": _pred("stage_pred", cfg.num_stage_outputs),
                "pred_togo": _pred("togo_pred", cfg.togo_head_width),
                "checkpoint": ckpt.name,
                "step": self._step_of(ckpt),
            }


MAX_BODY_BYTES = int(os.environ.get("RBE_MAX_BODY_BYTES", str(64 * 1024 * 1024)))


def _make_handler(server: PolicyServer):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            log.debug("%s - %s", self.address_string(), fmt % args)

        def _send(self, obj: dict, status: int = 200) -> None:
            body = json.dumps(obj).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                log.debug("client disconnected before response")

        def do_GET(self):
            if self.path == "/health":
                self._send({
                    "ok": True,
                    "checkpoint": server.checkpoint.name,
                    "step": server._step_of(server.checkpoint),
                    "device": str(server.device),
                    "pid": os.getpid(),
                })
            else:
                self._send({"error": "not found"}, 404)

        def do_POST(self):
            if self.path == "/reload":
                server.reload_if_new()
                self._send({"ok": True, "checkpoint": server.checkpoint.name,
                            "step": server._step_of(server.checkpoint)})
                return
            if self.path != "/act":
                self._send({"error": "not found"}, 404)
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if n < 0 or n > MAX_BODY_BYTES:
                    self._send({"error": f"request body too large ({n} > {MAX_BODY_BYTES})"}, 413)
                    return
                req = json.loads(self.rfile.read(n))
                resp = server.act(req)
                status = 200
            except Exception as e:  # noqa: BLE001
                log.exception("act failed")
                resp = {"error": repr(e)}
                status = 500
            self._send(resp, status=status)

    return Handler


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=None)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--norm-stats", type=Path, default=None)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    default_dev = "cuda:1" if torch.cuda.device_count() > 1 else ("cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--device", default=default_dev)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ckpt = a.checkpoint or (latest_checkpoint(a.run) if a.run else None)
    if ckpt is None:
        raise SystemExit("Provide --checkpoint or a --run containing policies/LATEST")
    stats = NormStats.load(a.norm_stats) if a.norm_stats else None
    if stats is None:
        for cand in (ckpt / "norm_stats.json", (a.run / "norm_stats.json") if a.run else None):
            if cand is not None and Path(cand).exists():
                stats = NormStats.load(cand)
                break
    srv = PolicyServer(ckpt, stats, a.device, a.run)
    httpd = _Server((a.host, a.port), _make_handler(srv))
    stop = threading.Event()

    def _handle_signal(signum, _frame):
        log.info("received signal %s; shutting down", signum)
        stop.set()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)
    log.info("serving %s on %s:%d device=%s", ckpt.name, a.host, a.port, a.device)
    t = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True)
    t.start()
    try:
        while not stop.is_set():
            stop.wait(0.5)
        httpd.shutdown()
    finally:
        httpd.server_close()
    log.info("server stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
